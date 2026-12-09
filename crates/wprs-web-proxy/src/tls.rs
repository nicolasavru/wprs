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

//! Optional native TLS termination using `tokio-rustls`, `ring`, and
//! `rustls-pki-types` PEM parsing.

use std::path::Path;
use std::sync::Arc;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use rustls::ServerConfig;
use rustls_pki_types::CertificateDer;
use rustls_pki_types::PrivateKeyDer;
use rustls_pki_types::pem::PemObject;
use tokio_rustls::TlsAcceptor;

pub(crate) fn ring_crypto_provider() -> Arc<rustls::crypto::CryptoProvider> {
    // Workspace uses `ring` to avoid pulling in `aws-lc-rs` C, Go, and NASM builds.
    #[allow(deprecated)]
    Arc::new(rustls::crypto::ring::default_provider())
}

/// Loads a PEM certificate chain and private key from disk and builds a
/// `tokio-rustls` [`TlsAcceptor`] configured for HTTP/1.1 (supporting RFC 6455
/// WebSocket upgrades).
pub fn load_tls_acceptor(cert_path: &Path, key_path: &Path) -> Result<TlsAcceptor> {
    let certs: Vec<CertificateDer<'static>> = CertificateDer::pem_file_iter(cert_path)
        .with_context(|| {
            format!(
                "Failed to open TLS certificate file {}.",
                cert_path.display()
            )
        })?
        .collect::<std::result::Result<Vec<_>, _>>()
        .with_context(|| {
            format!(
                "Failed to parse PEM certificates from {}.",
                cert_path.display()
            )
        })?;
    if certs.is_empty() {
        bail!(
            "TLS certificate file {} contains no PEM certificates.",
            cert_path.display()
        );
    }

    let key = PrivateKeyDer::from_pem_file(key_path).with_context(|| {
        format!(
            "Failed to parse PEM private key from {}.",
            key_path.display()
        )
    })?;

    let mut config = ServerConfig::builder_with_provider(ring_crypto_provider())
        .with_safe_default_protocol_versions()
        .context("Failed to initialize rustls protocol versions.")?
        .with_no_client_auth()
        .with_single_cert(certs, key)
        .context("TLS certificate chain and private key do not form a valid pair.")?;

    config.alpn_protocols = vec![b"http/1.1".to_vec()];
    Ok(TlsAcceptor::from(Arc::new(config)))
}

#[cfg(test)]
pub(crate) mod test_pki {
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    use ring::rand::SystemRandom;
    use ring::signature::ECDSA_P256_SHA256_ASN1_SIGNING;
    use ring::signature::EcdsaKeyPair;
    use ring::signature::KeyPair;
    use rustls_pki_types::CertificateDer;

    fn der_tlv(tag: u8, content: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(content.len() + 5);
        out.push(tag);
        let len = content.len();
        if len < 0x80 {
            out.push(len as u8);
        } else if len <= 0xFF {
            out.push(0x81);
            out.push(len as u8);
        } else {
            out.push(0x82);
            out.push((len >> 8) as u8);
            out.push((len & 0xFF) as u8);
        }
        out.extend_from_slice(content);
        out
    }

    fn der_seq(parts: &[&[u8]]) -> Vec<u8> {
        let mut body = Vec::new();
        for part in parts {
            body.extend_from_slice(part);
        }
        der_tlv(0x30, &body)
    }

    fn der_bit_string(bytes: &[u8]) -> Vec<u8> {
        let mut body = Vec::with_capacity(bytes.len() + 1);
        body.push(0);
        body.extend_from_slice(bytes);
        der_tlv(0x03, &body)
    }

    fn encode_pem(label: &str, der: &[u8]) -> String {
        let b64 = STANDARD.encode(der);
        let mut pem = format!("-----BEGIN {label}-----\n");
        for chunk in b64.as_bytes().chunks(64) {
            pem.push_str(std::str::from_utf8(chunk).unwrap());
            pem.push('\n');
        }
        pem.push_str(&format!("-----END {label}-----\n"));
        pem
    }

    /// Generates an ephemeral self-signed P-256 certificate for `localhost` /
    /// `127.0.0.1` in memory for tests (zero static keys checked into git).
    pub(crate) fn generate_ephemeral_localhost_pem() -> (String, String, CertificateDer<'static>) {
        let rng = SystemRandom::new();
        let pkcs8 = EcdsaKeyPair::generate_pkcs8(&ECDSA_P256_SHA256_ASN1_SIGNING, &rng).unwrap();
        let key_pair =
            EcdsaKeyPair::from_pkcs8(&ECDSA_P256_SHA256_ASN1_SIGNING, pkcs8.as_ref(), &rng)
                .unwrap();

        // v3 explicit tag [0] -> INTEGER 2
        let version = der_tlv(0xA0, &der_tlv(0x02, &[2]));
        let serial = der_tlv(0x02, &[1]);
        // ecdsa-with-SHA256 (1.2.840.10045.4.3.2)
        let sig_alg = der_seq(&[&der_tlv(
            0x06,
            &[0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x04, 0x03, 0x02],
        )]);
        // CN=localhost
        let cn_oid = der_tlv(0x06, &[0x55, 0x04, 0x03]);
        let cn_val = der_tlv(0x0C, b"localhost");
        let name = der_seq(&[&der_tlv(0x31, &der_seq(&[&cn_oid, &cn_val]))]);
        // Validity: 2020-01-01 to 2049-12-31 (UTCTime)
        let validity = der_seq(&[
            &der_tlv(0x17, b"200101000000Z"),
            &der_tlv(0x17, b"491231235959Z"),
        ]);
        // SubjectPublicKeyInfo: id-ecPublicKey (1.2.840.10045.2.1) + prime256v1 (1.2.840.10045.3.1.7)
        let pk_alg = der_seq(&[
            &der_tlv(0x06, &[0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x02, 0x01]),
            &der_tlv(0x06, &[0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x03, 0x01, 0x07]),
        ]);
        let spki = der_seq(&[&pk_alg, &der_bit_string(key_pair.public_key().as_ref())]);

        // SubjectAltName extension (2.5.29.17): DNS:localhost, IP:127.0.0.1
        let san_val = der_seq(&[
            &der_tlv(0x82, b"localhost"),
            &der_tlv(0x87, &[127, 0, 0, 1]),
        ]);
        let san_ext = der_seq(&[
            &der_tlv(0x06, &[0x55, 0x1D, 0x11]),
            &der_tlv(0x04, &san_val),
        ]);
        let extensions = der_tlv(0xA3, &der_seq(&[&san_ext]));

        let tbs = der_seq(&[
            &version,
            &serial,
            &sig_alg,
            &name,
            &validity,
            &name,
            &spki,
            &extensions,
        ]);
        let sig = key_pair.sign(&rng, &tbs).unwrap();
        let cert_der = der_seq(&[&tbs, &sig_alg, &der_bit_string(sig.as_ref())]);

        let cert_pem = encode_pem("CERTIFICATE", &cert_der);
        let key_pem = encode_pem("PRIVATE KEY", pkcs8.as_ref());
        (cert_pem, key_pem, CertificateDer::from(cert_der))
    }
}

#[cfg(test)]
#[path = "tls_tests.rs"]
mod tests;
