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

//! Optional native TLS 1.3-only termination using `tokio-rustls`, `aws-lc-rs`
//! (with post-quantum `X25519MLKEM768` preferred), and `rustls-pki-types` PEM
//! parsing.

use std::net::Ipv4Addr;
use std::net::Ipv6Addr;
use std::path::Path;
use std::sync::Arc;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use rustls::ServerConfig;
use rustls::server::NoServerSessionStorage;
use rustls_pki_types::CertificateDer;
use rustls_pki_types::PrivateKeyDer;
use rustls_pki_types::pem::PemObject;
use tokio_rustls::TlsAcceptor;

/// Returns the workspace `aws-lc-rs` crypto provider (with post-quantum
/// `X25519MLKEM768` enabled via `rustls`'s `prefer-post-quantum` feature).
pub(crate) fn tls_crypto_provider() -> Arc<rustls::crypto::CryptoProvider> {
    Arc::new(rustls::crypto::aws_lc_rs::default_provider())
}

/// Parses a single DER TLV element `(tag, content, rest)` from `input`.
pub(crate) fn parse_der_tlv(input: &[u8]) -> Option<(u8, &[u8], &[u8])> {
    let (&tag, after_tag) = input.split_first()?;
    let (&first_len, after_len) = after_tag.split_first()?;
    let (len, rest) = if first_len & 0x80 == 0 {
        (usize::from(first_len), after_len)
    } else {
        let num_bytes = usize::from(first_len & 0x7F);
        if num_bytes == 0 || num_bytes > 4 || after_len.len() < num_bytes {
            return None;
        }
        let mut len = 0usize;
        for &b in &after_len[..num_bytes] {
            len = (len << 8) | usize::from(b);
        }
        (len, &after_len[num_bytes..])
    };
    if rest.len() < len {
        return None;
    }
    let (content, tail) = rest.split_at(len);
    Some((tag, content, tail))
}

/// Extracts DNS and IP SubjectAltName hosts from a leaf X.509 DER certificate
/// for `Host` allowlist initialization.
pub fn extract_cert_san_hosts(cert: &CertificateDer<'_>) -> Vec<String> {
    let mut hosts = Vec::new();
    let Some((0x30, cert_body, _)) = parse_der_tlv(cert.as_ref()) else {
        return hosts;
    };
    let Some((0x30, mut tbs, _)) = parse_der_tlv(cert_body) else {
        return hosts;
    };

    // Walk TBSCertificate children looking for explicit [3] extensions (`0xA3`).
    let mut exts_seq = None;
    while !tbs.is_empty() {
        let Some((tag, content, tail)) = parse_der_tlv(tbs) else {
            return hosts;
        };
        if tag == 0xA3 {
            if let Some((0x30, inner, _)) = parse_der_tlv(content) {
                exts_seq = Some(inner);
            }
            break;
        }
        tbs = tail;
    }

    let Some(mut exts) = exts_seq else {
        return hosts;
    };

    // OID 2.5.29.17 (id-ce-subjectAltName)
    const SAN_OID: &[u8] = &[0x55, 0x1D, 0x11];

    while !exts.is_empty() {
        let Some((0x30, ext_body, tail)) = parse_der_tlv(exts) else {
            break;
        };
        exts = tail;
        let Some((0x06, oid, mut after_oid)) = parse_der_tlv(ext_body) else {
            continue;
        };
        if oid != SAN_OID {
            continue;
        }
        // Optional critical BOOLEAN (tag 0x01) before extnValue OCTET STRING (0x04).
        if let Some((0x01, _, after_bool)) = parse_der_tlv(after_oid) {
            after_oid = after_bool;
        }
        let Some((0x04, san_octets, _)) = parse_der_tlv(after_oid) else {
            continue;
        };
        let Some((0x30, mut names, _)) = parse_der_tlv(san_octets) else {
            continue;
        };
        while !names.is_empty() {
            let Some((tag, val, rest)) = parse_der_tlv(names) else {
                break;
            };
            names = rest;
            match tag {
                // dNSName [2] IA5String
                0x82 => {
                    if let Ok(dns) = std::str::from_utf8(val) {
                        hosts.push(dns.to_ascii_lowercase());
                    }
                },
                // iPAddress [7] OCTET STRING (4B IPv4 or 16B IPv6)
                0x87 => {
                    if let Ok(v4) = <[u8; 4]>::try_from(val) {
                        hosts.push(Ipv4Addr::from(v4).to_string());
                    } else if let Ok(v6) = <[u8; 16]>::try_from(val) {
                        hosts.push(format!("[{}]", Ipv6Addr::from(v6)));
                    }
                },
                _ => {},
            }
        }
    }

    hosts
}

/// Loaded native TLS 1.3 acceptor plus DNS/IP SAN hosts parsed from its leaf
/// certificate.
#[derive(Clone)]
pub struct LoadedTls {
    pub acceptor: TlsAcceptor,
    pub san_hosts: Vec<String>,
}

/// Loads a PEM certificate chain and private key from disk.
pub(crate) fn load_pem_certs_and_key(
    cert_path: &Path,
    key_path: &Path,
) -> Result<(Vec<CertificateDer<'static>>, PrivateKeyDer<'static>)> {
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
    Ok((certs, key))
}

/// Builds a TLS 1.3-only [`rustls::ServerConfig`] backed by `aws-lc-rs`
/// (with post-quantum `X25519MLKEM768` preferred), stateless RFC 5077 session
/// tickets, no in-memory session cache, and the caller-supplied ALPN list.
pub(crate) fn build_tls13_server_config(
    certs: Vec<CertificateDer<'static>>,
    key: PrivateKeyDer<'static>,
    alpn_protocols: Vec<Vec<u8>>,
) -> Result<ServerConfig> {
    let mut config = ServerConfig::builder_with_provider(tls_crypto_provider())
        .with_protocol_versions(&[&rustls::version::TLS13])
        .context("Failed to initialize rustls TLS 1.3 protocol version.")?
        .with_no_client_auth()
        .with_single_cert(certs, key)
        .context("TLS certificate chain and private key do not form a valid pair.")?;

    config.alpn_protocols = alpn_protocols;
    config.ticketer = rustls::crypto::aws_lc_rs::Ticketer::new()
        .context("Failed to initialize stateless TLS session ticketer.")?;
    config.session_storage = Arc::new(NoServerSessionStorage {});
    Ok(config)
}

/// Loads a PEM certificate chain and private key from disk and builds a
/// TLS 1.3-only `tokio-rustls` [`TlsAcceptor`] configured for HTTP/1.1
/// (supporting RFC 6455 WebSocket upgrades) with post-quantum `X25519MLKEM768`
/// key exchange and stateless RFC 5077 session tickets.
pub fn load_tls(cert_path: &Path, key_path: &Path) -> Result<LoadedTls> {
    let (certs, key) = load_pem_certs_and_key(cert_path, key_path)?;
    let san_hosts = extract_cert_san_hosts(&certs[0]);
    let config = build_tls13_server_config(certs, key, vec![b"http/1.1".to_vec()])?;
    Ok(LoadedTls {
        acceptor: TlsAcceptor::from(Arc::new(config)),
        san_hosts,
    })
}

/// Convenience wrapper returning only the [`TlsAcceptor`] from [`load_tls`].
pub fn load_tls_acceptor(cert_path: &Path, key_path: &Path) -> Result<TlsAcceptor> {
    load_tls(cert_path, key_path).map(|loaded| loaded.acceptor)
}

#[cfg(test)]
pub(crate) mod test_pki {
    use aws_lc_rs::rand::SystemRandom;
    use aws_lc_rs::signature::ECDSA_P256_SHA256_ASN1_SIGNING;
    use aws_lc_rs::signature::EcdsaKeyPair;
    use aws_lc_rs::signature::KeyPair;
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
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
            EcdsaKeyPair::from_pkcs8(&ECDSA_P256_SHA256_ASN1_SIGNING, pkcs8.as_ref()).unwrap();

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
