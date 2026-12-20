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

#[cfg(not(target_os = "macos"))]
use std::env;
#[cfg(target_os = "linux")]
use std::fs;
use std::io::Read;
use std::io::Write;
use std::net::IpAddr;
use std::net::Ipv4Addr;
use std::net::Ipv6Addr;
use std::net::SocketAddr;
use std::net::UdpSocket;
use std::path::Path;
use std::path::PathBuf;
use std::process;
use std::str::FromStr;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::thread;

use ron::Options;
use ron::extensions::Extensions;
use serde::Deserialize;
use socket2::SockRef;

use super::*;

#[test]
fn test_transport_endpoint_parse_display_roundtrip_and_helpers() {
    // Bare Unix paths and `unix://` URI form.
    let bare = TransportEndpoint::from_str("/run/user/1000/wprs.sock").unwrap();
    assert_eq!(
        bare,
        TransportEndpoint::Unix(PathBuf::from("/run/user/1000/wprs.sock"))
    );
    assert!(bare.is_unix());
    assert_eq!(
        bare.unix_path(),
        Some(Path::new("/run/user/1000/wprs.sock"))
    );
    assert!(bare.supports_local_fd_passing());
    assert_eq!(bare.to_string(), "/run/user/1000/wprs.sock");
    assert_eq!(
        TransportEndpoint::from_str(&bare.to_string()).unwrap(),
        bare
    );

    let unix_uri = TransportEndpoint::from_str("unix:///tmp/custom/wprs.sock").unwrap();
    assert_eq!(
        unix_uri,
        TransportEndpoint::Unix(PathBuf::from("/tmp/custom/wprs.sock"))
    );
    assert_eq!(unix_uri.to_string(), "/tmp/custom/wprs.sock");
    assert_eq!(
        TransportEndpoint::from_str("UNIX://relative/wprs.sock").unwrap(),
        TransportEndpoint::Unix(PathBuf::from("relative/wprs.sock"))
    );

    assert_eq!(
        TransportEndpoint::from(PathBuf::from("/tmp/a.sock")),
        TransportEndpoint::Unix(PathBuf::from("/tmp/a.sock"))
    );
    assert_eq!(
        TransportEndpoint::from(Path::new("/tmp/b.sock")),
        TransportEndpoint::Unix(PathBuf::from("/tmp/b.sock"))
    );

    // TCP IPv4, bracketed IPv6, hostnames, ephemeral port 0, and case-insensitive scheme.
    for (input, expected, expected_display) in [
        (
            "tcp://127.0.0.1:4444",
            TransportEndpoint::Tcp {
                host: "127.0.0.1".to_string(),
                port: 4444,
            },
            "tcp://127.0.0.1:4444",
        ),
        (
            "TCP://127.0.0.1:0",
            TransportEndpoint::Tcp {
                host: "127.0.0.1".to_string(),
                port: 0,
            },
            "tcp://127.0.0.1:0",
        ),
        (
            "tcp://[::1]:4444",
            TransportEndpoint::Tcp {
                host: "::1".to_string(),
                port: 4444,
            },
            "tcp://[::1]:4444",
        ),
        (
            "tcp://[::]:0",
            TransportEndpoint::Tcp {
                host: "::".to_string(),
                port: 0,
            },
            "tcp://[::]:0",
        ),
        (
            "tcp://host.example:4444",
            TransportEndpoint::Tcp {
                host: "host.example".to_string(),
                port: 4444,
            },
            "tcp://host.example:4444",
        ),
    ] {
        let parsed = TransportEndpoint::from_str(input).unwrap();
        assert_eq!(parsed, expected, "input={input}");
        assert!(!parsed.is_unix());
        assert_eq!(parsed.unix_path(), None);
        assert!(!parsed.supports_local_fd_passing());
        assert_eq!(parsed.to_string(), expected_display);
        assert_eq!(
            TransportEndpoint::from_str(&parsed.to_string()).unwrap(),
            parsed,
            "roundtrip failed for {input}"
        );
    }

    // Vsock numeric and named CIDs (`any`, `host`, `hypervisor`, `local`).
    for (input, expected_cid, expected_port, expected_display) in [
        ("vsock://any:5000", VSOCK_CID_ANY, 5000, "vsock://any:5000"),
        ("VSOCK://ANY:0", VSOCK_CID_ANY, 0, "vsock://any:0"),
        (
            "vsock://host:5001",
            VSOCK_CID_HOST,
            5001,
            "vsock://host:5001",
        ),
        (
            "vsock://Host:5001",
            VSOCK_CID_HOST,
            5001,
            "vsock://host:5001",
        ),
        (
            "vsock://local:5002",
            VSOCK_CID_LOCAL,
            5002,
            "vsock://local:5002",
        ),
        (
            "vsock://hypervisor:5003",
            VSOCK_CID_HYPERVISOR,
            5003,
            "vsock://0:5003",
        ),
        ("vsock://42:5004", 42, 5004, "vsock://42:5004"),
        (
            "vsock://4294967295:5005",
            VSOCK_CID_ANY,
            5005,
            "vsock://any:5005",
        ),
    ] {
        let parsed = TransportEndpoint::from_str(input).unwrap();
        assert_eq!(
            parsed,
            TransportEndpoint::Vsock {
                cid: expected_cid,
                port: expected_port,
            },
            "input={input}"
        );
        assert!(!parsed.is_unix());
        assert_eq!(parsed.unix_path(), None);
        assert!(!parsed.supports_local_fd_passing());
        assert_eq!(parsed.to_string(), expected_display);
        assert_eq!(
            TransportEndpoint::from_str(&parsed.to_string()).unwrap(),
            parsed,
            "roundtrip failed for {input}"
        );
    }
}

#[test]
fn test_transport_endpoint_rejects_malformed_inputs() {
    let invalid_cases = [
        "",
        "/tmp/bad\0.sock",
        "unix://",
        "unix:///tmp/bad\0.sock",
        "http://127.0.0.1:4444",
        "ssh://host:22",
        "://missing-scheme",
        "tcp://",
        "tcp://127.0.0.1",
        "tcp://127.0.0.1:",
        "tcp://:4444",
        "tcp://127.0.0.1:abc",
        "tcp://127.0.0.1:65536",
        "tcp://127.0.0.1:+4444",
        "tcp://127.0.0.1:-1",
        "tcp://::1:4444",
        "tcp://[::1]",
        "tcp://[::1]:",
        "tcp://[::1]:abc",
        "tcp://[::1]:70000",
        "tcp://[]:4444",
        "tcp://[not-ipv6]:4444",
        "tcp://[::1:4444",
        "tcp://::1]:4444",
        "tcp://127.0.0.1:4444/extra",
        "tcp://127.0.0.1:4444?query=1",
        "tcp://127.0.0.1:4444#frag",
        "tcp://user@127.0.0.1:4444",
        "tcp://127.0.0.1 :4444",
        "tcp://127.0.0.1:4444\n",
        "tcp://127.0.0.1:4444\0",
        "vsock://",
        "vsock://2",
        "vsock://:5000",
        "vsock://2:",
        "vsock://2:5000:1",
        "vsock://unknown:5000",
        "vsock://+2:5000",
        "vsock://2:+5000",
        "vsock://-1:5000",
        "vsock://4294967296:5000",
        "vsock://2:4294967296",
        "vsock://2:5000/path",
        "vsock://2:5000?q=1",
        "vsock://2:5000 ",
        "vsock://2:5000\t",
    ];
    for raw in invalid_cases {
        assert!(
            TransportEndpoint::from_str(raw).is_err(),
            "Expected TransportEndpoint::from_str({raw:?}) to fail."
        );
    }

    let scheme_err = TransportEndpoint::from_str("ftp://127.0.0.1:4444").unwrap_err();
    let msg = format!("{scheme_err:#}");
    assert!(
        msg.contains("unix://")
            && msg.contains("tcp://")
            && msg.contains("vsock://")
            && msg.contains("quic://"),
        "Unknown scheme error should list supported schemes: {msg}"
    );
}

#[test]
fn test_quic_endpoint_parsing_display_roundtrip_and_validation() {
    let id_lower = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let id_upper = id_lower.to_ascii_uppercase();

    // Server bind endpoints (IPv4, IPv6, ephemeral port 0, opt-in relay/mDNS).
    for (input, expected, expected_display) in [
        (
            "quic://0.0.0.0:4443",
            QuicEndpoint::bind("0.0.0.0", 4443),
            "quic://0.0.0.0:4443",
        ),
        (
            "QUIC://[::]:4443",
            QuicEndpoint::bind("::", 4443),
            "quic://[::]:4443",
        ),
        (
            "quic://127.0.0.1:0?mdns=true",
            QuicEndpoint {
                endpoint_id: None,
                addrs: vec![QuicHostPort {
                    host: "127.0.0.1".to_string(),
                    port: 0,
                }],
                relay: QuicRelaySetting::Disabled,
                mdns: true,
            },
            "quic://127.0.0.1:0?mdns=true",
        ),
        (
            "quic://0.0.0.0:4443?relay=default&mdns=false",
            QuicEndpoint {
                endpoint_id: None,
                addrs: vec![QuicHostPort {
                    host: "0.0.0.0".to_string(),
                    port: 4443,
                }],
                relay: QuicRelaySetting::Default,
                mdns: false,
            },
            "quic://0.0.0.0:4443?relay=default",
        ),
        (
            "quic://0.0.0.0:4443?relay=https://relay.example.com:8443/path",
            QuicEndpoint {
                endpoint_id: None,
                addrs: vec![QuicHostPort {
                    host: "0.0.0.0".to_string(),
                    port: 4443,
                }],
                relay: QuicRelaySetting::Custom("https://relay.example.com:8443/path".to_string()),
                mdns: false,
            },
            "quic://0.0.0.0:4443?relay=https://relay.example.com:8443/path",
        ),
    ] {
        let parsed = TransportEndpoint::from_str(input).unwrap();
        assert!(parsed.is_quic());
        assert_eq!(parsed.kind_name(), "quic");
        assert!(!parsed.supports_local_fd_passing());
        assert_eq!(parsed, TransportEndpoint::Quic(expected.clone()));
        assert_eq!(parsed.to_string(), expected_display);
        assert_eq!(QuicEndpoint::from_str(input).unwrap(), expected);
        assert_eq!(
            TransportEndpoint::from_str(&parsed.to_string()).unwrap(),
            parsed
        );
        // Server bind forms must be rejected by `validate_for_client`.
        assert!(parsed.validate_for_client(false).is_err());
        assert!(parsed.validate_for_client(true).is_err());
    }

    // Client connect forms: ID@addr, multi-addr, uppercase hex normalization,
    // bare ID with `?mdns=true` or `?relay=...`.
    let client_multi = format!("quic://{id_upper}@10.0.0.5:4443,[2001:db8::1]:4444");
    let parsed_multi = TransportEndpoint::from_str(&client_multi).unwrap();
    let expected_multi = QuicEndpoint {
        endpoint_id: Some(id_lower.to_string()),
        addrs: vec![
            QuicHostPort {
                host: "10.0.0.5".to_string(),
                port: 4443,
            },
            QuicHostPort {
                host: "2001:db8::1".to_string(),
                port: 4444,
            },
        ],
        relay: QuicRelaySetting::Disabled,
        mdns: false,
    };
    assert_eq!(parsed_multi, TransportEndpoint::Quic(expected_multi));
    assert_eq!(
        parsed_multi.to_string(),
        format!("quic://{id_lower}@10.0.0.5:4443,[2001:db8::1]:4444")
    );
    // QUIC is mutually authenticated TLS 1.3 and does NOT require allow_insecure_tcp.
    parsed_multi.validate_for_client(false).unwrap();
    assert_eq!(
        TransportEndpoint::from_str(&parsed_multi.to_string()).unwrap(),
        parsed_multi
    );

    let client_mdns = TransportEndpoint::from_str(&format!("quic://{id_lower}?mdns=true")).unwrap();
    client_mdns.validate_for_client(false).unwrap();
    assert_eq!(
        client_mdns.to_string(),
        format!("quic://{id_lower}?mdns=true")
    );

    // EndpointId-only `?relay=default` parses for display roundtrip, but fails
    // client validation because `presets::Minimal` has no address lookup to
    // discover the peer's home relay without direct addrs or mDNS.
    let client_relay =
        TransportEndpoint::from_str(&format!("quic://{id_lower}?relay=default")).unwrap();
    assert!(client_relay.validate_for_client(false).is_err());
    assert_eq!(
        client_relay.to_string(),
        format!("quic://{id_lower}?relay=default")
    );
    TransportEndpoint::from_str(&format!(
        "quic://{id_lower}?relay=https://relay.example.com"
    ))
    .unwrap()
    .validate_for_client(false)
    .unwrap();
    TransportEndpoint::from_str(&format!("quic://{id_lower}@10.0.0.5:4443?relay=default"))
        .unwrap()
        .validate_for_client(false)
        .unwrap();

    // RON roundtrip for both `TransportEndpoint` and `QuicEndpoint`.
    let ron_str = ron::to_string(&parsed_multi).unwrap();
    assert_eq!(
        ron::from_str::<TransportEndpoint>(&ron_str).unwrap(),
        parsed_multi
    );
    assert_eq!(
        ron::from_str::<QuicEndpoint>(&ron_str).unwrap(),
        parsed_multi.as_quic().unwrap().clone()
    );
    assert!(ron::from_str::<QuicEndpoint>(r#""tcp://127.0.0.1:4444""#).is_err());

    // Client endpoint with bare ID and neither direct addr nor mDNS/relay fails client validation.
    let unreachable_client = TransportEndpoint::from_str(&format!("quic://{id_lower}")).unwrap();
    assert!(unreachable_client.validate_for_client(false).is_err());

    // Client endpoint with port 0 fails client validation.
    let port_zero_client =
        TransportEndpoint::from_str(&format!("quic://{id_lower}@127.0.0.1:0")).unwrap();
    assert!(port_zero_client.validate_for_client(false).is_err());

    // Malformed QUIC URIs rejected loudly.
    let invalid_quic = [
        "quic://",
        "quic://?mdns=true",
        "quic://not-hex",
        "quic://0123@127.0.0.1:4443",
        "quic://zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz@127.0.0.1:4443",
        &format!("quic://{id_lower}@"),
        &format!("quic://{id_lower}@127.0.0.1:4443,"),
        &format!("quic://{id_lower}@127.0.0.1:4443?unknown=1"),
        &format!("quic://{id_lower}@127.0.0.1:4443?mdns=maybe"),
        &format!("quic://{id_lower}@127.0.0.1:4443?mdns=true&mdns=false"),
        &format!("quic://{id_lower}@127.0.0.1:4443?relay=default&relay=disabled"),
        &format!("quic://{id_lower}@127.0.0.1:4443?relay=ftp://bad.example"),
        &format!("quic://{id_lower}@127.0.0.1:4443?relay=https://relay.example.com?extra=1"),
        &format!("quic://{id_lower}@127.0.0.1:4443?relay=https://relay.example.com/a\tb"),
        &format!("quic://{id_lower}@127.0.0.1:4443#fragment"),
        &format!("quic://{id_lower}@127.0.0.1:4443/path"),
        "quic://127.0.0.1:4443 ",
        "quic://127.0.0.1:4443\0",
        "quic://127.0.0.1:4443?badparam",
    ];
    for raw in invalid_quic {
        assert!(
            TransportEndpoint::from_str(raw).is_err(),
            "Expected invalid QUIC endpoint {raw:?} to fail."
        );
    }

    // Without `--features quic`, bind/connect fail loudly with actionable message.
    #[cfg(not(feature = "quic"))]
    {
        let bind_err = TransportListener::bind(
            &TransportEndpoint::Quic(QuicEndpoint::bind("127.0.0.1", 0)),
            &TransportBindOptions::default(),
        )
        .unwrap_err();
        assert!(format!("{bind_err:#}").contains("--features quic"));
        let conn_err = TransportStream::connect(&parsed_multi, TransportConnectOptions::default())
            .unwrap_err();
        assert!(format!("{conn_err:#}").contains("--features quic"));
    }
}

#[test]
fn test_quic_handshake_limiter_per_source_cap_and_retry_under_load() {
    use std::net::IpAddr;
    use std::net::Ipv4Addr;

    let limiter = QuicHandshakeLimiter::new(4, 2, 2);
    let ip_a = QuicHandshakeSource::from_ip(IpAddr::V4(Ipv4Addr::new(192, 0, 2, 1)));
    let ip_a_mapped =
        QuicHandshakeSource::from_ip(IpAddr::V6(Ipv4Addr::new(192, 0, 2, 1).to_ipv6_mapped()));
    let ip_b = QuicHandshakeSource::from_ip(IpAddr::V4(Ipv4Addr::new(192, 0, 2, 2)));
    let relay_peer = QuicHandshakeSource::RelayPeer([0xAB; 32]);

    // IPv4 and its IPv4-mapped IPv6 form share the same per-source bucket (cap 2).
    let p1 = match limiter.try_admit(ip_a, false) {
        QuicHandshakeDecision::Allow(permit) => permit,
        other => panic!("expected Allow, got {other:?}"),
    };
    let p2 = match limiter.try_admit(ip_a_mapped, false) {
        QuicHandshakeDecision::Allow(permit) => permit,
        other => panic!("expected Allow, got {other:?}"),
    };
    assert!(matches!(
        limiter.try_admit(ip_a, true),
        QuicHandshakeDecision::RejectPerSourceLimit
    ));
    assert_eq!(limiter.active_total(), 2);
    assert_eq!(limiter.tracked_sources(), 1);

    // At retry_threshold (2), unvalidated peers trigger Retry without consuming a slot,
    // while validated peers can claim the reserved upper half (slots 2..4).
    assert!(matches!(
        limiter.try_admit(ip_b, false),
        QuicHandshakeDecision::Retry
    ));
    assert_eq!(limiter.active_total(), 2);
    let p3 = match limiter.try_admit(ip_b, true) {
        QuicHandshakeDecision::Allow(permit) => permit,
        other => panic!("expected Allow for validated peer, got {other:?}"),
    };
    let p4 = match limiter.try_admit(relay_peer, true) {
        QuicHandshakeDecision::Allow(permit) => permit,
        other => panic!("expected Allow for relay peer, got {other:?}"),
    };
    assert!(matches!(
        limiter.try_admit(QuicHandshakeSource::Other, true),
        QuicHandshakeDecision::RejectGlobalLimit
    ));

    // Dropping permits releases slots and prunes empty per-source map entries.
    drop((p1, p2, p3, p4));
    assert_eq!(limiter.active_total(), 0);
    assert_eq!(limiter.tracked_sources(), 0);
    assert!(matches!(
        limiter.try_admit(ip_a, false),
        QuicHandshakeDecision::Allow(_)
    ));
}

#[test]
fn test_transport_endpoint_ron_backwards_compatibility() {
    #[derive(Debug, Eq, PartialEq, Deserialize)]
    struct OptWrapper {
        socket: Option<TransportEndpoint>,
    }

    let opts = Options::default().with_default_extension(Extensions::IMPLICIT_SOME);

    // Existing legacy RON configs store bare Unix socket paths as strings.
    let legacy: OptWrapper = opts
        .from_str(r#"(socket: "/run/user/1000/wprs.sock")"#)
        .unwrap();
    assert_eq!(
        legacy.socket,
        Some(TransportEndpoint::Unix(PathBuf::from(
            "/run/user/1000/wprs.sock"
        )))
    );
    assert_eq!(
        ron::to_string(&legacy.socket.unwrap()).unwrap(),
        r#""/run/user/1000/wprs.sock""#
    );

    // Direct TCP and vsock URI strings roundtrip identically through RON.
    for (ron_input, expected, expected_ron) in [
        (
            r#"(socket: "tcp://127.0.0.1:4444")"#,
            TransportEndpoint::Tcp {
                host: "127.0.0.1".to_string(),
                port: 4444,
            },
            r#""tcp://127.0.0.1:4444""#,
        ),
        (
            r#"(socket: "tcp://[::1]:4444")"#,
            TransportEndpoint::Tcp {
                host: "::1".to_string(),
                port: 4444,
            },
            r#""tcp://[::1]:4444""#,
        ),
        (
            r#"(socket: "vsock://any:5000")"#,
            TransportEndpoint::Vsock {
                cid: VSOCK_CID_ANY,
                port: 5000,
            },
            r#""vsock://any:5000""#,
        ),
    ] {
        let parsed: OptWrapper = opts.from_str(ron_input).unwrap();
        assert_eq!(parsed.socket, Some(expected.clone()));
        assert_eq!(ron::to_string(&expected).unwrap(), expected_ron);
    }

    assert!(
        opts.from_str::<OptWrapper>(r#"(socket: "ftp://127.0.0.1:21")"#)
            .is_err()
    );
}

#[test]
fn test_validate_tcp_addr_policy_and_client_validation() {
    // All plaintext TCP addresses — including loopback and IPv4-mapped loopback
    // — fail loudly without opt-in and succeed with opt-in.
    for addr in [
        SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 4444),
        SocketAddr::new(IpAddr::V4(Ipv4Addr::new(127, 0, 1, 1)), 4444),
        SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), 4444),
        SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 4444),
        SocketAddr::new(IpAddr::V4(Ipv4Addr::new(192, 0, 2, 10)), 4444),
        SocketAddr::new(IpAddr::V4(Ipv4Addr::new(10, 20, 30, 40)), 4444),
        SocketAddr::new(IpAddr::V6(Ipv6Addr::UNSPECIFIED), 4444),
        SocketAddr::new(IpAddr::V6("2001:db8::1".parse().unwrap()), 4444),
        SocketAddr::new(IpAddr::V6("::ffff:127.0.0.1".parse().unwrap()), 4444),
    ] {
        let err = validate_tcp_addr_policy(&addr, false, "bind").unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("--allow-insecure-tcp") && msg.contains("unencrypted"),
            "Policy error should be actionable for {addr}: {msg}"
        );
        validate_tcp_addr_policy(&addr, false, "connect").unwrap_err();
        validate_tcp_addr_policy(&addr, true, "bind").unwrap();
        validate_tcp_addr_policy(&addr, true, "connect").unwrap();
    }

    // Client endpoint static validation catches port 0, wildcard vsock CID, and
    // any plaintext TCP endpoint (including loopback/hostnames) without opt-in.
    assert!(
        TransportEndpoint::from_str("tcp://127.0.0.1:0")
            .unwrap()
            .validate_for_client(true)
            .is_err()
    );
    for raw in [
        "tcp://127.0.0.1:4444",
        "tcp://[::1]:4444",
        "tcp://localhost:4444",
        "tcp://192.0.2.1:4444",
    ] {
        let ep = TransportEndpoint::from_str(raw).unwrap();
        assert!(
            ep.validate_for_client(false).is_err(),
            "{raw} must be rejected without allow_insecure_tcp"
        );
        assert!(
            ep.validate_for_client(true).is_ok(),
            "{raw} must be accepted with allow_insecure_tcp"
        );
    }
    assert!(
        TransportEndpoint::from_str("vsock://any:5000")
            .unwrap()
            .validate_for_client(true)
            .is_err()
    );
    assert!(
        TransportEndpoint::from_str("vsock://host:0")
            .unwrap()
            .validate_for_client(true)
            .is_err()
    );
    assert!(
        TransportEndpoint::from_str("vsock://host:5000")
            .unwrap()
            .validate_for_client(false)
            .is_ok()
    );

    let cap = write_buffer_capacity();
    assert!(
        (DEFAULT_SOCKET_BUF_BYTES..=MAX_SOCKET_BUF_BYTES).contains(&cap),
        "write_buffer_capacity() {cap} out of expected bounds"
    );
}

#[test]
fn test_vsock_allowed_cid_parsing_and_policy() {
    assert_eq!(parse_vsock_allowed_cid("host").unwrap(), VSOCK_CID_HOST);
    assert_eq!(parse_vsock_allowed_cid("HOST").unwrap(), VSOCK_CID_HOST);
    assert_eq!(
        parse_vsock_allowed_cid("hypervisor").unwrap(),
        VSOCK_CID_HYPERVISOR
    );
    assert_eq!(parse_vsock_allowed_cid("local").unwrap(), VSOCK_CID_LOCAL);
    assert_eq!(parse_vsock_allowed_cid("3").unwrap(), 3);
    assert_eq!(parse_vsock_allowed_cid("4294967294").unwrap(), u32::MAX - 1);

    for bad in [
        "",
        "any",
        "ANY",
        "4294967295",
        "4294967296",
        "-1",
        "+3",
        "guest",
    ] {
        assert!(
            parse_vsock_allowed_cid(bad).is_err(),
            "Expected parse_vsock_allowed_cid({bad:?}) to fail."
        );
    }

    assert!(!is_vsock_peer_cid_allowed(VSOCK_CID_HOST, &[]));
    assert!(is_vsock_peer_cid_allowed(
        VSOCK_CID_HOST,
        &[VSOCK_CID_HOST, 3]
    ));
    assert!(!is_vsock_peer_cid_allowed(4, &[VSOCK_CID_HOST, 3]));
    assert!(!is_vsock_peer_cid_allowed(VSOCK_CID_ANY, &[VSOCK_CID_ANY]));
}

#[test]
fn test_parse_linux_tcp_info_gating_and_truncation() {
    assert_eq!(parse_linux_tcp_info(&[]), None);
    assert_eq!(parse_linux_tcp_info(&[1u8; TCP_INFO_OFFSET_RTT + 3]), None);

    // Non-established state is ignored.
    let mut short = vec![0u8; TCP_INFO_OFFSET_RTT + 4];
    short[TCP_INFO_OFFSET_STATE] = 2; // TCP_SYN_SENT
    short[TCP_INFO_OFFSET_RTT..TCP_INFO_OFFSET_RTT + 4].copy_from_slice(&12_000u32.to_ne_bytes());
    assert_eq!(parse_linux_tcp_info(&short), None);

    // Short prefix returns `rtt` only without out-of-bounds reads.
    short[TCP_INFO_OFFSET_STATE] = 1; // TCP_ESTABLISHED
    let parsed_short = parse_linux_tcp_info(&short).unwrap();
    assert_eq!(parsed_short.rtt, Some(Duration::from_micros(12_000)));
    assert_eq!(parsed_short.min_rtt, None);
    assert_eq!(parsed_short.notsent_bytes, None);
    assert_eq!(parsed_short.delivery_rate_bps, None);

    // Full prefix: non-app-limited delivery rate converts bytes/s -> bits/s.
    let mut full = vec![0u8; TCP_INFO_MIN_DELIVERY_RATE_LEN];
    full[TCP_INFO_OFFSET_STATE] = 1;
    full[TCP_INFO_OFFSET_RTT..TCP_INFO_OFFSET_RTT + 4].copy_from_slice(&25_000u32.to_ne_bytes());
    full[TCP_INFO_OFFSET_NOTSENT_BYTES..TCP_INFO_OFFSET_NOTSENT_BYTES + 4]
        .copy_from_slice(&8_192u32.to_ne_bytes());
    full[TCP_INFO_OFFSET_MIN_RTT..TCP_INFO_OFFSET_MIN_RTT + 4]
        .copy_from_slice(&20_000u32.to_ne_bytes());
    full[TCP_INFO_OFFSET_DELIVERY_RATE..TCP_INFO_OFFSET_DELIVERY_RATE + 8]
        .copy_from_slice(&12_500_000u64.to_ne_bytes()); // 100 Mbps
    let parsed_full = parse_linux_tcp_info(&full).unwrap();
    assert_eq!(parsed_full.rtt, Some(Duration::from_micros(25_000)));
    assert_eq!(parsed_full.min_rtt, Some(Duration::from_micros(20_000)));
    assert_eq!(parsed_full.notsent_bytes, Some(8_192));
    assert_eq!(parsed_full.delivery_rate_bps, Some(100_000_000));
    assert!(!parsed_full.delivery_rate_app_limited);

    // App-limited flag suppresses `delivery_rate_bps`.
    #[cfg(target_endian = "little")]
    {
        full[TCP_INFO_OFFSET_FLAGS2] = 0x01;
    }
    #[cfg(target_endian = "big")]
    {
        full[TCP_INFO_OFFSET_FLAGS2] = 0x80;
    }
    let parsed_limited = parse_linux_tcp_info(&full).unwrap();
    assert!(parsed_limited.delivery_rate_app_limited);
    assert_eq!(parsed_limited.delivery_rate_bps, None);

    // Uninitialized `tcpi_min_rtt` (`0` or `u32::MAX`) and `tcpi_rtt == 0` map to `None`.
    full[TCP_INFO_OFFSET_FLAGS2] = 0;
    full[TCP_INFO_OFFSET_RTT..TCP_INFO_OFFSET_RTT + 4].copy_from_slice(&0u32.to_ne_bytes());
    full[TCP_INFO_OFFSET_MIN_RTT..TCP_INFO_OFFSET_MIN_RTT + 4]
        .copy_from_slice(&u32::MAX.to_ne_bytes());
    let parsed_sentinel = parse_linux_tcp_info(&full).unwrap();
    assert_eq!(parsed_sentinel.rtt, None);
    assert_eq!(parsed_sentinel.min_rtt, None);
    full[TCP_INFO_OFFSET_MIN_RTT..TCP_INFO_OFFSET_MIN_RTT + 4].copy_from_slice(&0u32.to_ne_bytes());
    assert_eq!(parse_linux_tcp_info(&full).unwrap().min_rtt, None);
}

fn assert_tcp_tuning_applied(stream: &TransportStream, side: &str) {
    let TransportStream::Tcp(tcp) = stream else {
        panic!("Expected TransportStream::Tcp on {side}.");
    };
    let sock = SockRef::from(tcp);
    assert!(
        sock.tcp_nodelay().unwrap(),
        "TCP_NODELAY must be enabled on {side}."
    );
    assert!(
        sock.keepalive().unwrap(),
        "SO_KEEPALIVE must be enabled on {side}."
    );
    #[cfg(any(target_os = "linux", target_os = "android"))]
    assert!(
        sock.tcp_notsent_lowat().unwrap() > 0,
        "TCP_NOTSENT_LOWAT must be > 0 on {side}."
    );
    #[cfg(target_os = "linux")]
    assert!(
        sock.tcp_user_timeout()
            .unwrap()
            .is_some_and(|dur| !dur.is_zero()),
        "TCP_USER_TIMEOUT must be > 0 on {side}."
    );
}

fn allow_tcp_bind_opts() -> TransportBindOptions {
    TransportBindOptions {
        allow_insecure_tcp: true,
        tcp_bbr: false,
        vsock_allowed_cids: Vec::new(),
    }
}

fn allow_tcp_connect_opts() -> TransportConnectOptions {
    TransportConnectOptions {
        allow_insecure_tcp: true,
        tcp_bbr: false,
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_tcp_loopback_ipv4_bind_connect_tuning_and_io() {
    let bind_ep = TransportEndpoint::from_str("tcp://127.0.0.1:0").unwrap();
    assert!(
        TransportListener::bind(&bind_ep, &TransportBindOptions::default()).is_err(),
        "Loopback TCP bind must require allow_insecure_tcp."
    );
    #[cfg(target_os = "linux")]
    let (baseline_rcvbuf, baseline_sndbuf) = {
        let baseline_sock = TcpListener::bind("127.0.0.1:0").unwrap();
        let sock = SockRef::from(&baseline_sock);
        (
            sock.recv_buffer_size().unwrap(),
            sock.send_buffer_size().unwrap(),
        )
    };

    let (listener, guard) = TransportListener::bind(&bind_ep, &allow_tcp_bind_opts()).unwrap();
    assert!(guard.is_none());
    assert!(!listener.supports_local_fd_passing());

    #[cfg(target_os = "linux")]
    {
        // Linux TCP listeners must not have SO_RCVBUF/SO_SNDBUF locked to rmem_max/wmem_max.
        let sock = SockRef::from(&listener);
        assert_eq!(sock.recv_buffer_size().unwrap(), baseline_rcvbuf);
        assert_eq!(sock.send_buffer_size().unwrap(), baseline_sndbuf);
    }

    let bound_ep = listener.local_endpoint().unwrap();
    match &bound_ep {
        TransportEndpoint::Tcp { host, port } => {
            assert_eq!(host, "127.0.0.1");
            assert_ne!(*port, 0);
        },
        other => panic!("Expected bound TCP endpoint, got {other:?}"),
    }

    assert!(
        TransportStream::connect(&bound_ep, TransportConnectOptions::default()).is_err(),
        "Loopback TCP connect must require allow_insecure_tcp."
    );

    let accept_thread = thread::spawn(move || listener.accept().unwrap());
    let mut client = TransportStream::connect(&bound_ep, allow_tcp_connect_opts()).unwrap();
    let mut server = accept_thread.join().unwrap();

    assert!(!client.supports_local_fd_passing());
    assert!(!server.supports_local_fd_passing());
    assert!(!client.is_vsock());
    assert!(client.as_unix_mut().is_none());
    assert!(server.as_unix_mut().is_none());

    assert_tcp_tuning_applied(&client, "client");
    assert_tcp_tuning_applied(&server, "server");

    #[cfg(all(target_os = "linux", not(miri)))]
    {
        // Loopback TCP streams report `read_tcp_info` directly, while
        // `poll_direct_link_stats` returns `None` so SSH tunnels stay on
        // app-level measurements.
        if let TransportStream::Tcp(tcp) = &client {
            assert!(read_tcp_info(tcp).is_some());
        }
        assert_eq!(client.poll_direct_link_stats(), None);
        assert_eq!(server.poll_direct_link_stats(), None);
    }

    client.write_all(b"ping-tcp-v4").unwrap();
    client.flush().unwrap();
    let mut buf = [0u8; 11];
    server.read_exact(&mut buf).unwrap();
    assert_eq!(&buf, b"ping-tcp-v4");

    server.write_all(b"pong-tcp-v4").unwrap();
    server.flush().unwrap();
    client.read_exact(&mut buf).unwrap();
    assert_eq!(&buf, b"pong-tcp-v4");
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_tcp_loopback_ipv6_bind_connect_and_tuning() {
    let bind_ep = TransportEndpoint::from_str("tcp://[::1]:0").unwrap();
    let (listener, guard) = match TransportListener::bind(&bind_ep, &allow_tcp_bind_opts()) {
        Ok(res) => res,
        Err(err) => {
            if let Some(io_err) = err.downcast_ref::<io::Error>()
                && matches!(
                    io_err.kind(),
                    io::ErrorKind::AddrNotAvailable | io::ErrorKind::Unsupported
                )
            {
                return;
            }
            if err.chain().any(|cause| {
                cause
                    .downcast_ref::<io::Error>()
                    .and_then(io::Error::raw_os_error)
                    .is_some_and(|code| {
                        code == nix::errno::Errno::EAFNOSUPPORT as i32
                            || code == nix::errno::Errno::EADDRNOTAVAIL as i32
                    })
            }) {
                return;
            }
            panic!("Unexpected failure binding IPv6 loopback: {err:#}");
        },
    };
    assert!(guard.is_none());
    let bound_ep = listener.local_endpoint().unwrap();
    assert!(
        bound_ep.to_string().starts_with("tcp://[::1]:"),
        "Unexpected bound IPv6 endpoint: {bound_ep}"
    );
    assert_eq!(
        TransportEndpoint::from_str(&bound_ep.to_string()).unwrap(),
        bound_ep
    );

    let accept_thread = thread::spawn(move || listener.accept().unwrap());
    let mut client = TransportStream::connect(&bound_ep, allow_tcp_connect_opts()).unwrap();
    let mut server = accept_thread.join().unwrap();

    assert_tcp_tuning_applied(&client, "ipv6 client");
    assert_tcp_tuning_applied(&server, "ipv6 server");

    client.write_all(b"v6ok").unwrap();
    client.flush().unwrap();
    let mut buf = [0u8; 4];
    server.read_exact(&mut buf).unwrap();
    assert_eq!(&buf, b"v6ok");
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_tcp_non_loopback_bind_and_connect_policy_enforced() {
    let wildcard = TransportEndpoint::from_str("tcp://0.0.0.0:0").unwrap();
    let err = TransportListener::bind(&wildcard, &TransportBindOptions::default()).unwrap_err();
    assert!(
        format!("{err:#}").contains("--allow-insecure-tcp"),
        "Expected opt-in guidance: {err:#}"
    );

    let (listener, guard) = TransportListener::bind(&wildcard, &allow_tcp_bind_opts()).unwrap();
    assert!(guard.is_none());
    let bound = listener.local_endpoint().unwrap();
    assert!(matches!(bound, TransportEndpoint::Tcp { port, .. } if port != 0));
    drop(listener);

    // Non-loopback client connect fails immediately via policy before dialing.
    let remote = TransportEndpoint::from_str("tcp://192.0.2.1:4444").unwrap();
    let connect_err =
        TransportStream::connect(&remote, TransportConnectOptions::default()).unwrap_err();
    assert!(
        format!("{connect_err:#}").contains("--allow-insecure-tcp"),
        "Expected policy rejection on client connect: {connect_err:#}"
    );

    // Ephemeral port 0 is rejected on client connect even when allowed.
    let zero_port = TransportEndpoint::from_str("tcp://127.0.0.1:0").unwrap();
    assert!(TransportStream::connect(&zero_port, allow_tcp_connect_opts()).is_err());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_apply_socket_qos_sets_tos_before_so_priority() {
    let udp4 = UdpSocket::bind("127.0.0.1:0").unwrap();
    apply_socket_qos(&udp4, false, TrafficClass::InteractiveVideo);
    let sock4 = SockRef::from(&udp4);
    assert_eq!(sock4.tos_v4().unwrap(), 0x88);
    #[cfg(any(target_os = "linux", target_os = "android", target_os = "fuchsia"))]
    assert_eq!(sock4.priority().unwrap(), 5);

    apply_socket_qos(&udp4, false, TrafficClass::Audio);
    assert_eq!(sock4.tos_v4().unwrap(), 0xb8);
    #[cfg(any(target_os = "linux", target_os = "android", target_os = "fuchsia"))]
    assert_eq!(sock4.priority().unwrap(), 6);

    if let Ok(udp6) = UdpSocket::bind("[::1]:0") {
        apply_socket_qos(&udp6, true, TrafficClass::InteractiveVideo);
        let sock6 = SockRef::from(&udp6);
        assert_eq!(sock6.tclass_v6().unwrap(), 0x88);
        #[cfg(any(target_os = "linux", target_os = "android", target_os = "fuchsia"))]
        assert_eq!(sock6.priority().unwrap(), 5);
    }
}

#[cfg(target_os = "linux")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_tcp_bbr_opt_in_sets_congestion_control_when_available() {
    let available = fs::read_to_string("/proc/sys/net/ipv4/tcp_available_congestion_control")
        .unwrap_or_default();
    let bbr_available = available.split_whitespace().any(|alg| alg == "bbr");

    let bind_ep = TransportEndpoint::from_str("tcp://127.0.0.1:0").unwrap();
    let (listener, _) = TransportListener::bind(
        &bind_ep,
        &TransportBindOptions {
            allow_insecure_tcp: true,
            tcp_bbr: true,
            vsock_allowed_cids: Vec::new(),
        },
    )
    .unwrap();
    let bound_ep = listener.local_endpoint().unwrap();
    let accept_thread = thread::spawn(move || listener.accept().unwrap());
    let client = TransportStream::connect(
        &bound_ep,
        TransportConnectOptions {
            allow_insecure_tcp: true,
            tcp_bbr: true,
        },
    )
    .unwrap();
    let server = accept_thread.join().unwrap();

    if bbr_available {
        for stream in [&client, &server] {
            let TransportStream::Tcp(tcp) = stream else {
                unreachable!();
            };
            let raw = SockRef::from(tcp).tcp_congestion().unwrap();
            let alg = raw.split(|&b| b == 0).next().unwrap_or(&[]);
            if alg != b"bbr"
                && let Err(err) = SockRef::from(tcp).set_tcp_congestion(b"bbr")
                && matches!(
                    err.raw_os_error(),
                    Some(code)
                        if code == nix::errno::Errno::EPERM as i32
                            || code == nix::errno::Errno::EACCES as i32
                            || code == nix::errno::Errno::ENOENT as i32
                )
            {
                return;
            }
            assert_eq!(alg, b"bbr", "Expected TCP_CONGESTION=bbr when opted in.");
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_unix_uri_bind_connect_roundtrip_and_cleanup() {
    static NEXT_ID: AtomicU64 = AtomicU64::new(0);
    let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    // Keep Unix socket paths below macOS's 103-byte `sun_path` limit when `$TMPDIR` is long.
    #[cfg(target_os = "macos")]
    let base = PathBuf::from("/tmp");
    #[cfg(not(target_os = "macos"))]
    let base = env::temp_dir();
    let root = base.join(format!("wprs-tx-u-{}-{seq}", process::id()));
    let sock_path = root.join("nested").join("wprs.sock");
    let endpoint = TransportEndpoint::from_str(&format!("unix://{}", sock_path.display())).unwrap();

    let (listener, guard) =
        TransportListener::bind(&endpoint, &TransportBindOptions::default()).unwrap();
    assert!(guard.is_some());
    assert!(listener.supports_local_fd_passing());
    assert_eq!(
        listener.local_endpoint().unwrap(),
        TransportEndpoint::Unix(sock_path.clone())
    );

    let accept_thread = thread::spawn(move || listener.accept().unwrap());
    let mut client =
        TransportStream::connect(&endpoint, TransportConnectOptions::default()).unwrap();
    let mut server = accept_thread.join().unwrap();

    assert!(client.supports_local_fd_passing());
    assert!(server.supports_local_fd_passing());
    assert!(client.as_unix_mut().is_some());
    assert!(server.as_unix_mut().is_some());
    assert_eq!(client.poll_direct_link_stats(), None);

    client.write_all(b"unix-ok").unwrap();
    client.flush().unwrap();
    let mut buf = [0u8; 7];
    server.read_exact(&mut buf).unwrap();
    assert_eq!(&buf, b"unix-ok");

    drop(client);
    drop(server);
    drop(guard);
    assert!(!sock_path.exists());
    let _ = std::fs::remove_dir_all(&root);
}

#[cfg(all(target_os = "linux", not(miri)))]
fn read_vsock_u64_sockopt<F: AsFd>(fd: &F, optname: nix::libc::c_int) -> io::Result<u64> {
    let mut value = 0u64;
    let mut len = std::mem::size_of::<u64>() as nix::libc::socklen_t;
    // SAFETY: `fd` is an open borrowed descriptor; `value` and `len` are live,
    // exclusively owned, aligned stack locals with `len == size_of::<u64>()`.
    let rc = unsafe {
        nix::libc::getsockopt(
            fd.as_fd().as_raw_fd(),
            nix::libc::AF_VSOCK,
            optname,
            std::ptr::from_mut(&mut value).cast::<nix::libc::c_void>(),
            std::ptr::from_mut(&mut len),
        )
    };
    if rc == 0 {
        Ok(value)
    } else {
        Err(io::Error::last_os_error())
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_vsock_client_validation_and_kernel_bind_probe() {
    let any_ep = TransportEndpoint::from_str("vsock://any:5000").unwrap();
    assert!(TransportStream::connect(&any_ep, TransportConnectOptions::default()).is_err());

    let zero_port_ep = TransportEndpoint::from_str("vsock://host:0").unwrap();
    assert!(TransportStream::connect(&zero_port_ep, TransportConnectOptions::default()).is_err());

    let bind_ep = TransportEndpoint::Vsock {
        cid: VSOCK_CID_ANY,
        port: u32::MAX, // VMADDR_PORT_ANY
    };
    #[cfg(target_os = "linux")]
    {
        // Empty and wildcard peer-CID allowlists fail closed before calling bind(2).
        assert!(
            TransportListener::bind(&bind_ep, &TransportBindOptions::default()).is_err(),
            "vsock listener bind must fail closed without vsock_allowed_cids."
        );
        assert!(
            TransportListener::bind(
                &bind_ep,
                &TransportBindOptions {
                    allow_insecure_tcp: false,
                    tcp_bbr: false,
                    vsock_allowed_cids: vec![VSOCK_CID_ANY],
                },
            )
            .is_err(),
            "vsock listener bind must reject wildcard VMADDR_CID_ANY in allowlist."
        );

        // Probe real `AF_VSOCK` listener bind; skip cleanly only when the host
        // kernel lacks vsock support (`EAFNOSUPPORT` / `EPROTONOSUPPORT` / `ENODEV`).
        let opts = TransportBindOptions {
            allow_insecure_tcp: false,
            tcp_bbr: false,
            vsock_allowed_cids: vec![VSOCK_CID_HOST],
        };
        match TransportListener::bind(&bind_ep, &opts) {
            Ok((listener, guard)) => {
                assert!(guard.is_none());
                assert!(!listener.supports_local_fd_passing());
                let bound = listener.local_endpoint().unwrap();
                assert!(matches!(bound, TransportEndpoint::Vsock { .. }));

                #[cfg(all(target_os = "linux", not(miri)))]
                {
                    const SO_VM_SOCKETS_BUFFER_SIZE: nix::libc::c_int = 0;
                    const SO_VM_SOCKETS_BUFFER_MAX_SIZE: nix::libc::c_int = 2;
                    let max_sz =
                        read_vsock_u64_sockopt(&listener, SO_VM_SOCKETS_BUFFER_MAX_SIZE).unwrap();
                    let sz = read_vsock_u64_sockopt(&listener, SO_VM_SOCKETS_BUFFER_SIZE).unwrap();
                    assert!(
                        sz > 262_144,
                        "Expected AF_VSOCK buffer size > 256 KiB after enlarge_vsock_buffer, got {sz} (max {max_sz})."
                    );
                    assert!(max_sz >= sz);
                }
            },
            Err(err) => {
                let unsupported = err.chain().any(|cause| {
                    cause
                        .downcast_ref::<io::Error>()
                        .and_then(io::Error::raw_os_error)
                        .is_some_and(|code| {
                            code == nix::errno::Errno::EAFNOSUPPORT as i32
                                || code == nix::errno::Errno::EPROTONOSUPPORT as i32
                                || code == nix::errno::Errno::ENODEV as i32
                        })
                });
                assert!(
                    unsupported,
                    "Unexpected non-AF_VSOCK error probing VsockListener::bind: {err:#}"
                );
            },
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let bind_err =
            TransportListener::bind(&bind_ep, &TransportBindOptions::default()).unwrap_err();
        assert!(format!("{bind_err:#}").contains("only supported on Linux"));
        let conn_ep = TransportEndpoint::from_str("vsock://host:5000").unwrap();
        let conn_err =
            TransportStream::connect(&conn_ep, TransportConnectOptions::default()).unwrap_err();
        assert!(format!("{conn_err:#}").contains("only supported on Linux"));
    }
}

#[test]
fn test_macos_socket_buf_limit_parsing_and_stepdown() {
    // Missing or zero sysctl values fall back to conservative 1 MiB default.
    assert_eq!(
        compute_macos_socket_buf_limit(None),
        MACOS_FALLBACK_SOCKET_BUF_BYTES
    );
    assert_eq!(
        compute_macos_socket_buf_limit(Some(0)),
        MACOS_FALLBACK_SOCKET_BUF_BYTES
    );
    assert_eq!(
        compute_macos_socket_buf_limit(Some(1)),
        MACOS_FALLBACK_SOCKET_BUF_BYTES
    );
    assert_eq!(compute_macos_socket_buf_limit(Some(3)), 2);

    // 75% headroom cap stays below Darwin `sb_max_adj` and caps at MAX_SOCKET_BUF_BYTES.
    assert_eq!(
        compute_macos_socket_buf_limit(Some(8 * 1024 * 1024)),
        MAX_SOCKET_BUF_BYTES
    );
    assert_eq!(
        compute_macos_socket_buf_limit(Some(4 * 1024 * 1024)),
        3 * 1024 * 1024
    );
    assert_eq!(
        compute_macos_socket_buf_limit(Some(2 * 1024 * 1024)),
        1536 * 1024
    );
    assert_eq!(compute_macos_socket_buf_limit(Some(128 * 1024)), 96 * 1024);
    assert_eq!(
        compute_macos_socket_buf_limit(Some(usize::MAX)),
        MAX_SOCKET_BUF_BYTES
    );

    // `parse_macos_maxsockbuf_bytes` handles 32-bit `u_int` and 64-bit values cleanly.
    let mut b4 = [0u8; 8];
    b4[..4].copy_from_slice(&(8u32 * 1024 * 1024).to_ne_bytes());
    assert_eq!(parse_macos_maxsockbuf_bytes(&b4, 4), Some(8 * 1024 * 1024));
    let b8 = (16u64 * 1024 * 1024).to_ne_bytes();
    assert_eq!(parse_macos_maxsockbuf_bytes(&b8, 8), Some(16 * 1024 * 1024));
    assert_eq!(parse_macos_maxsockbuf_bytes(&[0u8; 8], 4), None);
    assert_eq!(parse_macos_maxsockbuf_bytes(&[0u8; 8], 8), None);
    assert_eq!(parse_macos_maxsockbuf_bytes(&b4, 2), None);
    assert_eq!(parse_macos_maxsockbuf_bytes(&b8, 0), None);

    // Descending step-down candidates reach DEFAULT_SOCKET_BUF_BYTES cleanly.
    assert_eq!(
        macos_socket_buf_candidates(MAX_SOCKET_BUF_BYTES),
        vec![
            4 * 1024 * 1024,
            2 * 1024 * 1024,
            1024 * 1024,
            512 * 1024,
            256 * 1024,
        ]
    );
    assert_eq!(
        macos_socket_buf_candidates(3 * 1024 * 1024),
        vec![
            3 * 1024 * 1024,
            1536 * 1024,
            768 * 1024,
            384 * 1024,
            256 * 1024,
        ]
    );
    assert_eq!(macos_socket_buf_candidates(96 * 1024), vec![96 * 1024]);

    // Step-down retries on ENOBUFS/EINVAL and aborts immediately on unrelated errors.
    let candidates = macos_socket_buf_candidates(4 * 1024 * 1024);
    let mut tried = Vec::new();
    let chosen = apply_socket_buf_stepdown(&candidates, |size| {
        tried.push(size);
        if size > 1024 * 1024 {
            Err(io::Error::from_raw_os_error(libc::ENOBUFS))
        } else {
            Ok(())
        }
    })
    .unwrap();
    assert_eq!(chosen, 1024 * 1024);
    assert_eq!(tried, vec![4 * 1024 * 1024, 2 * 1024 * 1024, 1024 * 1024]);

    let mut tried_non_size = Vec::new();
    let err = apply_socket_buf_stepdown(&candidates, |size| {
        tried_non_size.push(size);
        Err(io::Error::from_raw_os_error(libc::EBADF))
    })
    .unwrap_err();
    assert_eq!(err.raw_os_error(), Some(libc::EBADF));
    assert_eq!(tried_non_size, vec![4 * 1024 * 1024]);
}
