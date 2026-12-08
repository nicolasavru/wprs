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

use std::env;
use std::io::Read;
use std::io::Write;
use std::net::IpAddr;
use std::net::Ipv4Addr;
use std::net::Ipv6Addr;
use std::net::SocketAddr;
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
        (
            "vsock://any:5000",
            vsock::VMADDR_CID_ANY,
            5000,
            "vsock://any:5000",
        ),
        ("VSOCK://ANY:0", vsock::VMADDR_CID_ANY, 0, "vsock://any:0"),
        (
            "vsock://host:5001",
            vsock::VMADDR_CID_HOST,
            5001,
            "vsock://host:5001",
        ),
        (
            "vsock://Host:5001",
            vsock::VMADDR_CID_HOST,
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
            vsock::VMADDR_CID_HYPERVISOR,
            5003,
            "vsock://0:5003",
        ),
        ("vsock://42:5004", 42, 5004, "vsock://42:5004"),
        (
            "vsock://4294967295:5005",
            vsock::VMADDR_CID_ANY,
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

    let scheme_err = TransportEndpoint::from_str("quic://127.0.0.1:4444").unwrap_err();
    let msg = format!("{scheme_err:#}");
    assert!(
        msg.contains("unix://") && msg.contains("tcp://") && msg.contains("vsock://"),
        "Unknown scheme error should list supported schemes: {msg}"
    );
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
                cid: vsock::VMADDR_CID_ANY,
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
    // Loopback addresses are always allowed silently.
    for loopback in [
        SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 4444),
        SocketAddr::new(IpAddr::V4(Ipv4Addr::new(127, 0, 1, 1)), 4444),
        SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), 4444),
    ] {
        validate_tcp_addr_policy(&loopback, false, "bind").unwrap();
        validate_tcp_addr_policy(&loopback, false, "connect").unwrap();
        validate_tcp_addr_policy(&loopback, true, "bind").unwrap();
    }

    // Non-loopback addresses (including wildcard `0.0.0.0` / `::` and
    // IPv4-mapped IPv6) fail loudly without opt-in and succeed with opt-in.
    for non_loopback in [
        SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 4444),
        SocketAddr::new(IpAddr::V4(Ipv4Addr::new(192, 0, 2, 10)), 4444),
        SocketAddr::new(IpAddr::V4(Ipv4Addr::new(10, 20, 30, 40)), 4444),
        SocketAddr::new(IpAddr::V6(Ipv6Addr::UNSPECIFIED), 4444),
        SocketAddr::new(IpAddr::V6("2001:db8::1".parse().unwrap()), 4444),
        SocketAddr::new(IpAddr::V6("::ffff:127.0.0.1".parse().unwrap()), 4444),
    ] {
        let err = validate_tcp_addr_policy(&non_loopback, false, "bind").unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("--allow-insecure-tcp") && msg.contains("unencrypted"),
            "Policy error should be actionable: {msg}"
        );
        validate_tcp_addr_policy(&non_loopback, true, "bind").unwrap();
        validate_tcp_addr_policy(&non_loopback, true, "connect").unwrap();
    }

    // Client endpoint static validation catches port 0, wildcard vsock CID, and
    // literal non-loopback TCP without opt-in.
    assert!(
        TransportEndpoint::from_str("tcp://127.0.0.1:0")
            .unwrap()
            .validate_for_client(true)
            .is_err()
    );
    assert!(
        TransportEndpoint::from_str("tcp://192.0.2.1:4444")
            .unwrap()
            .validate_for_client(false)
            .is_err()
    );
    assert!(
        TransportEndpoint::from_str("tcp://192.0.2.1:4444")
            .unwrap()
            .validate_for_client(true)
            .is_ok()
    );
    assert!(
        TransportEndpoint::from_str("tcp://127.0.0.1:4444")
            .unwrap()
            .validate_for_client(false)
            .is_ok()
    );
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

#[test]
#[cfg_attr(miri, ignore)]
fn test_tcp_loopback_ipv4_bind_connect_tuning_and_io() {
    let bind_ep = TransportEndpoint::from_str("tcp://127.0.0.1:0").unwrap();
    let (listener, guard) = TransportListener::bind(&bind_ep, false).unwrap();
    assert!(guard.is_none());
    assert!(!listener.supports_local_fd_passing());

    let bound_ep = listener.local_endpoint().unwrap();
    match &bound_ep {
        TransportEndpoint::Tcp { host, port } => {
            assert_eq!(host, "127.0.0.1");
            assert_ne!(*port, 0);
        },
        other => panic!("Expected bound TCP endpoint, got {other:?}"),
    }

    let accept_thread = thread::spawn(move || listener.accept().unwrap());
    let mut client = TransportStream::connect(&bound_ep, false).unwrap();
    let mut server = accept_thread.join().unwrap();

    assert!(!client.supports_local_fd_passing());
    assert!(!server.supports_local_fd_passing());
    assert!(client.as_unix_mut().is_none());
    assert!(server.as_unix_mut().is_none());

    assert_tcp_tuning_applied(&client, "client");
    assert_tcp_tuning_applied(&server, "server");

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
    let (listener, guard) = match TransportListener::bind(&bind_ep, false) {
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
    let mut client = TransportStream::connect(&bound_ep, false).unwrap();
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
    let err = TransportListener::bind(&wildcard, false).unwrap_err();
    assert!(
        format!("{err:#}").contains("--allow-insecure-tcp"),
        "Expected opt-in guidance: {err:#}"
    );

    let (listener, guard) = TransportListener::bind(&wildcard, true).unwrap();
    assert!(guard.is_none());
    let bound = listener.local_endpoint().unwrap();
    assert!(matches!(bound, TransportEndpoint::Tcp { port, .. } if port != 0));
    drop(listener);

    // Non-loopback client connect fails immediately via policy before dialing.
    let remote = TransportEndpoint::from_str("tcp://192.0.2.1:4444").unwrap();
    let connect_err = TransportStream::connect(&remote, false).unwrap_err();
    assert!(
        format!("{connect_err:#}").contains("--allow-insecure-tcp"),
        "Expected policy rejection on client connect: {connect_err:#}"
    );

    // Ephemeral port 0 is rejected on client connect even when allowed.
    let zero_port = TransportEndpoint::from_str("tcp://127.0.0.1:0").unwrap();
    assert!(TransportStream::connect(&zero_port, true).is_err());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_unix_uri_bind_connect_roundtrip_and_cleanup() {
    static NEXT_ID: AtomicU64 = AtomicU64::new(0);
    let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let root = env::temp_dir().join(format!("wprs-transport-unix-{}-{seq}", process::id()));
    let sock_path = root.join("nested").join("wprs.sock");
    let endpoint = TransportEndpoint::from_str(&format!("unix://{}", sock_path.display())).unwrap();

    let (listener, guard) = TransportListener::bind(&endpoint, false).unwrap();
    assert!(guard.is_some());
    assert!(listener.supports_local_fd_passing());
    assert_eq!(
        listener.local_endpoint().unwrap(),
        TransportEndpoint::Unix(sock_path.clone())
    );

    let accept_thread = thread::spawn(move || listener.accept().unwrap());
    let mut client = TransportStream::connect(&endpoint, false).unwrap();
    let mut server = accept_thread.join().unwrap();

    assert!(client.supports_local_fd_passing());
    assert!(server.supports_local_fd_passing());
    assert!(client.as_unix_mut().is_some());
    assert!(server.as_unix_mut().is_some());

    client.write_all(b"unix-ok").unwrap();
    client.flush().unwrap();
    let mut buf = [0u8; 7];
    server.read_exact(&mut buf).unwrap();
    assert_eq!(&buf, b"unix-ok");

    drop(client);
    drop(server);
    drop(guard);
    assert!(!sock_path.exists());
    let _ = fs::remove_dir_all(&root);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_vsock_client_validation_and_kernel_bind_probe() {
    let any_ep = TransportEndpoint::from_str("vsock://any:5000").unwrap();
    assert!(TransportStream::connect(&any_ep, false).is_err());

    let zero_port_ep = TransportEndpoint::from_str("vsock://host:0").unwrap();
    assert!(TransportStream::connect(&zero_port_ep, false).is_err());

    // Probe real `AF_VSOCK` listener bind; skip cleanly only when the host
    // kernel lacks vsock support (`EAFNOSUPPORT` / `EPROTONOSUPPORT` / `ENODEV`).
    let bind_ep = TransportEndpoint::Vsock {
        cid: vsock::VMADDR_CID_ANY,
        port: u32::MAX, // VMADDR_PORT_ANY
    };
    match TransportListener::bind(&bind_ep, false) {
        Ok((listener, guard)) => {
            assert!(guard.is_none());
            assert!(!listener.supports_local_fd_passing());
            let bound = listener.local_endpoint().unwrap();
            assert!(matches!(bound, TransportEndpoint::Vsock { .. }));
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
