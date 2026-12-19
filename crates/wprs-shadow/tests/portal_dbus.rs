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

//! Mocked `dbus-daemon` integration tests for `wprs_shadow::portal`.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::collections::VecDeque;
use std::env;
use std::fs;
use std::io::BufRead;
use std::io::BufReader;
use std::os::fd::OwnedFd;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::process::Child;
use std::process::Command;
use std::process::Stdio;
use std::sync::Arc;
use std::sync::Mutex;
use std::time::Duration;

use wprs_shadow::args::CursorMode;
use wprs_shadow::portal::PORTAL_DEST;
use wprs_shadow::portal::PORTAL_PATH;
use wprs_shadow::portal::PortalConfig;
use wprs_shadow::portal::PortalError;
use wprs_shadow::portal::REQUEST_IFACE;
use wprs_shadow::portal::open_portal_session;
use wprs_shadow::portal::request_object_path;
use wprs_shadow::token::TokenStore;
use zbus::Connection;
use zbus::ObjectServer;
use zbus::OwnedFd as ZbusOwnedFd;
use zbus::OwnedObjectPath;
use zbus::OwnedVariant;
use zbus::Variant;
use zbus::connection::Builder as ConnectionBuilder;
use zbus::fdo;
use zbus::interface;
use zbus::message::Header;

struct DbusDaemon {
    child: Child,
    address: String,
}

impl DbusDaemon {
    fn spawn() -> Self {
        let mut child = Command::new("dbus-daemon")
            .args(["--session", "--nopidfile", "--nofork", "--print-address=1"])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("dbus-daemon must be installed and runnable");

        let stdout = child.stdout.take().expect("piped stdout");
        let mut reader = BufReader::new(stdout);
        let mut address = String::new();
        reader
            .read_line(&mut address)
            .expect("read dbus-daemon address");
        let address = address.trim().to_string();
        assert!(!address.is_empty(), "dbus-daemon returned empty address");
        Self { child, address }
    }
}

impl Drop for DbusDaemon {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let mut rand = [0u8; 8];
        getrandom::fill(&mut rand).expect("getrandom");
        let id = u64::from_ne_bytes(rand);
        let path = env::temp_dir().join(format!("wprs-shadow-{prefix}-{id}"));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[derive(Clone, Debug)]
struct PlannedStart {
    response_code: u32,
    streams: Vec<(u32, String, u64)>,
    returned_token: Option<String>,
}

#[derive(Default)]
struct MockPortalState {
    next_session_id: u32,
    planned_starts: VecDeque<PlannedStart>,
    select_devices_calls: Vec<HashMap<String, OwnedVariant>>,
    select_sources_calls: Vec<HashMap<String, OwnedVariant>>,
    clipboard_calls: usize,
    closed_sessions: Vec<String>,
}

fn str_opt(opts: &HashMap<String, OwnedVariant>, key: &str) -> Option<String> {
    opts.get(key).and_then(|v| String::try_from(v.clone()).ok())
}

fn u32_opt(opts: &HashMap<String, OwnedVariant>, key: &str) -> Option<u32> {
    opts.get(key).and_then(|v| u32::try_from(v).ok())
}

fn make_request_path(header: &Header<'_>, opts: &HashMap<String, OwnedVariant>) -> OwnedObjectPath {
    let sender = header.sender().expect("D-Bus message has sender").as_str();
    let token = str_opt(opts, "handle_token").expect("handle_token present");
    let path_str = request_object_path(sender, &token).expect("valid request path");
    OwnedObjectPath::try_from(path_str).expect("valid OwnedObjectPath")
}

async fn emit_response(
    conn: &Connection,
    header: &Header<'_>,
    req_path: &OwnedObjectPath,
    code: u32,
    results: HashMap<String, OwnedVariant>,
) {
    let sender = header
        .sender()
        .expect("D-Bus message has sender")
        .to_string();
    conn.emit_signal(
        Some(sender),
        req_path.as_str(),
        REQUEST_IFACE,
        "Response",
        &(code, results),
    )
    .await
    .expect("emit Response signal");
}

struct MockSession {
    path: String,
    state: Arc<Mutex<MockPortalState>>,
}

#[interface(name = "org.freedesktop.portal.Session")]
impl MockSession {
    fn close(&self) -> fdo::Result<()> {
        self.state
            .lock()
            .expect("lock")
            .closed_sessions
            .push(self.path.clone());
        Ok(())
    }
}

async fn create_session_impl(
    state: &Arc<Mutex<MockPortalState>>,
    conn: &Connection,
    object_server: &ObjectServer,
    header: &Header<'_>,
    opts: HashMap<String, OwnedVariant>,
) -> fdo::Result<OwnedObjectPath> {
    let req_path = make_request_path(header, &opts);
    let session_path = {
        let mut st = state.lock().expect("lock");
        st.next_session_id += 1;
        format!(
            "/org/freedesktop/portal/desktop/session/mock_{}",
            st.next_session_id
        )
    };
    object_server
        .at(
            session_path.as_str(),
            MockSession {
                path: session_path.clone(),
                state: Arc::clone(state),
            },
        )
        .await
        .expect("register mock session");

    let mut results = HashMap::new();
    results.insert(
        "session_handle".to_string(),
        OwnedVariant::try_from(Variant::from(session_path)).expect("variant"),
    );
    emit_response(conn, header, &req_path, 0, results).await;
    Ok(req_path)
}

async fn start_impl(
    state: &Arc<Mutex<MockPortalState>>,
    conn: &Connection,
    header: &Header<'_>,
    opts: HashMap<String, OwnedVariant>,
) -> fdo::Result<OwnedObjectPath> {
    let req_path = make_request_path(header, &opts);
    let planned = state
        .lock()
        .expect("lock")
        .planned_starts
        .pop_front()
        .expect("planned Start() response available");

    let mut results = HashMap::new();
    if planned.response_code == 0 {
        let streams: Vec<(u32, HashMap<String, OwnedVariant>)> = planned
            .streams
            .into_iter()
            .map(|(node_id, id, serial)| {
                let mut props = HashMap::new();
                props.insert(
                    "id".to_string(),
                    OwnedVariant::try_from(Variant::from(id)).expect("variant"),
                );
                props.insert(
                    "mapping_id".to_string(),
                    OwnedVariant::try_from(Variant::from(format!("map-{node_id}")))
                        .expect("variant"),
                );
                props.insert(
                    "object.serial".to_string(),
                    OwnedVariant::try_from(Variant::from(serial)).expect("variant"),
                );
                props.insert(
                    "size".to_string(),
                    OwnedVariant::try_from(Variant::from((1920i32, 1080i32))).expect("variant"),
                );
                (node_id, props)
            })
            .collect();
        results.insert(
            "streams".to_string(),
            OwnedVariant::try_from(Variant::from(streams)).expect("variant"),
        );
        if let Some(tok) = planned.returned_token {
            results.insert(
                "restore_token".to_string(),
                OwnedVariant::try_from(Variant::from(tok)).expect("variant"),
            );
        }
    }
    emit_response(conn, header, &req_path, planned.response_code, results).await;
    Ok(req_path)
}

struct MockRemoteDesktop {
    state: Arc<Mutex<MockPortalState>>,
}

#[interface(name = "org.freedesktop.portal.RemoteDesktop")]
impl MockRemoteDesktop {
    async fn create_session(
        &self,
        #[zbus(connection)] conn: &Connection,
        #[zbus(object_server)] object_server: &ObjectServer,
        #[zbus(header)] header: Header<'_>,
        options: HashMap<String, OwnedVariant>,
    ) -> fdo::Result<OwnedObjectPath> {
        create_session_impl(&self.state, conn, object_server, &header, options).await
    }

    async fn select_devices(
        &self,
        #[zbus(connection)] conn: &Connection,
        #[zbus(header)] header: Header<'_>,
        session_handle: OwnedObjectPath,
        options: HashMap<String, OwnedVariant>,
    ) -> fdo::Result<OwnedObjectPath> {
        let _ = session_handle;
        let req_path = make_request_path(&header, &options);
        self.state
            .lock()
            .expect("lock")
            .select_devices_calls
            .push(options);
        emit_response(conn, &header, &req_path, 0, HashMap::new()).await;
        Ok(req_path)
    }

    async fn start(
        &self,
        #[zbus(connection)] conn: &Connection,
        #[zbus(header)] header: Header<'_>,
        session_handle: OwnedObjectPath,
        parent_window: String,
        options: HashMap<String, OwnedVariant>,
    ) -> fdo::Result<OwnedObjectPath> {
        let _ = (session_handle, parent_window);
        start_impl(&self.state, conn, &header, options).await
    }

    #[zbus(name = "ConnectToEIS")]
    fn connect_to_eis(
        &self,
        session_handle: OwnedObjectPath,
        options: HashMap<String, OwnedVariant>,
    ) -> fdo::Result<ZbusOwnedFd> {
        let _ = (session_handle, options);
        let (a, _b) = UnixStream::pair().expect("socket pair for EIS fd");
        Ok(ZbusOwnedFd::from(OwnedFd::from(a)))
    }
}

struct MockScreenCast {
    state: Arc<Mutex<MockPortalState>>,
}

#[interface(name = "org.freedesktop.portal.ScreenCast")]
impl MockScreenCast {
    async fn create_session(
        &self,
        #[zbus(connection)] conn: &Connection,
        #[zbus(object_server)] object_server: &ObjectServer,
        #[zbus(header)] header: Header<'_>,
        options: HashMap<String, OwnedVariant>,
    ) -> fdo::Result<OwnedObjectPath> {
        create_session_impl(&self.state, conn, object_server, &header, options).await
    }

    async fn select_sources(
        &self,
        #[zbus(connection)] conn: &Connection,
        #[zbus(header)] header: Header<'_>,
        session_handle: OwnedObjectPath,
        options: HashMap<String, OwnedVariant>,
    ) -> fdo::Result<OwnedObjectPath> {
        let _ = session_handle;
        let req_path = make_request_path(&header, &options);
        self.state
            .lock()
            .expect("lock")
            .select_sources_calls
            .push(options);
        emit_response(conn, &header, &req_path, 0, HashMap::new()).await;
        Ok(req_path)
    }

    async fn start(
        &self,
        #[zbus(connection)] conn: &Connection,
        #[zbus(header)] header: Header<'_>,
        session_handle: OwnedObjectPath,
        parent_window: String,
        options: HashMap<String, OwnedVariant>,
    ) -> fdo::Result<OwnedObjectPath> {
        let _ = (session_handle, parent_window);
        start_impl(&self.state, conn, &header, options).await
    }

    fn open_pipe_wire_remote(
        &self,
        session_handle: OwnedObjectPath,
        options: HashMap<String, OwnedVariant>,
    ) -> fdo::Result<ZbusOwnedFd> {
        let _ = (session_handle, options);
        let (a, _b) = UnixStream::pair().expect("socket pair for PipeWire fd");
        Ok(ZbusOwnedFd::from(OwnedFd::from(a)))
    }
}

struct MockClipboard {
    state: Arc<Mutex<MockPortalState>>,
}

#[interface(name = "org.freedesktop.portal.Clipboard")]
impl MockClipboard {
    fn request_clipboard(
        &self,
        session_handle: OwnedObjectPath,
        options: HashMap<String, OwnedVariant>,
    ) -> fdo::Result<()> {
        let _ = (session_handle, options);
        self.state.lock().expect("lock").clipboard_calls += 1;
        Ok(())
    }
}

fn start_mock_portal(bus_address: &str, state: Arc<Mutex<MockPortalState>>) -> Connection {
    zbus::block_on(async move {
        ConnectionBuilder::address(bus_address)
            .name(PORTAL_DEST)
            .serve_at(
                PORTAL_PATH,
                MockRemoteDesktop {
                    state: Arc::clone(&state),
                },
            )
            .serve_at(
                PORTAL_PATH,
                MockScreenCast {
                    state: Arc::clone(&state),
                },
            )
            .serve_at(PORTAL_PATH, MockClipboard { state })
            .build()
            .await
            .expect("start mock portal service on private dbus-daemon")
    })
}

fn test_config(bus_address: &str) -> PortalConfig {
    PortalConfig {
        bus_address: Some(bus_address.to_string()),
        interactive: true,
        enable_input: true,
        enable_clipboard: true,
        cursor_mode: CursorMode::Metadata,
        method_timeout: Duration::from_secs(5),
        start_timeout: Duration::from_secs(5),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portal_remote_desktop_bootstrap_rotation_and_session_close() {
        let daemon = DbusDaemon::spawn();
        let tmp = TempDir::new("portal-happy");
        let token_path = tmp.path.join("tokens").join("kde.token");
        let store = TokenStore::new(token_path.clone());

        let state = Arc::new(Mutex::new(MockPortalState::default()));
        {
            let mut st = state.lock().expect("lock");
            st.planned_starts.push_back(PlannedStart {
                response_code: 0,
                streams: vec![(41, "DP-1".to_string(), 9001)],
                returned_token: Some("tok-initial".to_string()),
            });
            st.planned_starts.push_back(PlannedStart {
                response_code: 0,
                streams: vec![(42, "DP-2".to_string(), 9002)],
                returned_token: Some("tok-rotated".to_string()),
            });
        }
        let _service_conn = start_mock_portal(&daemon.address, Arc::clone(&state));

        // Run 1: initial interactive bootstrap persists token with 0600 mode.
        let cfg = test_config(&daemon.address);
        let session1 = open_portal_session(&cfg, Some(&store)).expect("session 1 opens");
        assert!(session1.pipewire_fd.is_some());
        assert!(session1.eis_fd.is_some());
        assert!(session1.clipboard_enabled);
        assert_eq!(session1.streams.len(), 1);
        assert_eq!(session1.streams[0].node_id, 41);
        assert_eq!(session1.streams[0].object_serial, Some(9001));
        let session1_path = session1
            .session_path()
            .expect("session path present")
            .to_string();
        drop(session1);

        let mode = fs::metadata(&token_path)
            .expect("token meta")
            .permissions()
            .mode()
            & 0o7777;
        assert_eq!(mode, 0o600);
        assert_eq!(store.load().expect("load"), Some("tok-initial".to_string()));

        // Verify SelectDevices got persist_mode=2 (no restore_token yet), and
        // SelectSources did NOT receive persist_mode or restore_token in combined mode.
        {
            let st = state.lock().expect("lock");
            assert_eq!(st.clipboard_calls, 1);
            assert_eq!(
                u32_opt(&st.select_devices_calls[0], "persist_mode"),
                Some(2)
            );
            assert_eq!(str_opt(&st.select_devices_calls[0], "restore_token"), None);
            assert_eq!(u32_opt(&st.select_sources_calls[0], "cursor_mode"), Some(4));
            assert_eq!(u32_opt(&st.select_sources_calls[0], "persist_mode"), None);
            assert_eq!(str_opt(&st.select_sources_calls[0], "restore_token"), None);
            assert!(
                st.closed_sessions.contains(&session1_path),
                "dropping PortalSession must call Session.Close()"
            );
        }

        // Run 2: unattended reconnect uses saved token and persists rotated token.
        let mut unattended = test_config(&daemon.address);
        unattended.interactive = false;
        let mut session2 = open_portal_session(&unattended, Some(&store)).expect("session 2 opens");
        assert_eq!(session2.streams[0].node_id, 42);
        assert_eq!(
            store.load().expect("load rotated"),
            Some("tok-rotated".to_string())
        );
        let session2_path = session2.session_path().expect("path").to_string();
        session2.close();

        let st = state.lock().expect("lock");
        assert_eq!(
            str_opt(&st.select_devices_calls[1], "restore_token").as_deref(),
            Some("tok-initial")
        );
        assert!(st.closed_sessions.contains(&session2_path));
    }

    #[test]
    fn portal_stale_token_no_streams_retries_interactively_and_fails_in_no_interactive() {
        let daemon = DbusDaemon::spawn();
        let tmp = TempDir::new("portal-stale");
        let store = TokenStore::new(tmp.path.join("gnome.token"));
        store.save("tok-stale").expect("seed stale token");

        let state = Arc::new(Mutex::new(MockPortalState::default()));
        {
            let mut st = state.lock().expect("lock");
            // Attempt 1 (stale token) -> empty streams.
            st.planned_starts.push_back(PlannedStart {
                response_code: 0,
                streams: Vec::new(),
                returned_token: None,
            });
            // Retry 2 (interactive without token) -> succeeds with new token.
            st.planned_starts.push_back(PlannedStart {
                response_code: 0,
                streams: vec![(50, "HDMI-A-1".to_string(), 5050)],
                returned_token: Some("tok-fresh".to_string()),
            });
            // Attempt 3 (--no-interactive with fresh token) -> empty streams again.
            st.planned_starts.push_back(PlannedStart {
                response_code: 0,
                streams: Vec::new(),
                returned_token: None,
            });
        }
        let _service_conn = start_mock_portal(&daemon.address, Arc::clone(&state));

        let cfg = test_config(&daemon.address);
        let session = open_portal_session(&cfg, Some(&store)).expect("interactive retry succeeds");
        assert_eq!(session.streams[0].node_id, 50);
        assert_eq!(
            store.load().expect("fresh token saved"),
            Some("tok-fresh".to_string())
        );
        drop(session);

        {
            let st = state.lock().expect("lock");
            assert_eq!(st.select_devices_calls.len(), 2);
            assert_eq!(
                str_opt(&st.select_devices_calls[0], "restore_token").as_deref(),
                Some("tok-stale")
            );
            assert_eq!(str_opt(&st.select_devices_calls[1], "restore_token"), None);
            // Both the failed first session and the succeeded second session were closed.
            assert_eq!(st.closed_sessions.len(), 2);
        }

        // Now test --no-interactive returning no streams: deletes stale token and returns NoStreamsNonInteractive.
        let mut non_interactive = test_config(&daemon.address);
        non_interactive.interactive = false;
        let err = open_portal_session(&non_interactive, Some(&store))
            .expect_err("no streams in non-interactive must fail");
        assert!(matches!(err, PortalError::NoStreamsNonInteractive));
        assert_eq!(store.load().expect("token deleted"), None);

        // Calling --no-interactive again with no token fails immediately without touching D-Bus.
        let err2 = open_portal_session(&non_interactive, Some(&store))
            .expect_err("missing token in non-interactive must fail");
        assert!(matches!(err2, PortalError::NoTokenNonInteractive));
    }

    #[test]
    fn portal_screencast_only_mode_and_cancel_close_session() {
        let daemon = DbusDaemon::spawn();
        let tmp = TempDir::new("portal-ro");
        let store = TokenStore::new(tmp.path.join("ro.token"));

        let state = Arc::new(Mutex::new(MockPortalState::default()));
        {
            let mut st = state.lock().expect("lock");
            // First call: read-only ScreenCast succeeds.
            st.planned_starts.push_back(PlannedStart {
                response_code: 0,
                streams: vec![(60, "eDP-1".to_string(), 6060)],
                returned_token: Some("tok-ro".to_string()),
            });
            // Second call: user cancels (code = 1).
            st.planned_starts.push_back(PlannedStart {
                response_code: 1,
                streams: Vec::new(),
                returned_token: None,
            });
        }
        let _service_conn = start_mock_portal(&daemon.address, Arc::clone(&state));

        let mut cfg = test_config(&daemon.address);
        cfg.enable_input = false;
        let session = open_portal_session(&cfg, Some(&store)).expect("ScreenCast-only opens");
        assert!(session.pipewire_fd.is_some());
        assert!(session.eis_fd.is_none());
        assert!(!session.clipboard_enabled);
        drop(session);

        {
            let st = state.lock().expect("lock");
            assert!(st.select_devices_calls.is_empty());
            assert_eq!(
                u32_opt(&st.select_sources_calls[0], "persist_mode"),
                Some(2)
            );
            assert_eq!(st.closed_sessions.len(), 1);
        }

        let err =
            open_portal_session(&cfg, Some(&store)).expect_err("cancel must return Cancelled");
        assert!(matches!(err, PortalError::Cancelled));
        assert_eq!(state.lock().expect("lock").closed_sessions.len(), 2);
    }
}
