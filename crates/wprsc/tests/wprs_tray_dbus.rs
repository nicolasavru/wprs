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

//! End-to-end D-Bus integration tests for `wprs-tray` against a private
//! ephemeral `dbus-daemon --session` instance.

#![cfg(all(feature = "dbus", target_os = "linux"))]

use std::collections::HashMap;
use std::fs;
use std::future::poll_fn;
use std::io;
use std::io::BufRead;
use std::io::BufReader;
use std::num::NonZeroUsize;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::path::PathBuf;
use std::pin::Pin;
use std::process;
use std::process::Child;
use std::process::Command;
use std::process::Stdio;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;
use std::time::Instant;

use crossbeam_channel::Receiver;
use crossbeam_channel::Sender;
use futures_core::Stream;
use nix::sys::signal;
use nix::sys::signal::Signal;
use nix::unistd::Pid;
use wprs_protocol::control_server;
use wprs_protocol::control_server::BuildInfo;
use wprs_protocol::control_server::ClientTileCacheSummary;
use wprs_protocol::control_server::DebugOverlayAction;
use wprs_protocol::control_server::FrameCountersSummary;
use wprs_protocol::control_server::LinkEstimatorSummary;
use wprs_protocol::control_server::LocalDmabufServerStats;
use wprs_protocol::control_server::LocalShmServerStats;
use wprs_protocol::control_server::LogLevels;
use wprs_protocol::control_server::LogScope;
use wprs_protocol::control_server::ServerTileCacheSummary;
use wprs_protocol::control_server::SetDebugOverlayResponse;
use wprs_protocol::control_server::SetLogLevelResponse;
use wprs_protocol::control_server::ShadowBufferSummary;
use wprs_protocol::control_server::SurfaceIdMapping;
use wprs_protocol::control_server::WprscControlRequest;
use wprs_protocol::control_server::WprscInfo;
use wprs_protocol::control_server::WprsdInfo;
use wprs_protocol::serialization::CompressionMode;
use wprs_protocol::serialization::LogTarget;
use wprsc::tray::TrayStatus;
use wprsc::tray::dbus::DbusIconPixmap;
use wprsc::tray::dbus::DbusMenuLayoutNode;
use wprsc::tray::dbus::DbusToolTip;
use wprsc::tray::dbus::MENU_INTERFACE;
use wprsc::tray::dbus::MENU_OBJECT_PATH;
use wprsc::tray::dbus::SNI_INTERFACE;
use wprsc::tray::dbus::SNI_OBJECT_PATH;
use wprsc::tray::dbus::TrayExitReason;
use wprsc::tray::dbus::TrayService;
use wprsc::tray::dbus::TrayServiceConfig;
use wprsc::tray::dbus::WATCHER_BUS_NAME;
use wprsc::tray::dbus::WATCHER_OBJECT_PATH;
use wprsc::tray::icons::ICON_SIZE_LARGE;
use wprsc::tray::icons::ICON_SIZE_SMALL;
use wprsc::tray::icons::status_badge_rgb;
use wprsc::tray::menu::QUIT_TRAY_ID;
use wprsc::tray::sessions::SESSION_RECORD_VERSION;
use wprsc::tray::sessions::SessionRecord;
use zbus::Connection;
use zbus::MatchRule;
use zbus::MessageStream;
use zbus::ObjectPath;
use zbus::OwnedObjectPath;
use zbus::OwnedVariant;
use zbus::Structure;
use zbus::Variant;
use zbus::connection::Builder;
use zbus::interface;
use zbus::message::Type as MessageType;

const TEST_TIMEOUT: Duration = Duration::from_secs(10);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("{prefix}_{}_{id}", process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

struct PrivateDbusDaemon {
    child: Child,
    address: String,
}

impl PrivateDbusDaemon {
    fn start(temp_dir: &Path) -> Option<Self> {
        let bus_sock = temp_dir.join("session-bus.sock");
        let addr_arg = format!("unix:path={}", bus_sock.display());
        let mut child = match Command::new("dbus-daemon")
            .args([
                "--session",
                "--nofork",
                "--nopidfile",
                "--address",
                &addr_arg,
                "--print-address=1",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
        {
            Ok(child) => child,
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                eprintln!("Skipping wprs_tray_dbus test: dbus-daemon not found in PATH.");
                return None;
            },
            Err(err) => panic!("Failed to spawn dbus-daemon: {err}"),
        };
        let stdout = child.stdout.take().expect("dbus-daemon stdout piped");
        let mut reader = BufReader::new(stdout);
        let mut address = String::new();
        reader
            .read_line(&mut address)
            .expect("read dbus-daemon address");
        let address = address.trim().to_string();
        assert!(
            !address.is_empty(),
            "dbus-daemon exited without printing a bus address"
        );
        Some(Self { child, address })
    }
}

impl Drop for PrivateDbusDaemon {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

struct MockWatcher {
    registrations_tx: Sender<String>,
}

#[interface(name = "org.kde.StatusNotifierWatcher")]
impl MockWatcher {
    fn register_status_notifier_item(&self, service: &str) {
        let _ = self.registrations_tx.send(service.to_string());
    }
}

fn start_mock_watcher(bus_addr: &str) -> (Connection, Receiver<String>) {
    let (tx, rx) = crossbeam_channel::unbounded();
    let conn = zbus::block_on(
        Builder::address(bus_addr)
            .method_timeout(Duration::from_secs(5))
            .serve_at(
                WATCHER_OBJECT_PATH,
                MockWatcher {
                    registrations_tx: tx,
                },
            )
            .name(WATCHER_BUS_NAME)
            .build(),
    )
    .expect("connect mock watcher");
    (conn, rx)
}

#[derive(Debug)]
struct MockControlState {
    info: WprscInfo,
    requests: Vec<WprscControlRequest>,
}

impl MockControlState {
    fn new() -> Self {
        let hybrid = CompressionMode::hybrid_default();
        let server_info = WprsdInfo {
            build: BuildInfo::current(),
            pid: 2002,
            wayland_display: Some("wprs-0".to_string()),
            xwayland_backend: "xwayland-xdg-shell".to_string(),
            xwayland_display: Some(100),
            xwayland_xauthority: None,
            dmabuf_mode: "auto".to_string(),
            dmabuf_backend: "inactive".to_string(),
            dmabuf_explicit_sync: false,
            hw_video_encode_codecs: Vec::new(),
            connected: true,
            compression_mode: hybrid,
            effective_compression_mode: hybrid,
            adaptive_hybrid_enabled: true,
            adaptive_tier: Some(0),
            video_mode_enabled: false,
            peer_supports_av1: false,
            av1_encoders_active: 0,
            av1_encoders_max: 0,
            client_video_only: false,
            session_locked: false,
            file_dnd_enabled: false,
            in_flight_frames: 0,
            max_in_flight_frames: 3,
            deferred_surfaces: 0,
            deferred_surface_ids: Vec::new(),
            surface_count: 2,
            shadow_buffers: ShadowBufferSummary::default(),
            tile_cache: ServerTileCacheSummary {
                enabled: true,
                entries: 50,
                max_entries: 512,
                l2_bytes: 256 * 1024,
                l2_budget_bytes: 64 * 1024 * 1024,
                small_entries: 10,
                main_entries: 40,
                ghost_entries: 0,
                hits: 90,
                misses: 10,
                puts: 10,
                evictions: 0,
                resumed: false,
                committed_seq: 7,
            },
            link_estimator: LinkEstimatorSummary {
                samples: 12,
                min_rtt_ms: Some(9.5),
                ewma_rtt_ms: Some(11.3),
                queue_delay_ms: 1.8,
                ewma_bps: Some(5_400_000),
                target_framerate_hz: 60,
                video_active_surfaces: 0,
            },
            frame_counters: FrameCountersSummary::default(),
            local_shm: LocalShmServerStats::default(),
            local_dmabuf: LocalDmabufServerStats::default(),
            log_levels: Some(LogLevels {
                stderr: "warn".to_string(),
                file: None,
            }),
            quic_endpoint_id: None,
            quic_listen_addrs: Vec::new(),
        };
        let info = WprscInfo {
            build: BuildInfo::current(),
            pid: 1002,
            connected: true,
            transport_closed: false,
            local_fd_channel_active: false,
            session_locked: false,
            compression_mode: hybrid,
            capabilities: None,
            tile_cache: ClientTileCacheSummary::default(),
            local_shm_pools: 0,
            local_dmabuf_buffers: 0,
            local_dmabuf_timelines: 0,
            surfaces: vec![SurfaceIdMapping {
                client_id: 1,
                remote_surface_id: 1,
                host_object_id: 42,
                role: "toplevel".to_string(),
                size: Some([1280, 720]),
                buffer_kind: "compressed".to_string(),
            }],
            server_info: Some(server_info),
            server_info_error: None,
            log_levels: Some(LogLevels {
                stderr: "warn".to_string(),
                file: None,
            }),
            debug_overlay: false,
            adaptive_hybrid_override: None,
            wire_record: None,
            transport_kind: Some("unix".to_string()),
            quic_used_0rtt: None,
            fullscreen: false,
            ungrab_chord: "Ctrl+Alt+Shift+G".to_string(),
            shortcuts_inhibited_toplevels: 0,
            escaped_toplevels: 0,
            hw_video_decode_codecs: Vec::new(),
            standby: false,
            output_count: 1,
        };
        Self {
            info,
            requests: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
struct DecodedMenuItem {
    id: i32,
    props: HashMap<String, OwnedVariant>,
    children: Vec<Self>,
}

impl DecodedMenuItem {
    fn from_tuple(tuple: DbusMenuLayoutNode) -> Self {
        let (id, props, raw_children) = tuple;
        let children = raw_children
            .into_iter()
            .map(|val| {
                let s = Structure::try_from(val).expect("menu child must be a D-Bus Structure");
                let child_tuple = DbusMenuLayoutNode::try_from(s)
                    .expect("menu child Structure must decode to (i, a{sv}, av)");
                Self::from_tuple(child_tuple)
            })
            .collect();
        Self {
            id,
            props,
            children,
        }
    }

    fn label(&self) -> Option<&str> {
        self.props
            .get("label")
            .and_then(|v| <&str>::try_from(v).ok())
    }

    fn item_type(&self) -> Option<&str> {
        self.props
            .get("type")
            .and_then(|v| <&str>::try_from(v).ok())
    }

    fn enabled(&self) -> Option<bool> {
        self.props
            .get("enabled")
            .and_then(|v| bool::try_from(v).ok())
    }

    fn toggle_type(&self) -> Option<&str> {
        self.props
            .get("toggle-type")
            .and_then(|v| <&str>::try_from(v).ok())
    }

    fn toggle_state(&self) -> Option<i32> {
        self.props
            .get("toggle-state")
            .and_then(|v| i32::try_from(v).ok())
    }

    fn children_display(&self) -> Option<&str> {
        self.props
            .get("children-display")
            .and_then(|v| <&str>::try_from(v).ok())
    }

    fn find_by_label<'a>(&'a self, needle: &str) -> Option<&'a Self> {
        if self.label() == Some(needle) {
            return Some(self);
        }
        for child in &self.children {
            if let Some(found) = child.find_by_label(needle) {
                return Some(found);
            }
        }
        None
    }
}

fn read_sni_property<T>(conn: &Connection, bus_name: &str, prop: &str) -> T
where
    T: TryFrom<OwnedVariant>,
    T::Error: std::fmt::Debug,
{
    let reply = zbus::block_on(conn.call_method(
        Some(bus_name),
        SNI_OBJECT_PATH,
        Some("org.freedesktop.DBus.Properties"),
        "Get",
        &(SNI_INTERFACE, prop),
    ))
    .unwrap_or_else(|err| panic!("failed to get SNI property {prop}: {err}"));
    let val: OwnedVariant = reply
        .body()
        .deserialize()
        .expect("deserialize OwnedVariant");
    T::try_from(val).unwrap_or_else(|err| panic!("convert SNI property {prop}: {err:?}"))
}

fn fetch_menu_layout(conn: &Connection, bus_name: &str) -> (u32, DecodedMenuItem) {
    let reply = zbus::block_on(conn.call_method(
        Some(bus_name),
        MENU_OBJECT_PATH,
        Some(MENU_INTERFACE),
        "GetLayout",
        &(0i32, -1i32, Vec::<String>::new()),
    ))
    .expect("DBusMenu GetLayout must succeed");
    let (rev, root_tuple): (u32, DbusMenuLayoutNode) = reply
        .body()
        .deserialize()
        .expect("deserialize GetLayout response");
    (rev, DecodedMenuItem::from_tuple(root_tuple))
}

fn click_menu_item(conn: &Connection, bus_name: &str, id: i32) {
    zbus::block_on(conn.call_method(
        Some(bus_name),
        MENU_OBJECT_PATH,
        Some(MENU_INTERFACE),
        "Event",
        &(id, "clicked", Variant::from(""), 0u32),
    ))
    .unwrap_or_else(|err| panic!("DBusMenu Event(clicked, {id}) failed: {err}"));
}

fn wait_until(timeout: Duration, desc: &str, mut pred: impl FnMut() -> bool) {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if pred() {
            return;
        }
        thread::sleep(Duration::from_millis(20));
    }
    panic!("Timed out waiting for: {desc}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wprs_tray_sni_dbusmenu_actions_signals_and_watcher_reregistration() {
        let temp = TempDir::new("wprs_tray_dbus");
        let Some(daemon) = PrivateDbusDaemon::start(temp.path()) else {
            return;
        };

        // 1. Start mock StatusNotifierWatcher #1.
        let (watcher1_conn, watcher1_rx) = start_mock_watcher(&daemon.address);

        // 2. Start mock `wprsc-ctrl.sock` control server.
        let ctrl_sock = temp.path().join("wprsc-ctrl_devbox.sock");
        let mock_state = Arc::new(Mutex::new(MockControlState::new()));
        let _ctrl_guard = {
            let mock_state = Arc::clone(&mock_state);
            control_server::start(&ctrl_sock, move |line| {
                let req: WprscControlRequest = serde_json::from_str(line)?;
                let mut guard = mock_state.lock().unwrap();
                match &req {
                    WprscControlRequest::Info { .. } => Ok(serde_json::to_string(&guard.info)?),
                    WprscControlRequest::SetCompressionMode {
                        mode,
                        adaptive_hybrid,
                    } => {
                        guard.requests.push(req.clone());
                        guard.info.compression_mode = *mode;
                        if let Some(enabled) = adaptive_hybrid {
                            guard.info.adaptive_hybrid_override = Some(*enabled);
                            if let Some(server) = guard.info.server_info.as_mut() {
                                server.adaptive_hybrid_enabled = *enabled;
                                server.adaptive_tier = enabled.then_some(0);
                            }
                        }
                        if let Some(server) = guard.info.server_info.as_mut() {
                            server.compression_mode = *mode;
                            server.effective_compression_mode = *mode;
                            if matches!(mode, CompressionMode::Lossless) {
                                server.adaptive_tier = None;
                            }
                        }
                        #[derive(serde::Serialize)]
                        struct ModeSer(
                            #[serde(
                                with = "wprs_protocol::serialization::framing::serde_compression_mode"
                            )]
                            CompressionMode,
                        );
                        Ok(serde_json::to_string(&ModeSer(*mode))?)
                    },
                    WprscControlRequest::SetDebugOverlay { action } => {
                        guard.requests.push(req.clone());
                        let next = match action {
                            DebugOverlayAction::On => true,
                            DebugOverlayAction::Off => false,
                            DebugOverlayAction::Toggle => !guard.info.debug_overlay,
                        };
                        guard.info.debug_overlay = next;
                        Ok(serde_json::to_string(&SetDebugOverlayResponse {
                            enabled: next,
                        })?)
                    },
                    WprscControlRequest::SetLogLevel { filter, .. } => {
                        guard.requests.push(req.clone());
                        let next_levels = LogLevels {
                            stderr: filter.clone(),
                            file: None,
                        };
                        guard.info.log_levels = Some(next_levels.clone());
                        if let Some(server) = guard.info.server_info.as_mut() {
                            server.log_levels = Some(next_levels.clone());
                        }
                        Ok(serde_json::to_string(&SetLogLevelResponse {
                            client: Some(next_levels.clone()),
                            server: Some(next_levels),
                        })?)
                    },
                    WprscControlRequest::Caps
                    | WprscControlRequest::SetFullscreen { .. }
                    | WprscControlRequest::Reattach { .. }
                    | WprscControlRequest::StartWireRecord { .. }
                    | WprscControlRequest::StopWireRecord => Ok("null".to_string()),
                }
            })
            .expect("start mock wprsc control server")
        };

        // 3. Create fake `wprs` executable that logs invoked argv lines.
        let wprs_invocations = temp.path().join("wprs_invocations.log");
        let fake_wprs = temp.path().join("fake-wprs");
        fs::write(
            &fake_wprs,
            format!(
                "#!/bin/sh\nprintf '%s\\n' \"$*\" >> {}\n",
                wprs_invocations.display()
            ),
        )
        .expect("write fake wprs script");
        fs::set_permissions(&fake_wprs, fs::Permissions::from_mode(0o755))
            .expect("chmod +x fake wprs");

        // 4. Write session record JSON into isolated sessions dir.
        let sessions_dir = temp.path().join("sessions");
        fs::create_dir_all(&sessions_dir).expect("create sessions dir");
        let record = SessionRecord {
            version: SESSION_RECORD_VERSION,
            destination: "devbox.example".to_string(),
            destination_hash: "0123456789ab".to_string(),
            supervisor: "systemd".to_string(),
            unit_name: Some("wprsc-0123456789ab.service".to_string()),
            pid: Some(1002),
            log_file: None,
            socket_path: temp.path().join("wprs.sock").display().to_string(),
            control_socket_path: ctrl_sock.display().to_string(),
            transport: "ssh".to_string(),
        };
        fs::write(
            sessions_dir.join("devbox-0123456789ab.json"),
            serde_json::to_string(&record).unwrap(),
        )
        .expect("write session JSON");

        // 5. Start TrayService against the private bus.
        let bus_name = "org.kde.StatusNotifierItem-test-1".to_string();
        let mut service = TrayService::start(TrayServiceConfig {
            sessions_dir,
            poll_interval: Duration::from_millis(250),
            probe_timeout: Duration::from_secs(2),
            wprs_bin: fake_wprs,
            bus_address: Some(daemon.address.clone()),
            bus_name: Some(bus_name.clone()),
        })
        .expect("start TrayService");

        // Verify initial RegisterStatusNotifierItem reached mock watcher #1.
        let reg1 = watcher1_rx
            .recv_timeout(TEST_TIMEOUT)
            .expect("watcher #1 must receive RegisterStatusNotifierItem");
        assert_eq!(reg1, bus_name);

        // 6. Connect a D-Bus inspector client and subscribe to SNI + DBusMenu signals.
        let client_conn = zbus::block_on(
            Builder::address(daemon.address.as_str())
                .method_timeout(Duration::from_secs(5))
                .build(),
        )
        .expect("connect inspector client");

        let sni_signal_conn = zbus::block_on(
            Builder::address(daemon.address.as_str())
                .method_timeout(Duration::from_secs(5))
                .build(),
        )
        .expect("connect signal observer");
        let sni_rule = MatchRule::builder()
            .msg_type(MessageType::Signal)
            .interface(SNI_INTERFACE)
            .build()
            .unwrap();
        let mut sni_stream = zbus::block_on(MessageStream::for_match_rule(
            sni_rule,
            &sni_signal_conn,
            NonZeroUsize::new(64),
        ))
        .expect("subscribe to SNI signals");
        let menu_rule = MatchRule::builder()
            .msg_type(MessageType::Signal)
            .interface(MENU_INTERFACE)
            .member("LayoutUpdated")
            .build()
            .unwrap();
        let mut menu_stream = zbus::block_on(MessageStream::for_match_rule(
            menu_rule,
            &sni_signal_conn,
            NonZeroUsize::new(64),
        ))
        .expect("subscribe to DBusMenu LayoutUpdated");

        let (sig_tx, sig_rx) = crossbeam_channel::unbounded::<String>();
        let sig_tx_sni = sig_tx.clone();
        let sni_sig_thread = thread::spawn(move || {
            zbus::block_on(async move {
                while let Some(msg_res) =
                    poll_fn(|cx| Pin::new(&mut sni_stream).poll_next(cx)).await
                {
                    if let Ok(msg) = msg_res
                        && let Some(member) = msg.header().member()
                    {
                        let _ = sig_tx_sni.send(format!("sni:{member}"));
                    }
                }
            });
        });
        let menu_sig_thread = thread::spawn(move || {
            zbus::block_on(async move {
                while let Some(msg_res) =
                    poll_fn(|cx| Pin::new(&mut menu_stream).poll_next(cx)).await
                {
                    if let Ok(msg) = msg_res
                        && let Ok((rev, parent)) = msg.body().deserialize::<(u32, i32)>()
                    {
                        let _ = sig_tx.send(format!("menu:LayoutUpdated:{rev}:{parent}"));
                    }
                }
            });
        });

        // 7. Read SNI properties over D-Bus.
        let status: String = read_sni_property(&client_conn, &bus_name, "Status");
        assert_eq!(status, "Active");
        let item_is_menu: bool = read_sni_property(&client_conn, &bus_name, "ItemIsMenu");
        assert!(item_is_menu);
        let menu_path: OwnedObjectPath = read_sni_property(&client_conn, &bus_name, "Menu");
        assert_eq!(
            menu_path.as_ref(),
            ObjectPath::from_static_str_unchecked(MENU_OBJECT_PATH)
        );

        let pixmaps: Vec<DbusIconPixmap> = read_sni_property(&client_conn, &bus_name, "IconPixmap");
        assert_eq!(pixmaps.len(), 2);
        assert_eq!(
            (pixmaps[0].0, pixmaps[0].1),
            (ICON_SIZE_SMALL as i32, ICON_SIZE_SMALL as i32)
        );
        assert_eq!(
            (pixmaps[1].0, pixmaps[1].1),
            (ICON_SIZE_LARGE as i32, ICON_SIZE_LARGE as i32)
        );
        let bx = (0.76 * ICON_SIZE_SMALL as f32) as usize;
        let by = (0.76 * ICON_SIZE_SMALL as f32) as usize;
        let bidx = (by * ICON_SIZE_SMALL as usize + bx) * 4;
        let (cr, cg, cb) = status_badge_rgb(TrayStatus::Connected);
        assert_eq!(&pixmaps[0].2[bidx..bidx + 4], &[0xFF, cr, cg, cb]);

        let tooltip: DbusToolTip = read_sni_property(&client_conn, &bus_name, "ToolTip");
        assert_eq!(tooltip.2, "wprs — 1 session (connected)");
        assert!(tooltip.3.contains("devbox.example"));
        assert!(tooltip.3.contains("1 win"));
        assert!(tooltip.3.contains("Adaptive T0 Q91 4:4:4"));
        assert!(tooltip.3.contains("RTT 11.3 ms"));
        assert!(tooltip.3.contains("5.4 Mbps"));
        assert!(tooltip.3.contains("cache 90.0%"));

        // 8. Inspect DBusMenu GetLayout over D-Bus and verify safety invariants.
        let (rev0, root) = fetch_menu_layout(&client_conn, &bus_name);
        assert!(rev0 >= 1);
        let host_sub = root
            .children
            .iter()
            .find(|n| n.label().is_some_and(|l| l.contains("devbox.example")))
            .expect("host submenu must be present in DBusMenu");
        assert_eq!(host_sub.children_display(), Some("submenu"));

        let lossless_id = host_sub.find_by_label("Lossless").unwrap().id;
        let hybrid_fixed_id = host_sub.find_by_label("Hybrid (fixed)").unwrap().id;
        let adaptive_item = host_sub.find_by_label("Adaptive").unwrap();
        let adaptive_id = adaptive_item.id;
        assert_eq!(adaptive_item.toggle_type(), Some("radio"));
        assert_eq!(adaptive_item.toggle_state(), Some(1));

        let overlay_id = host_sub.find_by_label("Debug Overlay").unwrap().id;
        let debug_log_id = host_sub.find_by_label("DEBUG Logging").unwrap().id;

        let detach_idx = host_sub
            .children
            .iter()
            .position(|n| n.label() == Some("Detach"))
            .unwrap();
        let detach_id = host_sub.children[detach_idx].id;
        let restart_idx = host_sub
            .children
            .iter()
            .position(|n| n.label() == Some("Restart wprsd..."))
            .unwrap();
        assert_eq!(restart_idx, detach_idx + 2);
        assert_eq!(
            host_sub.children[detach_idx + 1].item_type(),
            Some("separator")
        );

        // Also exercise GetProperty, GetGroupProperties, and AboutToShow over D-Bus.
        let prop_reply = zbus::block_on(client_conn.call_method(
            Some(bus_name.as_str()),
            MENU_OBJECT_PATH,
            Some(MENU_INTERFACE),
            "GetProperty",
            &(detach_id, "label"),
        ))
        .expect("GetProperty must succeed");
        let prop_val: OwnedVariant = prop_reply.body().deserialize().unwrap();
        assert_eq!(<&str>::try_from(&prop_val).unwrap(), "Detach");

        let group_reply = zbus::block_on(client_conn.call_method(
            Some(bus_name.as_str()),
            MENU_OBJECT_PATH,
            Some(MENU_INTERFACE),
            "GetGroupProperties",
            &(vec![detach_id, QUIT_TRAY_ID], vec!["label".to_string()]),
        ))
        .expect("GetGroupProperties must succeed");
        let group_props: Vec<(i32, HashMap<String, OwnedVariant>)> =
            group_reply.body().deserialize().unwrap();
        assert_eq!(group_props.len(), 2);
        assert_eq!(group_props[0].0, detach_id);
        assert_eq!(group_props[1].0, QUIT_TRAY_ID);

        let about_reply = zbus::block_on(client_conn.call_method(
            Some(bus_name.as_str()),
            MENU_OBJECT_PATH,
            Some(MENU_INTERFACE),
            "AboutToShow",
            &(0i32,),
        ))
        .expect("AboutToShow must succeed");
        assert!(!about_reply.body().deserialize::<bool>().unwrap());

        let restart_parent = &host_sub.children[restart_idx];
        assert_eq!(restart_parent.children_display(), Some("submenu"));
        assert_eq!(restart_parent.children.len(), 3);
        assert_eq!(restart_parent.children[0].enabled(), Some(false));
        assert_eq!(restart_parent.children[1].item_type(), Some("separator"));
        let confirm_restart_id = restart_parent.children[2].id;
        assert_eq!(
            restart_parent.children[2].label(),
            Some("Confirm Restart wprsd")
        );

        // 9. Click mode items (`Hybrid (fixed)`, `Adaptive`, `Lossless`) and verify
        //    control requests + LayoutUpdated signal + radio toggle updates.
        click_menu_item(&client_conn, &bus_name, hybrid_fixed_id);
        wait_until(TEST_TIMEOUT, "Hybrid (fixed) applied", || {
            let (_, tree) = fetch_menu_layout(&client_conn, &bus_name);
            tree.find_by_label("Hybrid (fixed)")
                .and_then(DecodedMenuItem::toggle_state)
                == Some(1)
        });

        click_menu_item(&client_conn, &bus_name, adaptive_id);
        wait_until(TEST_TIMEOUT, "Adaptive applied", || {
            let (_, tree) = fetch_menu_layout(&client_conn, &bus_name);
            tree.find_by_label("Adaptive")
                .and_then(DecodedMenuItem::toggle_state)
                == Some(1)
        });

        click_menu_item(&client_conn, &bus_name, lossless_id);
        wait_until(TEST_TIMEOUT, "Lossless applied", || {
            let (_, tree) = fetch_menu_layout(&client_conn, &bus_name);
            tree.find_by_label("Lossless")
                .and_then(DecodedMenuItem::toggle_state)
                == Some(1)
        });

        // 10. Toggle Debug Overlay ON then OFF.
        click_menu_item(&client_conn, &bus_name, overlay_id);
        wait_until(TEST_TIMEOUT, "Debug Overlay ON", || {
            let (_, tree) = fetch_menu_layout(&client_conn, &bus_name);
            tree.find_by_label("Debug Overlay")
                .and_then(DecodedMenuItem::toggle_state)
                == Some(1)
        });
        click_menu_item(&client_conn, &bus_name, overlay_id);
        wait_until(TEST_TIMEOUT, "Debug Overlay OFF", || {
            let (_, tree) = fetch_menu_layout(&client_conn, &bus_name);
            tree.find_by_label("Debug Overlay")
                .and_then(DecodedMenuItem::toggle_state)
                == Some(0)
        });

        // 11. Toggle DEBUG Logging ON (switches from `"warn"` to `"debug"`) then OFF
        //     (restores remembered `"warn"`!).
        click_menu_item(&client_conn, &bus_name, debug_log_id);
        wait_until(TEST_TIMEOUT, "DEBUG Logging ON", || {
            let (_, tree) = fetch_menu_layout(&client_conn, &bus_name);
            tree.find_by_label("DEBUG Logging")
                .and_then(DecodedMenuItem::toggle_state)
                == Some(1)
        });
        click_menu_item(&client_conn, &bus_name, debug_log_id);
        wait_until(TEST_TIMEOUT, "DEBUG Logging OFF restores warn", || {
            let (_, tree) = fetch_menu_layout(&client_conn, &bus_name);
            tree.find_by_label("DEBUG Logging")
                .and_then(DecodedMenuItem::toggle_state)
                == Some(0)
        });

        // Verify exact recorded control-socket mutation sequence.
        {
            let requests = mock_state.lock().unwrap().requests.clone();
            assert_eq!(
                requests,
                vec![
                    WprscControlRequest::SetCompressionMode {
                        mode: CompressionMode::hybrid_default(),
                        adaptive_hybrid: Some(false),
                    },
                    WprscControlRequest::SetCompressionMode {
                        mode: CompressionMode::hybrid_default(),
                        adaptive_hybrid: Some(true),
                    },
                    WprscControlRequest::SetCompressionMode {
                        mode: CompressionMode::Lossless,
                        adaptive_hybrid: None,
                    },
                    WprscControlRequest::SetDebugOverlay {
                        action: DebugOverlayAction::On,
                    },
                    WprscControlRequest::SetDebugOverlay {
                        action: DebugOverlayAction::Off,
                    },
                    WprscControlRequest::SetLogLevel {
                        filter: "debug".to_string(),
                        target: LogTarget::Stderr,
                        scope: LogScope::Both,
                    },
                    WprscControlRequest::SetLogLevel {
                        filter: "warn".to_string(),
                        target: LogTarget::Stderr,
                        scope: LogScope::Both,
                    },
                ]
            );
        }

        // 12. Clicking the parent `Restart wprsd...` submenu MUST NOT invoke `wprs`;
        //     clicking `Confirm Restart wprsd` MUST invoke `wprs restart-wprsd devbox.example`.
        click_menu_item(&client_conn, &bus_name, restart_parent.id);
        thread::sleep(Duration::from_millis(150));
        assert!(
            !wprs_invocations.exists(),
            "clicking parent Restart wprsd... submenu must never trigger restart"
        );

        click_menu_item(&client_conn, &bus_name, confirm_restart_id);
        wait_until(TEST_TIMEOUT, "Confirm Restart wprsd runs fake wprs", || {
            fs::read_to_string(&wprs_invocations)
                .is_ok_and(|content| content.lines().any(|l| l == "restart-wprsd devbox.example"))
        });

        click_menu_item(&client_conn, &bus_name, detach_id);
        wait_until(TEST_TIMEOUT, "Detach runs fake wprs", || {
            fs::read_to_string(&wprs_invocations)
                .is_ok_and(|content| content.lines().any(|l| l == "detach devbox.example"))
        });

        // 13. Transition session state Connected -> Error and verify SNI `NewIcon`,
        //     `NewStatus`, updated `IconPixmap` badge color, and `LayoutUpdated`.
        while sig_rx.try_recv().is_ok() {}
        {
            let mut guard = mock_state.lock().unwrap();
            guard.info.server_info = None;
            guard.info.server_info_error = Some("wprsd query timed out".to_string());
        }
        service.trigger_refresh();

        let mut saw_new_icon = false;
        let mut saw_new_status = false;
        let mut saw_layout_updated = false;
        let deadline = Instant::now() + TEST_TIMEOUT;
        while !(saw_new_icon && saw_new_status && saw_layout_updated) && Instant::now() < deadline {
            if let Ok(sig) = sig_rx.recv_timeout(Duration::from_millis(100)) {
                if sig == "sni:NewIcon" {
                    saw_new_icon = true;
                } else if sig == "sni:NewStatus" {
                    saw_new_status = true;
                } else if sig.starts_with("menu:LayoutUpdated:") {
                    saw_layout_updated = true;
                }
            }
        }
        assert!(saw_new_icon, "expected SNI NewIcon signal on status change");
        assert!(
            saw_new_status,
            "expected SNI NewStatus signal on status change"
        );
        assert!(
            saw_layout_updated,
            "expected DBusMenu LayoutUpdated signal on menu change"
        );

        let err_status: String = read_sni_property(&client_conn, &bus_name, "Status");
        assert_eq!(err_status, "NeedsAttention");
        let err_pixmaps: Vec<DbusIconPixmap> =
            read_sni_property(&client_conn, &bus_name, "IconPixmap");
        let (er, eg, eb) = status_badge_rgb(TrayStatus::Error);
        assert_eq!(&err_pixmaps[0].2[bidx..bidx + 4], &[0xFF, er, eg, eb]);

        // 14. Disconnect mock watcher #1 and start mock watcher #2 -> verify automatic
        //     re-registration via `NameOwnerChanged`!
        let _ = zbus::block_on(watcher1_conn.close());
        let (watcher2_conn, watcher2_rx) = start_mock_watcher(&daemon.address);
        let reg2 = watcher2_rx
            .recv_timeout(TEST_TIMEOUT)
            .expect("wprs-tray must automatically re-register when watcher restarts");
        assert_eq!(reg2, bus_name);

        // 15. Click `Quit Tray` over D-Bus -> verifies clean exit notification without
        //     affecting the mock control server.
        click_menu_item(&client_conn, &bus_name, QUIT_TRAY_ID);
        let exit_reason = service
            .exit_receiver()
            .recv_timeout(TEST_TIMEOUT)
            .expect("Quit Tray must notify exit_receiver");
        assert_eq!(exit_reason, TrayExitReason::UserQuit);

        service.stop();
        let _ = zbus::block_on(watcher2_conn.close());
        let _ = zbus::block_on(sni_signal_conn.close());
        let _ = zbus::block_on(client_conn.close());
        let _ = sni_sig_thread.join();
        let _ = menu_sig_thread.join();

        // Control socket stays alive after tray exits (zero session ownership).
        let post_quit_info =
            wprsc::tray::sessions::probe_session_info(&ctrl_sock, Duration::from_secs(2))
                .expect("wprsc session must survive wprs-tray exit");
        assert_eq!(post_quit_info.pid, 1002);
    }

    #[test]
    fn wprs_tray_binary_build_info_and_clean_sigterm_exit() {
        let bin = env!("CARGO_BIN_EXE_wprs-tray");

        // 1. `--build-info` prints valid BuildInfo JSON with `dbus` enabled without
        //    needing a D-Bus session bus.
        let output = Command::new(bin)
            .arg("--build-info")
            .env_remove("DBUS_SESSION_BUS_ADDRESS")
            .output()
            .expect("spawn wprs-tray --build-info");
        assert!(
            output.status.success(),
            "wprs-tray --build-info failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let build_info: BuildInfo =
            serde_json::from_slice(&output.stdout).expect("parse wprs-tray --build-info JSON");
        assert!(build_info.features.iter().any(|f| f == "dbus"));

        // 2. Launching the real `wprs-tray` binary registers with StatusNotifierWatcher
        //    and exits with status 0 on SIGTERM.
        let temp = TempDir::new("wprs_tray_bin");
        let Some(daemon) = PrivateDbusDaemon::start(temp.path()) else {
            return;
        };
        let (watcher_conn, watcher_rx) = start_mock_watcher(&daemon.address);
        let sessions_dir = temp.path().join("sessions");
        fs::create_dir_all(&sessions_dir).unwrap();
        let bus_name = format!("org.kde.StatusNotifierItem-bin-{}-1", process::id());

        struct ChildGuard(Option<Child>);
        impl Drop for ChildGuard {
            fn drop(&mut self) {
                if let Some(mut child) = self.0.take() {
                    let _ = child.kill();
                    let _ = child.wait();
                }
            }
        }

        let mut child_guard = ChildGuard(Some(
            Command::new(bin)
                .args([
                    "--poll-interval-ms",
                    "250",
                    "--sessions-dir",
                    &sessions_dir.display().to_string(),
                    "--bus-name",
                    &bus_name,
                ])
                .env("DBUS_SESSION_BUS_ADDRESS", &daemon.address)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .expect("spawn wprs-tray binary"),
        ));

        let registered = watcher_rx
            .recv_timeout(TEST_TIMEOUT)
            .expect("wprs-tray binary must register with StatusNotifierWatcher");
        assert_eq!(registered, bus_name);

        let child = child_guard.0.as_mut().unwrap();
        let pid = i32::try_from(child.id()).expect("child PID fits in pid_t");
        signal::kill(Pid::from_raw(pid), Signal::SIGTERM).expect("SIGTERM to wprs-tray failed");

        let deadline = Instant::now() + TEST_TIMEOUT;
        let status = loop {
            if let Some(status) = child.try_wait().expect("poll wprs-tray exit") {
                child_guard.0 = None;
                break status;
            }
            assert!(
                Instant::now() < deadline,
                "wprs-tray did not exit cleanly after SIGTERM"
            );
            thread::sleep(Duration::from_millis(20));
        };
        assert!(
            status.success(),
            "wprs-tray must exit 0 on SIGTERM, got {status}"
        );
        let _ = zbus::block_on(watcher_conn.close());
    }

    #[test]
    fn wprs_tray_bus_disconnect_signals_failure_and_exits_nonzero() {
        let temp = TempDir::new("wprs_tray_bus_drop");
        let Some(daemon1) = PrivateDbusDaemon::start(temp.path()) else {
            return;
        };
        let sessions_dir = temp.path().join("sessions");
        fs::create_dir_all(&sessions_dir).unwrap();
        let bus_name = format!("org.kde.StatusNotifierItem-drop-{}-1", process::id());

        let mut service = TrayService::start(TrayServiceConfig {
            sessions_dir: sessions_dir.clone(),
            poll_interval: Duration::from_millis(500),
            probe_timeout: Duration::from_secs(1),
            wprs_bin: PathBuf::from("wprs"),
            bus_address: Some(daemon1.address.clone()),
            bus_name: Some(bus_name),
        })
        .expect("start TrayService");

        // Killing the session D-Bus daemon must surface `BusDisconnected` rather
        // than hanging silently forever.
        drop(daemon1);
        let reason = service
            .exit_receiver()
            .recv_timeout(TEST_TIMEOUT)
            .expect("TrayService must report BusDisconnected when D-Bus exits");
        assert!(
            matches!(reason, TrayExitReason::BusDisconnected(_)),
            "expected BusDisconnected, got {reason:?}"
        );
        service.stop();

        // Also verify the real `wprs-tray` binary exits non-zero when D-Bus drops
        // so systemd `Restart=on-failure` restarts it.
        let temp_bin = TempDir::new("wprs_tray_bin_drop");
        let Some(daemon2) = PrivateDbusDaemon::start(temp_bin.path()) else {
            return;
        };
        let (watcher_conn, watcher_rx) = start_mock_watcher(&daemon2.address);
        let bin = env!("CARGO_BIN_EXE_wprs-tray");
        let bin_bus_name = format!("org.kde.StatusNotifierItem-bindrop-{}-1", process::id());
        let mut child = Command::new(bin)
            .args([
                "--poll-interval-ms",
                "500",
                "--sessions-dir",
                &sessions_dir.display().to_string(),
                "--bus-name",
                &bin_bus_name,
            ])
            .env("DBUS_SESSION_BUS_ADDRESS", &daemon2.address)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn wprs-tray binary");

        let reg = watcher_rx
            .recv_timeout(TEST_TIMEOUT)
            .expect("wprs-tray binary must register before bus drop");
        assert_eq!(reg, bin_bus_name);

        let _ = zbus::block_on(watcher_conn.close());
        drop(daemon2);

        let deadline = Instant::now() + TEST_TIMEOUT;
        let status = loop {
            if let Some(status) = child.try_wait().expect("poll wprs-tray exit") {
                break status;
            }
            if Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                panic!("wprs-tray did not exit after D-Bus disconnect");
            }
            thread::sleep(Duration::from_millis(20));
        };
        assert!(
            !status.success(),
            "wprs-tray must exit non-zero on D-Bus disconnect, got {status}"
        );
    }

    #[test]
    fn wprs_tray_quit_tray_triggers_immediately_during_slow_poll() {
        let temp = TempDir::new("wprs_tray_fast_quit");
        let Some(daemon) = PrivateDbusDaemon::start(temp.path()) else {
            return;
        };

        // Start a control socket that deliberately stalls for 3 seconds on Info.
        let slow_sock = temp.path().join("wprsc-ctrl_slow.sock");
        let (probe_started_tx, probe_started_rx) = crossbeam_channel::bounded::<()>(2);
        let (release_probe_tx, release_probe_rx) = crossbeam_channel::bounded::<()>(2);
        let _slow_guard = control_server::start(&slow_sock, move |_line| {
            let _ = probe_started_tx.try_send(());
            let _ = release_probe_rx.recv_timeout(Duration::from_secs(4));
            Err(anyhow::anyhow!("slow probe aborted"))
        })
        .expect("start slow control socket");

        let sessions_dir = temp.path().join("sessions");
        fs::create_dir_all(&sessions_dir).unwrap();
        let record = SessionRecord {
            version: SESSION_RECORD_VERSION,
            destination: "slowbox.example".to_string(),
            destination_hash: "deadbeef0001".to_string(),
            supervisor: "detached".to_string(),
            unit_name: None,
            pid: Some(999_999),
            log_file: None,
            socket_path: temp.path().join("wprs.sock").display().to_string(),
            control_socket_path: slow_sock.display().to_string(),
            transport: "ssh".to_string(),
        };

        let bus_name = format!("org.kde.StatusNotifierItem-fastquit-{}-1", process::id());
        let mut service = TrayService::start(TrayServiceConfig {
            sessions_dir: sessions_dir.clone(),
            poll_interval: Duration::from_secs(60),
            probe_timeout: Duration::from_secs(4),
            wprs_bin: PathBuf::from("wprs"),
            bus_address: Some(daemon.address.clone()),
            bus_name: Some(bus_name.clone()),
        })
        .expect("start TrayService");

        // Add the slow session and trigger a refresh so `wprs-tray-worker` blocks inside `poll_sessions_until`.
        fs::write(
            sessions_dir.join("slow.json"),
            serde_json::to_string(&record).unwrap(),
        )
        .unwrap();
        service.trigger_refresh();
        probe_started_rx
            .recv_timeout(TEST_TIMEOUT)
            .expect("worker must enter slow probe");

        let client_conn = zbus::block_on(
            Builder::address(daemon.address.as_str())
                .method_timeout(Duration::from_secs(5))
                .build(),
        )
        .expect("connect inspector client");

        // Clicking `Quit Tray` while the worker is blocked must deliver `UserQuit` immediately.
        let started = Instant::now();
        click_menu_item(&client_conn, &bus_name, QUIT_TRAY_ID);
        let reason = service
            .exit_receiver()
            .recv_timeout(Duration::from_millis(500))
            .expect("Quit Tray must not block behind an in-flight session poll");
        assert_eq!(reason, TrayExitReason::UserQuit);
        assert!(
            started.elapsed() < Duration::from_millis(500),
            "Quit Tray took too long: {:?}",
            started.elapsed()
        );

        let _ = release_probe_tx.try_send(());
        service.stop();
        let _ = zbus::block_on(client_conn.close());
    }
}
