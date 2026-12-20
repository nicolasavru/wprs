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

//! Background runtime wiring `wprsd <-> UnixStream <-> wprsc <-> WlcsHost`.

use std::collections::HashMap;
use std::collections::VecDeque;
use std::env;
use std::fs;
use std::io::ErrorKind;
use std::io::Read;
use std::io::Write;
use std::os::fd::AsFd;
use std::os::fd::BorrowedFd;
use std::os::fd::IntoRawFd;
use std::os::fd::RawFd;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::path::PathBuf;
use std::process;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicU32;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::sync::mpsc::SyncSender;
use std::thread;
use std::thread::JoinHandle;
use std::time::Duration;
use std::time::Instant;

use nix::poll::PollFd;
use nix::poll::PollFlags;
use nix::poll::PollTimeout;
use nix::poll::poll;
use nix::sys::stat;
use smithay::reexports::calloop::EventLoop;
use smithay::reexports::calloop::channel::Event as ChannelEvent;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::Display;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay_client_toolkit::reexports::calloop_wayland_source::WaylandSource;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::globals::registry_queue_init;
use tracing::warn;
use wprs_protocol::serialization::ClientConnectOptions;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::Event;
use wprs_protocol::serialization::RecvType;
use wprs_protocol::serialization::Request;
use wprs_protocol::serialization::SendType;
use wprs_protocol::serialization::Serializer;
use wprs_protocol::serialization::SerializerWriter;
use wprs_protocol::serialization::ServerOptions;
use wprs_protocol::serialization::TileCacheResumeToken;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprsc::client::ClientOptions;
use wprsc::client::WprsClientState;
use wprsc::video;
use wprsd::proto_conv::ClientIdExt;
use wprsd::proto_conv::WlSurfaceIdExt;
use wprsd::server::WprsServerState;
use wprsd::server::smithay_handlers::ClientState;

use crate::host::WlcsHost;

const SYNC_TIMEOUT: Duration = Duration::from_secs(10);

static UMASK_LOCK: Mutex<()> = Mutex::new(());

/// Stable socket identity `(st_dev, st_ino)` immune to fd reuse and `dup`.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
pub struct ClientSocketKey {
    pub dev: u64,
    pub ino: u64,
}

impl ClientSocketKey {
    pub fn from_fd(fd: BorrowedFd<'_>) -> Option<Self> {
        let st = stat::fstat(fd).ok()?;
        Some(Self {
            dev: st.st_dev,
            ino: st.st_ino,
        })
    }
}

struct TempSocketDir {
    path: PathBuf,
}

impl TempSocketDir {
    fn new() -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(1);

        let _guard = UMASK_LOCK.lock().expect("UMASK_LOCK poisoned");
        let base = env::temp_dir();
        let pid = process::id();
        loop {
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = base.join(format!("wprs-wlcs-{pid}-{id}"));
            match fs::create_dir(&path) {
                Ok(()) => return Self { path },
                Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
                Err(err) => panic!("Failed to create temp WLCS dir {}: {err}", path.display()),
            }
        }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempSocketDir {
    fn drop(&mut self) {
        // Best-effort cleanup of temp socket directory on teardown.
        let _ = fs::remove_dir_all(&self.path);
    }
}

struct WprsdNode {
    event_loop: Option<EventLoop<'static, WprsServerState>>,
    display: Option<Display<WprsServerState>>,
    state: Option<WprsServerState>,
}

impl WprsdNode {
    fn new(socket_path: &Path) -> Self {
        let mut serializer: Serializer<Request, Event> = {
            let _guard = UMASK_LOCK.lock().expect("UMASK_LOCK poisoned");
            Serializer::new_server_with_options(socket_path, ServerOptions::default())
                .expect("Failed to start wprsd Serializer.")
        };
        let reader = serializer
            .reader()
            .expect("wprsd Serializer missing reader channel.");

        let event_loop: EventLoop<WprsServerState> =
            EventLoop::try_new().expect("Failed to create wprsd EventLoop.");
        let display: Display<WprsServerState> =
            Display::new().expect("Failed to create wprsd Wayland Display.");

        let state = WprsServerState::new(
            display.handle(),
            event_loop.handle(),
            serializer,
            None,
            Duration::from_millis(16),
            false,
            None,
        )
        .expect("Failed to create WprsServerState.");

        event_loop
            .handle()
            .insert_source(reader, |event, _metadata, state| match event {
                ChannelEvent::Msg((conn_id, msg)) => state.handle_event(conn_id, msg),
                ChannelEvent::Closed => {
                    unreachable!("wprsd serializer reader channel closed unexpectedly.");
                },
            })
            .expect("Failed to register wprsd serializer reader on EventLoop.");

        Self {
            event_loop: Some(event_loop),
            display: Some(display),
            state: Some(state),
        }
    }

    fn state(&self) -> &WprsServerState {
        self.state
            .as_ref()
            .expect("WprsdNode state already dropped.")
    }

    fn poll_fds(&mut self) -> (BorrowedFd<'_>, BorrowedFd<'_>) {
        let display_fd = self
            .display
            .as_mut()
            .expect("WprsdNode display already dropped.")
            .backend()
            .poll_fd();
        let loop_fd = self
            .event_loop
            .as_ref()
            .expect("WprsdNode event_loop already dropped.")
            .as_fd();
        (display_fd, loop_fd)
    }

    fn insert_client(&self, stream: UnixStream) -> (Client, ClientId) {
        let writer = self.state().serializer.writer();
        let client = self
            .display
            .as_ref()
            .expect("WprsdNode display already dropped.")
            .handle()
            .insert_client(stream, Arc::new(ClientState::new(writer)))
            .expect("Failed to insert WLCS client into wprsd Display.");
        let client_id = ClientId::from_client(&client);
        (client, client_id)
    }

    fn pump(&mut self) {
        let display = self
            .display
            .as_mut()
            .expect("WprsdNode display already dropped.");
        let event_loop = self
            .event_loop
            .as_mut()
            .expect("WprsdNode event_loop already dropped.");
        let state = self
            .state
            .as_mut()
            .expect("WprsdNode state already dropped.");

        display
            .dispatch_clients(state)
            .expect("wprsd dispatch_clients failed.");
        event_loop
            .dispatch(Some(Duration::ZERO), state)
            .expect("wprsd event_loop dispatch failed.");
        display
            .flush_clients()
            .expect("wprsd flush_clients failed.");
    }
}

impl Drop for WprsdNode {
    fn drop(&mut self) {
        // Drop the calloop `EventLoop` (which owns `reader_rx`) before
        // dropping `state` so `Serializer` shuts down cleanly.
        self.event_loop.take();
        self.state.take();
        self.display.take();
    }
}

struct WprscNode {
    // Declared FIRST so `WprsClientState::drop` disconnects the wire socket
    // before `event_loop` or `conn` drops.
    state: WprsClientState,
    event_loop: EventLoop<'static, WprsClientState>,
    conn: Connection,
    writer: SerializerWriter<Event>,
    last_heartbeat_ack: Arc<AtomicU64>,
}

impl WprscNode {
    fn connect(socket_path: &Path, host: &mut WlcsHost) -> (Self, Client) {
        let options = ClientOptions::default();
        let connect_options = ClientConnectOptions {
            force: true,
            tile_cache_l2: options.tile_cache_l2.clamped(),
            cache_resume: TileCacheResumeToken::NONE,
            allow_local_shm: false,
            supported_video_codecs: video::supported_video_codecs(),
            video_only: false,
        };
        let mut serializer: Serializer<Event, Request> =
            Serializer::new_client_with_options(socket_path, connect_options)
                .expect("wprsc Serializer::new_client_with_options failed.");
        let writer = serializer.writer();
        let reader = serializer
            .reader()
            .expect("wprsc Serializer missing reader channel.");

        let (host_sock, client_sock) =
            UnixStream::pair().expect("Failed to create UnixStream pair for wprsc <-> host.");
        let host_client = host.insert_client(host_sock);
        let conn = Connection::from_socket(client_sock)
            .expect("Failed to wrap client UnixStream in Connection.");

        let (globals, event_queue) = thread::scope(|scope| {
            let init = scope.spawn(|| {
                registry_queue_init::<WprsClientState>(&conn)
                    .expect("wprsc registry_queue_init against WlcsHost failed.")
            });
            while !init.is_finished() {
                host.dispatch();
                thread::yield_now();
            }
            init.join().expect("registry_queue_init thread panicked.")
        });

        let event_loop: EventLoop<WprsClientState> =
            EventLoop::try_new().expect("Failed to create wprsc EventLoop.");

        let mut state = WprsClientState::new(
            event_queue.handle(),
            globals,
            conn.clone(),
            serializer,
            event_loop.handle(),
            options,
        )
        .expect("WprsClientState::new failed.");
        let decode_results = state
            .take_decode_result_channel()
            .expect("WprsClientState missing decode result channel.");

        let last_heartbeat_ack = Arc::new(AtomicU64::new(0));
        let ack_counter = Arc::clone(&last_heartbeat_ack);

        event_loop
            .handle()
            .insert_source(
                reader,
                move |event, _metadata, state: &mut WprsClientState| match event {
                    ChannelEvent::Msg((_, msg)) => {
                        if let RecvType::Object(Request::HeartbeatAck {
                            seq,
                            uplink_congested: _,
                        }) = &msg
                        {
                            ack_counter.fetch_max(*seq, Ordering::Release);
                        }
                        state.handle_request(msg);
                    },
                    ChannelEvent::Closed => state.on_transport_closed(),
                },
            )
            .expect("Failed to register wprsc reader on EventLoop.");

        event_loop
            .handle()
            .insert_source(
                decode_results,
                |event, _metadata, state: &mut WprsClientState| {
                    if let ChannelEvent::Msg(result) = event {
                        state.handle_decode_result(result);
                    }
                },
            )
            .expect("Failed to register wprsc decode_results on EventLoop.");

        WaylandSource::new(conn.clone(), event_queue)
            .insert(event_loop.handle())
            .expect("Failed to insert wprsc WaylandSource into EventLoop.");

        (
            Self {
                state,
                event_loop,
                conn,
                writer,
                last_heartbeat_ack,
            },
            host_client,
        )
    }

    fn event_loop_fd(&self) -> BorrowedFd<'_> {
        self.event_loop.as_fd()
    }

    fn pump(&mut self) {
        self.conn.flush().expect("wprsc Wayland flush failed.");
        self.event_loop
            .dispatch(Some(Duration::ZERO), &mut self.state)
            .expect("wprsc event_loop dispatch failed.");
        self.conn
            .flush()
            .expect("wprsc Wayland post-dispatch flush failed.");
    }
}

enum Command {
    NewClient {
        key: ClientSocketKey,
        stream: UnixStream,
        reply: SyncSender<()>,
    },
    PositionWindow {
        key: ClientSocketKey,
        surface_proto_id: u32,
        x: i32,
        y: i32,
        reply: SyncSender<()>,
    },
    PointerMoveAbsolute {
        x: f64,
        y: f64,
        reply: SyncSender<()>,
    },
    PointerMoveRelative {
        dx: f64,
        dy: f64,
        reply: SyncSender<()>,
    },
    PointerButtonDown {
        button: u32,
        reply: SyncSender<()>,
    },
    PointerButtonUp {
        button: u32,
        reply: SyncSender<()>,
    },
    TouchDown {
        device_id: u32,
        x: f64,
        y: f64,
        reply: SyncSender<()>,
    },
    TouchMove {
        device_id: u32,
        x: f64,
        y: f64,
        reply: SyncSender<()>,
    },
    TouchUp {
        device_id: u32,
        reply: SyncSender<()>,
    },
    Stop {
        reply: SyncSender<()>,
    },
}

#[derive(Clone)]
struct CommandSender {
    queue: Arc<Mutex<VecDeque<Command>>>,
    wake_tx: Arc<Mutex<UnixStream>>,
}

impl CommandSender {
    fn send(&self, cmd: Command) {
        {
            let mut guard = self.queue.lock().expect("WLCS command queue poisoned");
            guard.push_back(cmd);
        }
        let mut wake = self.wake_tx.lock().expect("WLCS wake pipe poisoned");
        if let Err(err) = wake.write(&[1u8])
            && err.kind() != ErrorKind::WouldBlock
        {
            warn!(?err, "Failed to signal WLCS runtime wake pipe.");
        }
    }

    fn call(&self, build: impl FnOnce(SyncSender<()>) -> Command) {
        let (tx, rx) = mpsc::sync_channel(1);
        self.send(build(tx));
        if let Err(err) = rx.recv() {
            warn!(?err, "WLCS runtime exited before replying to command.");
        }
    }
}

struct WlcsRuntime {
    // Field drop order guarantees clean teardown:
    // 1. `client` disconnects cleanly while `server` is still alive.
    // 2. `wlcs_clients` drops WLCS client handles.
    // 3. `server` tears down `wprsd`.
    // 4. `host` tears down `WlcsHost`.
    // 5. `_temp_dir` removes the temp socket directory.
    client: WprscNode,
    wlcs_clients: HashMap<ClientSocketKey, (Client, ClientId)>,
    server: WprsdNode,
    host: WlcsHost,
    host_client: Client,
    _temp_dir: TempSocketDir,
    next_sync_seq: u64,
    running: bool,
}

impl WlcsRuntime {
    fn start() -> Self {
        let temp_dir = TempSocketDir::new();
        let socket_path = temp_dir.path().join("wprs.sock");
        let server = WprsdNode::new(&socket_path);
        let mut host = WlcsHost::new();
        let (client, host_client) = WprscNode::connect(&socket_path, &mut host);

        let mut runtime = Self {
            client,
            wlcs_clients: HashMap::new(),
            server,
            host,
            host_client,
            _temp_dir: temp_dir,
            next_sync_seq: 1,
            running: true,
        };
        runtime.wait_for_session_ready();
        runtime
    }

    fn pump_once(&mut self) {
        self.server.pump();
        self.client.pump();
        self.host.dispatch();
        self.client.pump();
        self.host.dispatch();
        self.server.pump();
    }

    fn pump_until(&mut self, description: &str, mut predicate: impl FnMut(&Self) -> bool) -> bool {
        let deadline = Instant::now() + SYNC_TIMEOUT;
        let mut spins = 0u32;
        loop {
            self.pump_once();
            if predicate(self) {
                return true;
            }
            if Instant::now() >= deadline {
                warn!(description, "Timed out waiting in WLCS runtime.");
                return false;
            }
            spins += 1;
            if spins < 8 {
                thread::yield_now();
            } else {
                thread::sleep(Duration::from_millis(1));
            }
        }
    }

    fn wait_for_session_ready(&mut self) {
        let ready = self.pump_until(
            "wprsc <-> wprsd initial handshake and seat/output sync",
            |rt| {
                rt.server.state().serializer.other_end_connected()
                    && !rt.server.state().outputs.is_empty()
                    && rt.server.state().has_touch_capability()
                    && rt.client.state.capabilities.get(Duration::ZERO).is_some()
                    && rt.host.client_has_bound_seat_devices(&rt.host_client)
            },
        );
        assert!(ready, "WLCS stack failed to establish initial session.");
        let host_client = self.host_client.clone();
        self.host.set_initial_selection_focus(host_client);
        self.wire_barrier();
    }

    /// Executes a strictly FIFO `Event::Heartbeat -> Request::HeartbeatAck`
    /// roundtrip across `wprsc -> UnixStream -> wprsd -> UnixStream -> wprsc`.
    fn wire_barrier(&mut self) {
        let seq = self.next_sync_seq;
        self.next_sync_seq += 1;
        let sent = self.client.writer.send(SendType::Object(Event::Heartbeat {
            seq,
            last_rtt_us: None,
        }));
        if !sent {
            return;
        }
        self.pump_until("wire heartbeat barrier", |rt| {
            rt.client.last_heartbeat_ack.load(Ordering::Acquire) >= seq
        });
    }

    fn wait_frames_quiescent(&mut self) {
        self.pump_until("frame encode/decode quiescence", |rt| {
            !rt.server.state().has_encode_in_flight()
                && rt.server.state().in_flight_frame_count() == 0
                && rt.server.state().deferred_surface_count() == 0
        });
    }

    /// Flushes all pending WLCS client requests, encodes, wire requests,
    /// decodes, and host commits into `WlcsHost`.
    fn drain_upstream(&mut self) {
        self.server.pump();
        self.wait_frames_quiescent();
        self.wire_barrier();
        self.client.pump();
        self.host.dispatch();
        if self.server.state().has_encode_in_flight()
            || self.server.state().in_flight_frame_count() > 0
            || self.server.state().deferred_surface_count() > 0
        {
            self.wait_frames_quiescent();
            self.wire_barrier();
            self.client.pump();
            self.host.dispatch();
        }
    }

    /// Flushes all events emitted by `WlcsHost` through `wprsc`, across the
    /// wire socket, through `wprsd`, and out to every WLCS client socket.
    fn drain_downstream(&mut self) {
        self.host.dispatch();
        self.client.pump();
        self.wire_barrier();
        self.server.pump();
    }

    fn handle_position_window(
        &mut self,
        key: ClientSocketKey,
        surface_proto_id: u32,
        x: i32,
        y: i32,
    ) {
        self.drain_upstream();

        let Some((wprsd_client, wprsd_client_id)) = self.wlcs_clients.get(&key).cloned() else {
            warn!(?key, "position_window_absolute for unknown WLCS client.");
            return;
        };
        let Ok(wprsd_surface) = wprsd_client
            .object_from_protocol_id::<WlSurface>(&self.server.state().dh, surface_proto_id)
        else {
            warn!(
                surface_proto_id,
                "position_window_absolute for unknown wl_surface."
            );
            return;
        };
        let client_surface = ClientSurface {
            client: wprsd_client_id,
            surface: WlSurfaceId::from_surface(&wprsd_surface),
        };

        let found = self.pump_until("host window materialization", |rt| {
            let Some(host_obj_id) = rt.client.state.object_bimap.get_by_left(&client_surface)
            else {
                return false;
            };
            rt.host
                .window_ready_for_surface(&rt.host_client, host_obj_id.protocol_id())
                && !rt.server.state().has_encode_in_flight()
                && rt.server.state().in_flight_frame_count() == 0
                && rt.server.state().deferred_surface_count() == 0
        });
        if !found {
            return;
        }
        self.wire_barrier();
        self.client.pump();
        self.host.dispatch();

        let Some(host_obj_id) = self.client.state.object_bimap.get_by_left(&client_surface) else {
            return;
        };
        let host_proto_id = host_obj_id.protocol_id();
        let positioned = self
            .host
            .position_window_absolute(&self.host_client, host_proto_id, x, y);
        if !positioned {
            warn!(host_proto_id, "Failed to position host toplevel window.");
        }
        self.drain_downstream();
    }

    fn handle_command(&mut self, cmd: Command) {
        match cmd {
            Command::NewClient { key, stream, reply } => {
                let inserted = self.server.insert_client(stream);
                self.wlcs_clients.insert(key, inserted);
                self.server.pump();
                let _ = reply.send(());
            },
            Command::PositionWindow {
                key,
                surface_proto_id,
                x,
                y,
                reply,
            } => {
                self.handle_position_window(key, surface_proto_id, x, y);
                let _ = reply.send(());
            },
            Command::PointerMoveAbsolute { x, y, reply } => {
                self.drain_upstream();
                self.host.pointer_move_absolute(x, y);
                self.drain_downstream();
                let _ = reply.send(());
            },
            Command::PointerMoveRelative { dx, dy, reply } => {
                self.drain_upstream();
                self.host.pointer_move_relative(dx, dy);
                self.drain_downstream();
                let _ = reply.send(());
            },
            Command::PointerButtonDown { button, reply } => {
                self.drain_upstream();
                self.host.pointer_button_down(button);
                self.drain_downstream();
                let _ = reply.send(());
            },
            Command::PointerButtonUp { button, reply } => {
                self.drain_upstream();
                self.host.pointer_button_up(button);
                self.drain_downstream();
                let _ = reply.send(());
            },
            Command::TouchDown {
                device_id,
                x,
                y,
                reply,
            } => {
                self.drain_upstream();
                self.host.touch_down(device_id, x, y);
                self.drain_downstream();
                let _ = reply.send(());
            },
            Command::TouchMove {
                device_id,
                x,
                y,
                reply,
            } => {
                self.drain_upstream();
                self.host.touch_move(device_id, x, y);
                self.drain_downstream();
                let _ = reply.send(());
            },
            Command::TouchUp { device_id, reply } => {
                self.drain_upstream();
                self.host.touch_up(device_id);
                self.drain_downstream();
                let _ = reply.send(());
            },
            Command::Stop { reply } => {
                self.running = false;
                let _ = reply.send(());
            },
        }
    }

    fn run_loop(&mut self, queue: &Arc<Mutex<VecDeque<Command>>>, wake_rx: &mut UnixStream) {
        let mut wake_buf = [0u8; 64];
        while self.running {
            // Drain any pending wake bytes.
            loop {
                match wake_rx.read(&mut wake_buf) {
                    Ok(0) => break,
                    Ok(_) => continue,
                    Err(err) if err.kind() == ErrorKind::WouldBlock => break,
                    Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }

            // Process all queued WLCS commands.
            loop {
                let next = {
                    let mut guard = queue.lock().expect("WLCS command queue poisoned");
                    guard.pop_front()
                };
                let Some(cmd) = next else {
                    break;
                };
                self.handle_command(cmd);
                if !self.running {
                    return;
                }
            }

            // Pump all in-process components before blocking on `poll`.
            self.pump_once();

            let (server_display_fd, server_loop_fd) = self.server.poll_fds();
            let mut poll_fds = [
                PollFd::new(wake_rx.as_fd(), PollFlags::POLLIN),
                PollFd::new(server_display_fd, PollFlags::POLLIN),
                PollFd::new(server_loop_fd, PollFlags::POLLIN),
                PollFd::new(self.client.event_loop_fd(), PollFlags::POLLIN),
                PollFd::new(self.host.poll_fd(), PollFlags::POLLIN),
            ];
            let _ = poll(&mut poll_fds, PollTimeout::from(5u16));
        }
    }
}

struct RunningServer {
    sender: CommandSender,
    join: JoinHandle<()>,
}

/// Top-level WLCS server handle supporting repeated `start()` / `stop()`
/// lifecycles across GoogleTest fixtures.
pub struct WlcsServer {
    running: Option<RunningServer>,
    next_touch_id: AtomicU32,
}

impl WlcsServer {
    pub fn new() -> Self {
        Self {
            running: None,
            next_touch_id: AtomicU32::new(1),
        }
    }

    pub fn start(&mut self) {
        if self.running.is_some() {
            self.stop();
        }
        let (wake_tx, mut wake_rx) =
            UnixStream::pair().expect("Failed to create WLCS wake UnixStream pair.");
        wake_tx
            .set_nonblocking(true)
            .expect("Failed to set WLCS wake_tx nonblocking.");
        wake_rx
            .set_nonblocking(true)
            .expect("Failed to set WLCS wake_rx nonblocking.");

        let queue = Arc::new(Mutex::new(VecDeque::new()));
        let sender = CommandSender {
            queue: Arc::clone(&queue),
            wake_tx: Arc::new(Mutex::new(wake_tx)),
        };

        let (started_tx, started_rx) = mpsc::sync_channel::<()>(1);
        let thread_queue = Arc::clone(&queue);
        let join = thread::Builder::new()
            .name("wprs-wlcs-runtime".to_string())
            .spawn(move || {
                let mut runtime = WlcsRuntime::start();
                let _ = started_tx.send(());
                runtime.run_loop(&thread_queue, &mut wake_rx);
            })
            .expect("Failed to spawn wprs-wlcs-runtime thread.");

        started_rx
            .recv()
            .expect("wprs-wlcs-runtime thread exited before completing startup.");
        self.running = Some(RunningServer { sender, join });
    }

    pub fn stop(&mut self) {
        if let Some(running) = self.running.take() {
            running.sender.call(|reply| Command::Stop { reply });
            if let Err(err) = running.join.join() {
                warn!(?err, "wprs-wlcs-runtime thread panicked during shutdown.");
            }
        }
    }

    pub fn create_client_socket(&self) -> Option<RawFd> {
        let running = self.running.as_ref()?;
        let (server_stream, client_stream) = UnixStream::pair().ok()?;
        let key = ClientSocketKey::from_fd(client_stream.as_fd())?;
        running.sender.call(|reply| Command::NewClient {
            key,
            stream: server_stream,
            reply,
        });
        Some(client_stream.into_raw_fd())
    }

    pub fn position_window_absolute(
        &self,
        key: ClientSocketKey,
        surface_proto_id: u32,
        x: i32,
        y: i32,
    ) {
        let Some(running) = self.running.as_ref() else {
            return;
        };
        running.sender.call(|reply| Command::PositionWindow {
            key,
            surface_proto_id,
            x,
            y,
            reply,
        });
    }

    pub fn create_pointer(&self) -> Option<PointerHandle> {
        let running = self.running.as_ref()?;
        Some(PointerHandle {
            sender: running.sender.clone(),
        })
    }

    pub fn create_touch(&self) -> Option<TouchHandle> {
        let running = self.running.as_ref()?;
        let device_id = self.next_touch_id.fetch_add(1, Ordering::Relaxed);
        Some(TouchHandle {
            device_id,
            sender: running.sender.clone(),
        })
    }
}

pub struct PointerHandle {
    sender: CommandSender,
}

impl PointerHandle {
    pub fn move_absolute(&mut self, x: f64, y: f64) {
        self.sender
            .call(|reply| Command::PointerMoveAbsolute { x, y, reply });
    }

    pub fn move_relative(&mut self, dx: f64, dy: f64) {
        self.sender
            .call(|reply| Command::PointerMoveRelative { dx, dy, reply });
    }

    pub fn button_down(&mut self, button: i32) {
        let Ok(button) = u32::try_from(button) else {
            return;
        };
        self.sender
            .call(|reply| Command::PointerButtonDown { button, reply });
    }

    pub fn button_up(&mut self, button: i32) {
        let Ok(button) = u32::try_from(button) else {
            return;
        };
        self.sender
            .call(|reply| Command::PointerButtonUp { button, reply });
    }

    pub fn destroy(self) {}
}

pub struct TouchHandle {
    device_id: u32,
    sender: CommandSender,
}

impl TouchHandle {
    pub fn touch_down(&mut self, x: f64, y: f64) {
        let device_id = self.device_id;
        self.sender.call(|reply| Command::TouchDown {
            device_id,
            x,
            y,
            reply,
        });
    }

    pub fn touch_move(&mut self, x: f64, y: f64) {
        let device_id = self.device_id;
        self.sender.call(|reply| Command::TouchMove {
            device_id,
            x,
            y,
            reply,
        });
    }

    pub fn touch_up(&mut self) {
        let device_id = self.device_id;
        self.sender
            .call(|reply| Command::TouchUp { device_id, reply });
    }

    pub fn destroy(self) {}
}
