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
use std::fs;
use std::path::PathBuf;
use std::process;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::thread;

use nix::sys::eventfd::EfdFlags;
use nix::sys::eventfd::EventFd;

use super::*;
use crate::codec::pcm_i16_to_s16le_bytes;
use crate::codec::s16le_bytes_to_pcm_i16;
use crate::protocol::FRAME_PCM_BYTES;
use crate::protocol::read_frame;
use crate::protocol::read_header;
use crate::protocol::write_frame;
use crate::protocol::write_header;

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_socket(label: &str) -> (PathBuf, PathBuf) {
    let dir = env::temp_dir().join(format!(
        "audiofwd-server-test-{label}-{}-{}",
        process::id(),
        TEST_SEQ.fetch_add(1, Ordering::Relaxed),
    ));
    fs::create_dir_all(&dir).unwrap();
    let sock = dir.join("audiofwdd.sock");
    (dir, sock)
}

struct MockEncoder;

impl AudioEncoder for MockEncoder {
    fn layout(&self) -> ChannelLayout {
        ChannelLayout::Stereo
    }

    fn encode_frame(&mut self, pcm: &[i16]) -> Result<Vec<u8>> {
        assert_eq!(pcm.len(), FRAME_SAMPLES_INTERLEAVED);
        // Pack first sample so tests can verify payload identity without FFI.
        Ok(pcm[0].to_be_bytes().to_vec())
    }

    fn reset(&mut self) -> Result<()> {
        Ok(())
    }
}

struct MockEncoderFactory {
    last_params: Arc<Mutex<Option<(u16, bool)>>>,
}

impl AudioEncoderFactory for MockEncoderFactory {
    type Encoder = MockEncoder;

    fn create_encoder(&self, bitrate_kbps: u16, dtx_enabled: bool) -> Result<Self::Encoder> {
        *self.last_params.lock().unwrap() = Some((bitrate_kbps, dtx_enabled));
        Ok(MockEncoder)
    }
}

struct PipeCapture {
    rx: UnixStream,
    buf: [u8; FRAME_PCM_BYTES],
    filled: usize,
    active_count: Arc<AtomicUsize>,
}

impl AudioCapture for PipeCapture {
    fn layout(&self) -> ChannelLayout {
        ChannelLayout::Stereo
    }

    fn poll_fd(&self) -> BorrowedFd<'_> {
        self.rx.as_fd()
    }

    fn try_read_frame(&mut self, out: &mut [i16]) -> io::Result<CaptureRead> {
        assert_eq!(out.len(), FRAME_SAMPLES_INTERLEAVED);
        loop {
            match self.rx.read(&mut self.buf[self.filled..]) {
                Ok(0) => return Ok(CaptureRead::Eof),
                Ok(n) => {
                    self.filled += n;
                    if self.filled == FRAME_PCM_BYTES {
                        s16le_bytes_to_pcm_i16(&self.buf, out);
                        self.filled = 0;
                        return Ok(CaptureRead::Frame);
                    }
                },
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                    return Ok(CaptureRead::WouldBlock);
                },
                Err(err) => return Err(err),
            }
        }
    }
}

impl Drop for PipeCapture {
    fn drop(&mut self) {
        self.active_count.fetch_sub(1, Ordering::SeqCst);
    }
}

struct PipeCaptureFactory {
    opens: Arc<AtomicUsize>,
    active_count: Arc<AtomicUsize>,
    writers: Arc<Mutex<Vec<UnixStream>>>,
}

impl PipeCaptureFactory {
    fn new() -> Self {
        Self {
            opens: Arc::new(AtomicUsize::new(0)),
            active_count: Arc::new(AtomicUsize::new(0)),
            writers: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn push_frame(&self, sample_val: i16) {
        let pcm = [sample_val; FRAME_SAMPLES_INTERLEAVED];
        let mut raw = [0u8; FRAME_PCM_BYTES];
        pcm_i16_to_s16le_bytes(&pcm, &mut raw);
        let mut guard = self.writers.lock().unwrap();
        let writer = guard.last_mut().expect("active capture writer");
        writer.write_all(&raw).unwrap();
    }
}

impl AudioCaptureFactory for PipeCaptureFactory {
    type Capture = PipeCapture;

    fn open_capture(&self) -> Result<Self::Capture> {
        let (rx, tx) = UnixStream::pair()?;
        rx.set_nonblocking(true)?;
        self.opens.fetch_add(1, Ordering::SeqCst);
        self.active_count.fetch_add(1, Ordering::SeqCst);
        self.writers.lock().unwrap().push(tx);
        Ok(PipeCapture {
            rx,
            buf: [0u8; FRAME_PCM_BYTES],
            filled: 0,
            active_count: Arc::clone(&self.active_count),
        })
    }
}

struct MockMonoDecoder;

impl AudioDecoder for MockMonoDecoder {
    fn layout(&self) -> ChannelLayout {
        ChannelLayout::Mono
    }

    fn decode_packet(&mut self, packet: &[u8], out: &mut [i16]) -> Result<()> {
        assert_eq!(out.len(), ChannelLayout::Mono.frame_samples());
        let val = i16::from_be_bytes([packet[0], packet[1]]);
        out.fill(val);
        Ok(())
    }

    fn decode_fec(&mut self, next_packet: &[u8], out: &mut [i16]) -> Result<()> {
        self.decode_packet(next_packet, out)
    }

    fn decode_plc(&mut self, out: &mut [i16]) -> Result<()> {
        assert_eq!(out.len(), ChannelLayout::Mono.frame_samples());
        out.fill(0);
        Ok(())
    }

    fn reset(&mut self) -> Result<()> {
        Ok(())
    }
}

#[derive(Default)]
struct MockMicPlaybackState {
    active: bool,
    frames: Vec<i16>,
    pauses: usize,
}

#[derive(Clone, Default)]
struct MockMicPlayback {
    state: Arc<Mutex<MockMicPlaybackState>>,
}

impl AudioPlayback for MockMicPlayback {
    fn layout(&self) -> ChannelLayout {
        ChannelLayout::Mono
    }

    fn write_frame(&mut self, pcm: &[i16]) -> Result<()> {
        assert_eq!(pcm.len(), ChannelLayout::Mono.frame_samples());
        let mut guard = self.state.lock().unwrap();
        guard.active = true;
        guard.frames.push(pcm[0]);
        Ok(())
    }

    fn pause_idle(&mut self) -> Result<()> {
        let mut guard = self.state.lock().unwrap();
        if guard.active {
            guard.active = false;
            guard.pauses += 1;
        }
        Ok(())
    }

    fn is_active(&self) -> bool {
        self.state.lock().unwrap().active
    }
}

struct MockMicOutputFactory {
    opens: Arc<AtomicUsize>,
    fail_open: Arc<AtomicBool>,
    playback: MockMicPlayback,
}

impl MockMicOutputFactory {
    fn new() -> Self {
        Self {
            opens: Arc::new(AtomicUsize::new(0)),
            fail_open: Arc::new(AtomicBool::new(false)),
            playback: MockMicPlayback::default(),
        }
    }
}

impl MicOutputFactory for MockMicOutputFactory {
    type Decoder = MockMonoDecoder;
    type Playback = MockMicPlayback;

    fn open_mic_output(&self) -> Result<(Self::Decoder, Self::Playback)> {
        self.opens.fetch_add(1, Ordering::SeqCst);
        if self.fail_open.load(Ordering::SeqCst) {
            bail!("simulated virtual mic setup failure");
        }
        Ok((MockMonoDecoder, self.playback.clone()))
    }
}

#[test]
fn negotiate_session_params_resolves_defaults_and_overrides() {
    let cfg = ServerConfig::default();
    assert_eq!(
        negotiate_session_params(&cfg, None, None).unwrap(),
        NegotiatedSession {
            bitrate_kbps: 128,
            dtx_enabled: true,
        },
    );
    assert_eq!(
        negotiate_session_params(&cfg, Some(256), Some(false)).unwrap(),
        NegotiatedSession {
            bitrate_kbps: 256,
            dtx_enabled: false,
        },
    );
    assert!(negotiate_session_params(&cfg, Some(8), None).is_err());
    assert!(negotiate_session_params(&cfg, Some(512), None).is_err());
}

#[test]
fn pulse_cli_mic_output_factory_validates_identifiers_and_collisions() {
    let factory = PulseCliMicOutputFactory::try_new(
        "audiofwd_mic",
        "audiofwd_mic",
        true,
        true,
        Some("audiofwd_sink".to_string()),
    )
    .unwrap();
    assert_eq!(factory.backing_sink_name(), "audiofwd_mic_sink");

    // Preferred default sink colliding with <source>_sink must fail loudly.
    assert!(
        PulseCliMicOutputFactory::try_new(
            "audiofwd",
            "audiofwd",
            true,
            true,
            Some("audiofwd_sink".to_string()),
        )
        .is_err()
    );
    assert!(PulseCliMicOutputFactory::try_new("bad name", "desc", true, true, None).is_err());
    assert!(PulseCliMicOutputFactory::try_new("good_mic", "bad desc", true, true, None).is_err());
}

#[cfg_attr(miri, ignore)]
#[test]
fn server_lazy_capture_displacement_and_ping_pong() {
    let (dir, sock_path) = temp_socket("displace");
    let listener = UnixListener::bind(&sock_path).unwrap();
    let shutdown = Arc::new(
        EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC).unwrap(),
    );
    let cap_factory = Arc::new(PipeCaptureFactory::new());
    let last_params = Arc::new(Mutex::new(None));
    let enc_factory = Arc::new(MockEncoderFactory {
        last_params: Arc::clone(&last_params),
    });

    let srv_cap = Arc::clone(&cap_factory);
    let srv_enc = Arc::clone(&enc_factory);
    let srv_shut = Arc::clone(&shutdown);
    let handle = thread::spawn(move || {
        run_server(
            listener,
            ServerConfig::default(),
            srv_cap.as_ref(),
            srv_enc.as_ref(),
            None::<&NoMicOutput>,
            srv_shut.as_fd(),
        )
        .unwrap();
    });

    // 0% idle: no capture opened before any client connects.
    thread::sleep(Duration::from_millis(30));
    assert_eq!(cap_factory.opens.load(Ordering::SeqCst), 0);
    assert_eq!(cap_factory.active_count.load(Ordering::SeqCst), 0);

    // Client 1 attaches with custom bitrate & DTX=false.
    let mut c1 = UnixStream::connect(&sock_path).unwrap();
    c1.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    write_header(&mut c1).unwrap();
    write_frame(
        &mut c1,
        &Frame::ClientHello {
            requested_bitrate_kbps: Some(192),
            requested_dtx: Some(false),
            flags: 0,
        },
    )
    .unwrap();
    read_header(&mut c1).unwrap();
    assert_eq!(
        read_frame(&mut c1).unwrap(),
        Frame::ServerHello {
            sample_rate: SAMPLE_RATE,
            channels: STEREO_CHANNELS,
            frame_samples: FRAME_SAMPLES_PER_CH as u16,
            bitrate_bps: 192_000,
            dtx_enabled: false,
            flags: 0,
        },
    );
    assert_eq!(cap_factory.opens.load(Ordering::SeqCst), 1);
    assert_eq!(cap_factory.active_count.load(Ordering::SeqCst), 1);

    // Ping/Pong roundtrip on client 1.
    write_frame(&mut c1, &Frame::Ping).unwrap();
    assert_eq!(read_frame(&mut c1).unwrap(), Frame::Pong);

    // Push a captured frame and confirm client 1 receives it.
    cap_factory.push_frame(1234);
    assert_eq!(
        read_frame(&mut c1).unwrap(),
        Frame::AudioPacket {
            stream_id: STREAM_PLAYBACK,
            seq: 0,
            timestamp_samples: 0,
            opus_data: 1234i16.to_be_bytes().to_vec(),
        },
    );

    // Client 2 connects -> must immediately displace client 1 cleanly!
    let mut c2 = UnixStream::connect(&sock_path).unwrap();
    c2.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    write_header(&mut c2).unwrap();
    write_frame(
        &mut c2,
        &Frame::ClientHello {
            requested_bitrate_kbps: Some(96),
            requested_dtx: Some(true),
            flags: 0,
        },
    )
    .unwrap();
    read_header(&mut c2).unwrap();
    assert_eq!(
        read_frame(&mut c2).unwrap(),
        Frame::ServerHello {
            sample_rate: SAMPLE_RATE,
            channels: STEREO_CHANNELS,
            frame_samples: FRAME_SAMPLES_PER_CH as u16,
            bitrate_bps: 96_000,
            dtx_enabled: true,
            flags: 0,
        },
    );

    // Client 1 must observe EOF (displaced).
    assert!(matches!(
        read_frame(&mut c1),
        Err(ProtocolError::UnexpectedEof)
    ));
    assert_eq!(cap_factory.opens.load(Ordering::SeqCst), 2);
    assert_eq!(cap_factory.active_count.load(Ordering::SeqCst), 1);

    // Push frame for client 2.
    cap_factory.push_frame(4321);
    assert_eq!(
        read_frame(&mut c2).unwrap(),
        Frame::AudioPacket {
            stream_id: STREAM_PLAYBACK,
            seq: 0,
            timestamp_samples: 0,
            opus_data: 4321i16.to_be_bytes().to_vec(),
        },
    );

    // Disconnect client 2 -> active capture must drop back to 0!
    drop(c2);
    let deadline = Instant::now() + Duration::from_secs(2);
    while cap_factory.active_count.load(Ordering::SeqCst) != 0 {
        assert!(
            Instant::now() < deadline,
            "capture was not dropped after detach"
        );
        thread::sleep(Duration::from_millis(10));
    }

    shutdown.write(1).unwrap();
    handle.join().unwrap();
    fs::remove_dir_all(&dir).unwrap();
}

#[cfg_attr(miri, ignore)]
#[test]
fn server_mic_lazy_setup_stream_playout_dtx_pause_and_unsolicited_ignore() {
    let (dir, sock_path) = temp_socket("mic-negotiation");
    let listener = UnixListener::bind(&sock_path).unwrap();
    let shutdown = Arc::new(
        EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC).unwrap(),
    );
    let cap_factory = Arc::new(PipeCaptureFactory::new());
    let enc_factory = Arc::new(MockEncoderFactory {
        last_params: Arc::new(Mutex::new(None)),
    });
    let mic_factory = Arc::new(MockMicOutputFactory::new());

    let srv_cap = Arc::clone(&cap_factory);
    let srv_enc = Arc::clone(&enc_factory);
    let srv_mic = Arc::clone(&mic_factory);
    let srv_shut = Arc::clone(&shutdown);
    let cfg = ServerConfig {
        mic_jitter: JitterConfig::try_new(2, 6, 2, 2).unwrap(),
        mic_idle_pause_frames: 2,
        ..ServerConfig::default()
    };
    let handle = thread::spawn(move || {
        run_server(
            listener,
            cfg,
            srv_cap.as_ref(),
            srv_enc.as_ref(),
            Some(srv_mic.as_ref()),
            srv_shut.as_fd(),
        )
        .unwrap();
    });

    // Startup must stay lazy: zero virtual mic setup before any client asks.
    thread::sleep(Duration::from_millis(30));
    assert_eq!(mic_factory.opens.load(Ordering::SeqCst), 0);

    // 1. Playback-only client (flags=0): virtual mic is NOT opened, and
    // unsolicited STREAM_MIC frames are ignored cleanly without disconnecting.
    let mut c_plain = UnixStream::connect(&sock_path).unwrap();
    c_plain
        .set_read_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    write_header(&mut c_plain).unwrap();
    write_frame(
        &mut c_plain,
        &Frame::ClientHello {
            requested_bitrate_kbps: None,
            requested_dtx: None,
            flags: 0,
        },
    )
    .unwrap();
    read_header(&mut c_plain).unwrap();
    assert!(matches!(
        read_frame(&mut c_plain).unwrap(),
        Frame::ServerHello { flags: 0, .. }
    ));
    assert_eq!(mic_factory.opens.load(Ordering::SeqCst), 0);

    write_frame(
        &mut c_plain,
        &Frame::AudioPacket {
            stream_id: STREAM_MIC,
            seq: 0,
            timestamp_samples: 0,
            opus_data: 777i16.to_be_bytes().to_vec(),
        },
    )
    .unwrap();
    write_frame(
        &mut c_plain,
        &Frame::Silence {
            stream_id: STREAM_MIC,
            seq: 1,
            timestamp_samples: 960,
        },
    )
    .unwrap();
    write_frame(&mut c_plain, &Frame::Ping).unwrap();
    assert_eq!(read_frame(&mut c_plain).unwrap(), Frame::Pong);
    assert!(mic_factory.playback.state.lock().unwrap().frames.is_empty());
    drop(c_plain);

    // 2. Client requesting HELLO_FLAG_MIC_ENABLED when factory fails -> server
    // declines mic gracefully (flags=0) and keeps playback alive!
    mic_factory.fail_open.store(true, Ordering::SeqCst);
    let mut c_fail = UnixStream::connect(&sock_path).unwrap();
    c_fail
        .set_read_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    write_header(&mut c_fail).unwrap();
    write_frame(
        &mut c_fail,
        &Frame::ClientHello {
            requested_bitrate_kbps: None,
            requested_dtx: None,
            flags: HELLO_FLAG_MIC_ENABLED,
        },
    )
    .unwrap();
    read_header(&mut c_fail).unwrap();
    assert!(matches!(
        read_frame(&mut c_fail).unwrap(),
        Frame::ServerHello { flags: 0, .. }
    ));
    assert_eq!(mic_factory.opens.load(Ordering::SeqCst), 1);
    write_frame(&mut c_fail, &Frame::Ping).unwrap();
    assert_eq!(read_frame(&mut c_fail).unwrap(), Frame::Pong);
    drop(c_fail);

    // 3. Client requesting HELLO_FLAG_MIC_ENABLED when factory succeeds ->
    // ServerHello confirms HELLO_FLAG_MIC_ENABLED, plays STREAM_MIC frames,
    // and pauses idle on STREAM_MIC Silence marker!
    mic_factory.fail_open.store(false, Ordering::SeqCst);
    let mut c_mic = UnixStream::connect(&sock_path).unwrap();
    c_mic
        .set_read_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    write_header(&mut c_mic).unwrap();
    write_frame(
        &mut c_mic,
        &Frame::ClientHello {
            requested_bitrate_kbps: None,
            requested_dtx: None,
            flags: HELLO_FLAG_MIC_ENABLED,
        },
    )
    .unwrap();
    read_header(&mut c_mic).unwrap();
    assert!(matches!(
        read_frame(&mut c_mic).unwrap(),
        Frame::ServerHello {
            flags: HELLO_FLAG_MIC_ENABLED,
            ..
        }
    ));
    assert_eq!(mic_factory.opens.load(Ordering::SeqCst), 2);

    for (seq, sample) in [(0u32, 111i16), (1, 222), (2, 333)] {
        write_frame(
            &mut c_mic,
            &Frame::AudioPacket {
                stream_id: STREAM_MIC,
                seq,
                timestamp_samples: u64::from(seq) * 960,
                opus_data: sample.to_be_bytes().to_vec(),
            },
        )
        .unwrap();
    }
    write_frame(
        &mut c_mic,
        &Frame::Silence {
            stream_id: STREAM_MIC,
            seq: 3,
            timestamp_samples: 3 * 960,
        },
    )
    .unwrap();

    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        {
            let guard = mic_factory.playback.state.lock().unwrap();
            if guard.pauses >= 1 && !guard.active {
                assert!(guard.frames.contains(&111));
                assert!(guard.frames.contains(&222));
                assert!(guard.frames.contains(&333));
                break;
            }
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for mic playout + idle pause"
        );
        thread::sleep(Duration::from_millis(10));
    }

    // 4. Resume mic audio on c_mic, then displace c_mic with a playback-only
    // client -> c_mic's active mic playback must pause immediately on displacement!
    for (seq, sample) in [(10u32, 444i16), (11, 555)] {
        write_frame(
            &mut c_mic,
            &Frame::AudioPacket {
                stream_id: STREAM_MIC,
                seq,
                timestamp_samples: u64::from(seq) * 960,
                opus_data: sample.to_be_bytes().to_vec(),
            },
        )
        .unwrap();
    }
    let deadline = Instant::now() + Duration::from_secs(3);
    while !mic_factory.playback.state.lock().unwrap().active {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for mic resume"
        );
        thread::sleep(Duration::from_millis(10));
    }

    let mut c_displace = UnixStream::connect(&sock_path).unwrap();
    c_displace
        .set_read_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    write_header(&mut c_displace).unwrap();
    write_frame(
        &mut c_displace,
        &Frame::ClientHello {
            requested_bitrate_kbps: None,
            requested_dtx: None,
            flags: 0,
        },
    )
    .unwrap();
    read_header(&mut c_displace).unwrap();
    assert!(matches!(
        read_frame(&mut c_displace).unwrap(),
        Frame::ServerHello { flags: 0, .. }
    ));
    let guard = mic_factory.playback.state.lock().unwrap();
    assert!(!guard.active);
    assert!(guard.pauses >= 2);
    drop(guard);

    drop(c_mic);
    drop(c_displace);
    shutdown.write(1).unwrap();
    handle.join().unwrap();
    fs::remove_dir_all(&dir).unwrap();
}

#[cfg_attr(miri, ignore)]
#[test]
fn server_allow_mic_false_declines_without_calling_factory() {
    let (dir, sock_path) = temp_socket("mic-disallowed");
    let listener = UnixListener::bind(&sock_path).unwrap();
    let shutdown = Arc::new(
        EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC).unwrap(),
    );
    let cap_factory = Arc::new(PipeCaptureFactory::new());
    let enc_factory = Arc::new(MockEncoderFactory {
        last_params: Arc::new(Mutex::new(None)),
    });
    let mic_factory = Arc::new(MockMicOutputFactory::new());

    let srv_cap = Arc::clone(&cap_factory);
    let srv_enc = Arc::clone(&enc_factory);
    let srv_mic = Arc::clone(&mic_factory);
    let srv_shut = Arc::clone(&shutdown);
    let cfg = ServerConfig {
        allow_mic: false,
        ..ServerConfig::default()
    };
    let handle = thread::spawn(move || {
        run_server(
            listener,
            cfg,
            srv_cap.as_ref(),
            srv_enc.as_ref(),
            Some(srv_mic.as_ref()),
            srv_shut.as_fd(),
        )
        .unwrap();
    });

    let mut cli = UnixStream::connect(&sock_path).unwrap();
    cli.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    write_header(&mut cli).unwrap();
    write_frame(
        &mut cli,
        &Frame::ClientHello {
            requested_bitrate_kbps: None,
            requested_dtx: None,
            flags: HELLO_FLAG_MIC_ENABLED,
        },
    )
    .unwrap();
    read_header(&mut cli).unwrap();
    assert!(matches!(
        read_frame(&mut cli).unwrap(),
        Frame::ServerHello { flags: 0, .. }
    ));
    assert_eq!(mic_factory.opens.load(Ordering::SeqCst), 0);

    // Playback continues working even if unsolicited STREAM_MIC arrives.
    write_frame(
        &mut cli,
        &Frame::AudioPacket {
            stream_id: STREAM_MIC,
            seq: 0,
            timestamp_samples: 0,
            opus_data: vec![1, 2],
        },
    )
    .unwrap();
    cap_factory.push_frame(999);
    assert_eq!(
        read_frame(&mut cli).unwrap(),
        Frame::AudioPacket {
            stream_id: STREAM_PLAYBACK,
            seq: 0,
            timestamp_samples: 0,
            opus_data: 999i16.to_be_bytes().to_vec(),
        },
    );

    drop(cli);
    shutdown.write(1).unwrap();
    handle.join().unwrap();
    fs::remove_dir_all(&dir).unwrap();
}
