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
use std::io::Write;
use std::path::PathBuf;
use std::process;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Instant;

use nix::sys::eventfd::EfdFlags;
use nix::sys::eventfd::EventFd;

use super::*;
use crate::codec::pcm_i16_to_s16le_bytes;
use crate::codec::s16le_bytes_to_pcm_i16;
use crate::protocol::FRAME_SAMPLES_PER_CH;
use crate::protocol::FRAME_SAMPLES_PER_CH_10MS;
use crate::protocol::read_frame;
use crate::protocol::read_header;
use crate::protocol::write_frame;
use crate::protocol::write_header;

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_socket(label: &str) -> (PathBuf, PathBuf) {
    let dir = env::temp_dir().join(format!(
        "af-srv-{label}-{}-{}",
        process::id(),
        TEST_SEQ.fetch_add(1, Ordering::Relaxed),
    ));
    fs::create_dir_all(&dir).unwrap();
    let sock = dir.join("audiofwdd.sock");
    (dir, sock)
}

struct MockEncoder {
    frame_samples: usize,
}

impl AudioEncoder for MockEncoder {
    fn frame_samples(&self) -> usize {
        self.frame_samples
    }

    fn encode_frame(&mut self, pcm: &[i16], out: &mut Vec<u8>) -> Result<()> {
        assert_eq!(pcm.len(), self.frame_samples);
        out.clear();
        out.extend_from_slice(&pcm[0].to_be_bytes());
        Ok(())
    }

    fn reset(&mut self) -> Result<()> {
        Ok(())
    }
}

struct MockEncoderFactory {
    last_params: Arc<Mutex<Option<(u16, bool, FrameDuration)>>>,
}

impl AudioEncoderFactory for MockEncoderFactory {
    type Encoder = MockEncoder;

    fn create_encoder(
        &self,
        bitrate_kbps: u16,
        dtx_enabled: bool,
        frame_duration: FrameDuration,
    ) -> Result<Self::Encoder> {
        *self.last_params.lock().unwrap() = Some((bitrate_kbps, dtx_enabled, frame_duration));
        Ok(MockEncoder {
            frame_samples: frame_duration.stereo_samples(),
        })
    }
}

struct PipeCapture {
    rx: UnixStream,
    buf: Vec<u8>,
    filled: usize,
    active_count: Arc<AtomicUsize>,
}

impl AudioCapture for PipeCapture {
    fn poll_fd(&self) -> BorrowedFd<'_> {
        self.rx.as_fd()
    }

    fn try_read_frame(&mut self, out: &mut [i16]) -> io::Result<CaptureRead> {
        loop {
            match self.rx.read(&mut self.buf[self.filled..]) {
                Ok(0) => return Ok(CaptureRead::Eof),
                Ok(n) => {
                    self.filled += n;
                    if self.filled == self.buf.len() {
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
    writers: Arc<Mutex<Vec<(UnixStream, FrameDuration)>>>,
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
        let mut guard = self.writers.lock().unwrap();
        let (writer, duration) = guard.last_mut().expect("active capture writer");
        let pcm = vec![sample_val; duration.stereo_samples()];
        let mut raw = vec![0u8; duration.stereo_pcm_bytes()];
        pcm_i16_to_s16le_bytes(&pcm, &mut raw);
        writer.write_all(&raw).unwrap();
    }
}

impl AudioCaptureFactory for PipeCaptureFactory {
    type Capture = PipeCapture;

    fn open_capture(&self, frame_duration: FrameDuration) -> Result<Self::Capture> {
        let (rx, tx) = UnixStream::pair()?;
        rx.set_nonblocking(true)?;
        self.opens.fetch_add(1, Ordering::SeqCst);
        self.active_count.fetch_add(1, Ordering::SeqCst);
        self.writers.lock().unwrap().push((tx, frame_duration));
        Ok(PipeCapture {
            rx,
            buf: vec![0u8; frame_duration.stereo_pcm_bytes()],
            filled: 0,
            active_count: Arc::clone(&self.active_count),
        })
    }
}

#[test]
fn negotiate_session_params_resolves_defaults_and_10ms_flag() {
    let cfg = ServerConfig::default();
    assert_eq!(
        negotiate_session_params(&cfg, None, None, 0).unwrap(),
        NegotiatedSession {
            bitrate_kbps: 128,
            dtx_enabled: true,
            frame_duration: FrameDuration::Ms20,
        },
    );
    assert_eq!(
        negotiate_session_params(&cfg, Some(256), Some(false), HELLO_FLAG_FRAME_10MS).unwrap(),
        NegotiatedSession {
            bitrate_kbps: 256,
            dtx_enabled: false,
            frame_duration: FrameDuration::Ms10,
        },
    );
    assert!(negotiate_session_params(&cfg, Some(8), None, 0).is_err());
    assert!(negotiate_session_params(&cfg, Some(512), None, 0).is_err());
}

#[cfg_attr(miri, ignore)]
#[test]
fn server_lazy_capture_probe_safety_async_handshake_and_displacement() {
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
            srv_shut.as_fd(),
        )
        .unwrap();
    });

    // 0% idle: no capture opened before any client connects.
    thread::sleep(Duration::from_millis(30));
    assert_eq!(cap_factory.opens.load(Ordering::SeqCst), 0);
    assert_eq!(cap_factory.active_count.load(Ordering::SeqCst), 0);

    // Client 1 attaches with custom bitrate, DTX=false, and 10 ms framing.
    let mut c1 = UnixStream::connect(&sock_path).unwrap();
    c1.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    write_header(&mut c1).unwrap();
    write_frame(
        &mut c1,
        &Frame::ClientHello {
            requested_bitrate_kbps: Some(192),
            requested_dtx: Some(false),
            flags: HELLO_FLAG_FRAME_10MS,
        },
    )
    .unwrap();
    read_header(&mut c1).unwrap();
    assert_eq!(
        read_frame(&mut c1).unwrap(),
        Frame::ServerHello {
            sample_rate: SAMPLE_RATE,
            channels: STEREO_CHANNELS,
            frame_samples: FRAME_SAMPLES_PER_CH_10MS as u16,
            bitrate_bps: 192_000,
            dtx_enabled: false,
            flags: HELLO_FLAG_FRAME_10MS,
        },
    );
    // Initial ClockSync anchor arrives right behind ServerHello.
    assert!(matches!(
        read_frame(&mut c1).unwrap(),
        Frame::ClockSync {
            stream_id: STREAM_PLAYBACK,
            timestamp_samples: 0,
            ..
        }
    ));
    assert_eq!(cap_factory.opens.load(Ordering::SeqCst), 1);
    assert_eq!(cap_factory.active_count.load(Ordering::SeqCst), 1);

    // Security/correctness regression (35.5.A §6.2):
    // 1. A connect+drop liveness probe (like `bind_unix_socket()`) MUST NOT displace client 1.
    // 2. A slowloris client holding open a socket without sending bytes MUST NOT stall or displace client 1!
    let probe = UnixStream::connect(&sock_path).unwrap();
    drop(probe);
    let _slowloris = UnixStream::connect(&sock_path).unwrap();
    let mut bad_magic = UnixStream::connect(&sock_path).unwrap();
    bad_magic.write_all(b"NOTAUDIO!").unwrap();

    // Client 1 stays healthy and responsive immediately while slowloris is parked!
    write_frame(&mut c1, &Frame::Ping).unwrap();
    assert_eq!(read_frame(&mut c1).unwrap(), Frame::Pong);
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
    assert_eq!(cap_factory.opens.load(Ordering::SeqCst), 1);

    // Validated Client 2 connects -> displaces client 1 cleanly!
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
    assert!(matches!(
        read_frame(&mut c2).unwrap(),
        Frame::ClockSync {
            stream_id: STREAM_PLAYBACK,
            ..
        }
    ));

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
