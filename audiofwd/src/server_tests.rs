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
    fn encode_frame(&mut self, pcm: &[i16; FRAME_SAMPLES_INTERLEAVED]) -> Result<Vec<u8>> {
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
    fn poll_fd(&self) -> BorrowedFd<'_> {
        self.rx.as_fd()
    }

    fn try_read_frame(
        &mut self,
        out: &mut [i16; FRAME_SAMPLES_INTERLEAVED],
    ) -> io::Result<CaptureRead> {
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
