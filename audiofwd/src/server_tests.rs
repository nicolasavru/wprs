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
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Instant;

use super::*;
use crate::codec::pcm_i16_to_s16le_bytes;
use crate::codec::s16le_bytes_to_pcm_i16;
use crate::protocol::FRAME_SAMPLES_PER_CH;
use crate::protocol::FRAME_SAMPLES_PER_CH_10MS;
use crate::protocol::read_frame;
use crate::protocol::read_header;
use crate::protocol::write_frame;
use crate::protocol::write_header;
use crate::systemd::WakeupFd;

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_socket(label: &str) -> (PathBuf, PathBuf) {
    #[cfg(target_os = "macos")]
    let base = PathBuf::from("/tmp");
    #[cfg(not(target_os = "macos"))]
    let base = env::temp_dir();
    let dir = base.join(format!(
        "af-srv-{label}-{}-{}",
        process::id(),
        TEST_SEQ.fetch_add(1, Ordering::Relaxed),
    ));
    fs::create_dir_all(&dir).unwrap();
    let sock = dir.join("audiofwdd.sock");
    (dir, sock)
}

struct MockEncoder {
    layout: ChannelLayout,
    frame_samples: usize,
    in_dtx: bool,
}

impl AudioEncoder for MockEncoder {
    fn layout(&self) -> ChannelLayout {
        self.layout
    }

    fn frame_samples(&self) -> usize {
        self.frame_samples
    }

    fn encode_frame(&mut self, pcm: &[i16], out: &mut Vec<u8>) -> Result<()> {
        assert_eq!(pcm.len(), self.frame_samples);
        out.clear();
        if self.in_dtx {
            out.push(0xFC); // 1-byte TOC DTX packet
        } else {
            out.extend_from_slice(&pcm[0].to_be_bytes());
        }
        Ok(())
    }

    fn is_in_dtx(&mut self) -> bool {
        self.in_dtx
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
            layout: ChannelLayout::Stereo,
            frame_samples: frame_duration.stereo_samples(),
            in_dtx: false,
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
    fn layout(&self) -> ChannelLayout {
        ChannelLayout::Stereo
    }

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
            writers: Arc::default(),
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

struct MockMonoDecoder;

impl AudioDecoder for MockMonoDecoder {
    fn layout(&self) -> ChannelLayout {
        ChannelLayout::Mono
    }

    fn decode_packet(&mut self, packet: &[u8], out: &mut [i16]) -> Result<()> {
        let val = i16::from_be_bytes([packet[0], packet[1]]);
        out.fill(val);
        Ok(())
    }

    fn decode_fec(&mut self, next_packet: &[u8], out: &mut [i16]) -> Result<()> {
        let val = i16::from_be_bytes([next_packet[0], next_packet[1]]);
        out.fill(val);
        Ok(())
    }

    fn decode_plc(&mut self, out: &mut [i16]) -> Result<()> {
        out.fill(0);
        Ok(())
    }

    fn reset(&mut self) -> Result<()> {
        Ok(())
    }
}

#[derive(Clone, Default)]
struct MockMonoPlayback {
    samples: Arc<Mutex<Vec<i16>>>,
    active: Arc<AtomicBool>,
    pauses: Arc<AtomicUsize>,
}

impl AudioPlayback for MockMonoPlayback {
    fn layout(&self) -> ChannelLayout {
        ChannelLayout::Mono
    }

    fn write_frame(&mut self, pcm: &[i16]) -> Result<()> {
        self.active.store(true, Ordering::SeqCst);
        self.samples.lock().unwrap().push(*pcm.last().unwrap());
        Ok(())
    }

    fn pause_idle(&mut self) -> Result<()> {
        if self.active.swap(false, Ordering::SeqCst) {
            self.pauses.fetch_add(1, Ordering::SeqCst);
        }
        Ok(())
    }

    fn is_active(&self) -> bool {
        self.active.load(Ordering::SeqCst)
    }
}

struct MockMicOutputFactory {
    opens: Arc<AtomicUsize>,
    fail_open: Arc<AtomicBool>,
    playback: MockMonoPlayback,
}

impl MockMicOutputFactory {
    fn new() -> Self {
        Self {
            opens: Arc::new(AtomicUsize::new(0)),
            fail_open: Arc::new(AtomicBool::new(false)),
            playback: MockMonoPlayback::default(),
        }
    }
}

impl MicOutputFactory for MockMicOutputFactory {
    type Decoder = MockMonoDecoder;
    type Playback = MockMonoPlayback;

    fn open_mic_output(
        &self,
        _frame_duration: FrameDuration,
    ) -> Result<(Self::Decoder, Self::Playback)> {
        self.opens.fetch_add(1, Ordering::SeqCst);
        if self.fail_open.load(Ordering::SeqCst) {
            bail!("virtual mic unavailable");
        }
        Ok((MockMonoDecoder, self.playback.clone()))
    }
}

#[test]
fn negotiate_session_params_resolves_defaults_10ms_and_mic_flags() {
    let cfg = ServerConfig::default();
    assert_eq!(
        negotiate_session_params(&cfg, None, None, 0).unwrap(),
        NegotiatedSession {
            bitrate_kbps: 128,
            dtx_enabled: true,
            frame_duration: FrameDuration::Ms20,
            mic_enabled: false,
        },
    );
    assert_eq!(
        negotiate_session_params(
            &cfg,
            Some(256),
            Some(false),
            HELLO_FLAG_FRAME_10MS | HELLO_FLAG_MIC_ENABLED,
        )
        .unwrap(),
        NegotiatedSession {
            bitrate_kbps: 256,
            dtx_enabled: false,
            frame_duration: FrameDuration::Ms10,
            mic_enabled: true,
        },
    );

    let no_mic_cfg = ServerConfig {
        allow_mic: false,
        ..ServerConfig::default()
    };
    assert!(
        !negotiate_session_params(&no_mic_cfg, None, None, HELLO_FLAG_MIC_ENABLED)
            .unwrap()
            .mic_enabled
    );
    assert!(negotiate_session_params(&cfg, Some(8), None, 0).is_err());
    assert!(negotiate_session_params(&cfg, Some(512), None, 0).is_err());
}

#[test]
fn capture_sender_converts_libopus_in_dtx_toc_packets_into_silence_markers() {
    let now = BootTime::from_duration(Duration::from_secs(10));
    let mut sender = CaptureSender::new(
        STREAM_MIC,
        FrameDuration::Ms20,
        MockEncoder {
            layout: ChannelLayout::Mono,
            frame_samples: 960,
            in_dtx: true,
        },
        DtxConfig {
            keepalive_interval_frames: 3,
            ..DtxConfig::mic_default()
        },
        false,
        now,
    );
    let mut q = WriteQueue::default();
    let speech_above_peak = vec![2000i16; 960];

    let mut wire = Vec::new();

    // Encoder reports `is_in_dtx() == true` with 1-byte TOC -> emits Silence,
    // then suppresses 2 frames, then emits keepalive Silence.
    assert!(
        sender
            .handle_captured_pcm(&speech_above_peak, &mut q, 6)
            .unwrap()
    );
    q.flush_to(&mut wire).unwrap();
    assert!(
        !sender
            .handle_captured_pcm(&speech_above_peak, &mut q, 6)
            .unwrap()
    );
    assert!(
        !sender
            .handle_captured_pcm(&speech_above_peak, &mut q, 6)
            .unwrap()
    );
    assert!(
        sender
            .handle_captured_pcm(&speech_above_peak, &mut q, 6)
            .unwrap()
    );
    q.flush_to(&mut wire).unwrap();

    // Active speech resumes -> exits DTX silence and emits AudioPacket.
    sender.encoder.in_dtx = false;
    assert!(
        sender
            .handle_captured_pcm(&speech_above_peak, &mut q, 6)
            .unwrap()
    );
    q.flush_to(&mut wire).unwrap();

    let mut dec = FrameDecoder::new();
    dec.push_bytes(&wire).unwrap();
    assert!(matches!(
        dec.next_frame().unwrap(),
        Some(Frame::Silence {
            stream_id: STREAM_MIC,
            seq: 0,
            ..
        })
    ));
    assert!(matches!(
        dec.next_frame().unwrap(),
        Some(Frame::Silence {
            stream_id: STREAM_MIC,
            seq: 3,
            ..
        })
    ));
    assert!(matches!(
        dec.next_frame().unwrap(),
        Some(Frame::AudioPacket {
            stream_id: STREAM_MIC,
            seq: 4,
            ..
        })
    ));
    assert_eq!(dec.next_frame().unwrap(), None);
}

#[cfg_attr(miri, ignore)]
#[test]
fn server_lazy_capture_probe_safety_async_handshake_displacement_and_mic_negotiation() {
    let (dir, sock_path) = temp_socket("displace-mic");
    let listener = UnixListener::bind(&sock_path).unwrap();
    let shutdown = Arc::new(WakeupFd::new().unwrap());
    let cap_factory = Arc::new(PipeCaptureFactory::new());
    let last_params = Arc::new(Mutex::new(None));
    let enc_factory = Arc::new(MockEncoderFactory {
        last_params: Arc::clone(&last_params),
    });
    let mic_factory = Arc::new(MockMicOutputFactory::new());

    let srv_cap = Arc::clone(&cap_factory);
    let srv_enc = Arc::clone(&enc_factory);
    let srv_mic = Arc::clone(&mic_factory);
    let srv_shut = Arc::clone(&shutdown);
    let srv_cfg = ServerConfig {
        mic_jitter: JitterConfig::try_new(1, 6, 1, 3).unwrap(),
        ..ServerConfig::default()
    };
    let handle = thread::spawn(move || {
        run_server(
            listener,
            srv_cfg,
            srv_cap.as_ref(),
            srv_enc.as_ref(),
            Some(srv_mic.as_ref()),
            srv_shut.as_fd(),
        )
        .unwrap();
    });

    // 0% idle: no capture or virtual mic opened before any client connects.
    thread::sleep(Duration::from_millis(30));
    assert_eq!(cap_factory.opens.load(Ordering::SeqCst), 0);
    assert_eq!(mic_factory.opens.load(Ordering::SeqCst), 0);

    // Client 1 attaches with 10 ms framing and mic DISABLED -> virtual mic stays untouched!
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
    assert!(matches!(
        read_frame(&mut c1).unwrap(),
        Frame::ClockSync {
            stream_id: STREAM_PLAYBACK,
            timestamp_samples: 0,
            ..
        }
    ));
    assert_eq!(mic_factory.opens.load(Ordering::SeqCst), 0);

    // Unsolicited STREAM_MIC frames when mic is disabled must be ignored cleanly.
    write_frame(
        &mut c1,
        &Frame::AudioPacket {
            stream_id: STREAM_MIC,
            seq: 0,
            timestamp_samples: 0,
            opus_data: 777i16.to_be_bytes().to_vec(),
        },
    )
    .unwrap();

    // Probe + slowloris + bad magic MUST NOT disrupt client 1!
    let probe = UnixStream::connect(&sock_path).unwrap();
    drop(probe);
    let _slowloris = UnixStream::connect(&sock_path).unwrap();
    let mut bad_magic = UnixStream::connect(&sock_path).unwrap();
    bad_magic.write_all(b"NOTAUDIO!").unwrap();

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
    assert!(mic_factory.playback.samples.lock().unwrap().is_empty());

    // Client 2 opts into mic -> lazily opens virtual mic and plays STREAM_MIC!
    let mut c2 = UnixStream::connect(&sock_path).unwrap();
    c2.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    write_header(&mut c2).unwrap();
    write_frame(
        &mut c2,
        &Frame::ClientHello {
            requested_bitrate_kbps: Some(96),
            requested_dtx: Some(true),
            flags: HELLO_FLAG_MIC_ENABLED,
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
            flags: HELLO_FLAG_MIC_ENABLED,
        },
    );
    assert!(matches!(
        read_frame(&mut c2).unwrap(),
        Frame::ClockSync {
            stream_id: STREAM_PLAYBACK,
            ..
        }
    ));
    assert!(matches!(
        read_frame(&mut c1),
        Err(ProtocolError::UnexpectedEof)
    ));
    assert_eq!(mic_factory.opens.load(Ordering::SeqCst), 1);

    write_frame(
        &mut c2,
        &Frame::AudioPacket {
            stream_id: STREAM_MIC,
            seq: 0,
            timestamp_samples: 0,
            opus_data: 2222i16.to_be_bytes().to_vec(),
        },
    )
    .unwrap();
    let deadline = Instant::now() + Duration::from_secs(2);
    while !mic_factory.playback.samples.lock().unwrap().contains(&2222) {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for mic playout"
        );
        thread::sleep(Duration::from_millis(10));
    }

    // Disconnect client 2 -> active capture drops to 0 and virtual mic pauses!
    drop(c2);
    let deadline = Instant::now() + Duration::from_secs(2);
    while cap_factory.active_count.load(Ordering::SeqCst) != 0 || mic_factory.playback.is_active() {
        assert!(
            Instant::now() < deadline,
            "capture or mic playback was not torn down after detach"
        );
        thread::sleep(Duration::from_millis(10));
    }

    // If mic setup fails, server declines mic gracefully while keeping playback alive!
    mic_factory.fail_open.store(true, Ordering::SeqCst);
    let mut c3 = UnixStream::connect(&sock_path).unwrap();
    c3.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    write_header(&mut c3).unwrap();
    write_frame(
        &mut c3,
        &Frame::ClientHello {
            requested_bitrate_kbps: None,
            requested_dtx: None,
            flags: HELLO_FLAG_MIC_ENABLED,
        },
    )
    .unwrap();
    read_header(&mut c3).unwrap();
    let sh3 = read_frame(&mut c3).unwrap();
    assert!(matches!(sh3, Frame::ServerHello { flags: 0, .. }));
    drop(c3);

    shutdown.wake();
    handle.join().unwrap();
    fs::remove_dir_all(&dir).unwrap();
}
