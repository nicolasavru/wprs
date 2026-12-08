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

//! End-to-end integration tests exercising real `OpusAudioEncoder` /
//! `OpusAudioDecoder`, `run_server`, and `run_client` over Unix stream sockets.

use std::env;
use std::f64::consts::TAU;
use std::fs;
use std::io;
use std::io::Read;
use std::io::Write;
use std::os::fd::AsFd;
use std::os::fd::BorrowedFd;
use std::os::unix::net::UnixListener;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::process;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;
use std::time::Instant;

use anyhow::Result;
use audiofwd::client::ClientConfig;
use audiofwd::client::MicInputFactory;
use audiofwd::client::NoMicInput;
use audiofwd::client::SessionOutcome;
use audiofwd::client::run_client;
use audiofwd::client::run_client_on_stream;
use audiofwd::codec::AudioEncoder;
use audiofwd::codec::AudioEncoderFactory;
use audiofwd::codec::ChannelLayout;
use audiofwd::codec::MAX_PLC_FRAMES;
use audiofwd::codec::OpusAudioDecoder;
use audiofwd::codec::OpusAudioEncoder;
use audiofwd::codec::OpusAudioEncoderFactory;
use audiofwd::codec::OpusEncoderConfig;
use audiofwd::codec::pcm_i16_to_s16le_bytes;
use audiofwd::codec::s16le_bytes_to_pcm_i16;
use audiofwd::dtx::DtxConfig;
use audiofwd::jitter::JitterConfig;
use audiofwd::protocol::FRAME_SAMPLES_INTERLEAVED;
use audiofwd::protocol::FRAME_SAMPLES_PER_CH;
use audiofwd::protocol::Frame;
use audiofwd::protocol::MONO_FRAME_SAMPLES;
use audiofwd::protocol::SAMPLE_RATE;
use audiofwd::protocol::STEREO_CHANNELS;
use audiofwd::protocol::STREAM_PLAYBACK;
use audiofwd::protocol::read_frame;
use audiofwd::protocol::read_header;
use audiofwd::protocol::write_frame;
use audiofwd::protocol::write_header;
use audiofwd::pulse::AudioCapture;
use audiofwd::pulse::AudioCaptureFactory;
use audiofwd::pulse::AudioPlayback;
use audiofwd::pulse::CaptureRead;
use audiofwd::server::MicOutputFactory;
use audiofwd::server::NoMicOutput;
use audiofwd::server::ServerConfig;
use audiofwd::server::run_server;
use nix::sys::eventfd::EfdFlags;
use nix::sys::eventfd::EventFd;

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_socket(label: &str) -> (PathBuf, PathBuf) {
    let dir = env::temp_dir().join(format!(
        "audiofwd-e2e-{label}-{}-{}",
        process::id(),
        TEST_SEQ.fetch_add(1, Ordering::Relaxed),
    ));
    fs::create_dir_all(&dir).unwrap();
    let sock = dir.join("audiofwd.sock");
    (dir, sock)
}

fn stereo_sine_frame(
    frame_idx: usize,
    freq_hz: f64,
    amplitude: f64,
) -> [i16; FRAME_SAMPLES_INTERLEAVED] {
    let mut pcm = [0i16; FRAME_SAMPLES_INTERLEAVED];
    let base = frame_idx * FRAME_SAMPLES_PER_CH;
    for i in 0..FRAME_SAMPLES_PER_CH {
        let t = (base + i) as f64 / f64::from(SAMPLE_RATE);
        let l = (amplitude * (TAU * freq_hz * t).sin()).round() as i16;
        let r = (amplitude * (TAU * (freq_hz * 1.5) * t).sin()).round() as i16;
        pcm[2 * i] = l;
        pcm[2 * i + 1] = r;
    }
    pcm
}

fn mono_sine_frame(frame_idx: usize, freq_hz: f64, amplitude: f64) -> [i16; MONO_FRAME_SAMPLES] {
    let mut pcm = [0i16; MONO_FRAME_SAMPLES];
    let base = frame_idx * FRAME_SAMPLES_PER_CH;
    for (i, sample) in pcm.iter_mut().enumerate() {
        let t = (base + i) as f64 / f64::from(SAMPLE_RATE);
        *sample = (amplitude * (TAU * freq_hz * t).sin()).round() as i16;
    }
    pcm
}

fn frame_rms(pcm: &[i16]) -> f64 {
    let sum_sq: f64 = pcm.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    (sum_sq / pcm.len() as f64).sqrt()
}

fn wait_until(timeout: Duration, mut pred: impl FnMut() -> bool, what: &str) {
    let deadline = Instant::now() + timeout;
    while !pred() {
        assert!(Instant::now() < deadline, "timed out waiting for: {what}");
        thread::sleep(Duration::from_millis(10));
    }
}

struct MockCapture {
    layout: ChannelLayout,
    rx: UnixStream,
    buf: Vec<u8>,
    filled: usize,
    active_count: Arc<AtomicUsize>,
}

impl AudioCapture for MockCapture {
    fn layout(&self) -> ChannelLayout {
        self.layout
    }

    fn poll_fd(&self) -> BorrowedFd<'_> {
        self.rx.as_fd()
    }

    fn try_read_frame(&mut self, out: &mut [i16]) -> io::Result<CaptureRead> {
        assert_eq!(out.len(), self.layout.frame_samples());
        let frame_bytes = self.buf.len();
        loop {
            match self.rx.read(&mut self.buf[self.filled..]) {
                Ok(0) => return Ok(CaptureRead::Eof),
                Ok(n) => {
                    self.filled += n;
                    if self.filled == frame_bytes {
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

impl Drop for MockCapture {
    fn drop(&mut self) {
        self.active_count.fetch_sub(1, Ordering::SeqCst);
    }
}

struct MockCaptureFactory {
    layout: ChannelLayout,
    opens: Arc<AtomicUsize>,
    active_count: Arc<AtomicUsize>,
    writers: Arc<Mutex<Vec<UnixStream>>>,
}

impl MockCaptureFactory {
    fn new(layout: ChannelLayout) -> Self {
        Self {
            layout,
            opens: Arc::new(AtomicUsize::new(0)),
            active_count: Arc::new(AtomicUsize::new(0)),
            writers: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn push_pcm(&self, pcm: &[i16]) {
        assert_eq!(pcm.len(), self.layout.frame_samples());
        let mut raw = vec![0u8; self.layout.frame_pcm_bytes()];
        pcm_i16_to_s16le_bytes(pcm, &mut raw);
        let mut guard = self.writers.lock().unwrap();
        let writer = guard.last_mut().expect("active capture writer");
        writer.write_all(&raw).unwrap();
    }
}

impl AudioCaptureFactory for MockCaptureFactory {
    type Capture = MockCapture;

    fn open_capture(&self) -> Result<Self::Capture> {
        let (rx, tx) = UnixStream::pair()?;
        rx.set_nonblocking(true)?;
        self.opens.fetch_add(1, Ordering::SeqCst);
        self.active_count.fetch_add(1, Ordering::SeqCst);
        self.writers.lock().unwrap().push(tx);
        Ok(MockCapture {
            layout: self.layout,
            rx,
            buf: vec![0u8; self.layout.frame_pcm_bytes()],
            filled: 0,
            active_count: Arc::clone(&self.active_count),
        })
    }
}

struct OpusMockMicInputFactory {
    capture: MockCaptureFactory,
    encoder: OpusAudioEncoderFactory,
}

impl OpusMockMicInputFactory {
    fn new() -> Self {
        Self {
            capture: MockCaptureFactory::new(ChannelLayout::Mono),
            encoder: OpusAudioEncoderFactory::new(ChannelLayout::Mono),
        }
    }
}

impl MicInputFactory for OpusMockMicInputFactory {
    type Capture = MockCapture;
    type Encoder = OpusAudioEncoder;

    fn open_capture(&self) -> Result<Self::Capture> {
        self.capture.open_capture()
    }

    fn create_encoder(&self, bitrate_kbps: u16, dtx_enabled: bool) -> Result<Self::Encoder> {
        self.encoder.create_encoder(bitrate_kbps, dtx_enabled)
    }
}

#[derive(Default)]
struct PlaybackLog {
    active: bool,
    rms_values: Vec<f64>,
    pauses: usize,
}

#[derive(Clone)]
struct SharedPlayback {
    layout: ChannelLayout,
    log: Arc<Mutex<PlaybackLog>>,
}

impl SharedPlayback {
    fn new(layout: ChannelLayout) -> Self {
        Self {
            layout,
            log: Arc::new(Mutex::new(PlaybackLog::default())),
        }
    }

    fn loud_frame_count(&self, min_rms: f64) -> usize {
        self.log
            .lock()
            .unwrap()
            .rms_values
            .iter()
            .filter(|&&rms| rms >= min_rms)
            .count()
    }

    fn pause_count(&self) -> usize {
        self.log.lock().unwrap().pauses
    }

    fn is_currently_active(&self) -> bool {
        self.log.lock().unwrap().active
    }
}

impl AudioPlayback for SharedPlayback {
    fn layout(&self) -> ChannelLayout {
        self.layout
    }

    fn write_frame(&mut self, pcm: &[i16]) -> Result<()> {
        assert_eq!(pcm.len(), self.layout.frame_samples());
        let mut guard = self.log.lock().unwrap();
        guard.active = true;
        guard.rms_values.push(frame_rms(pcm));
        Ok(())
    }

    fn pause_idle(&mut self) -> Result<()> {
        let mut guard = self.log.lock().unwrap();
        if guard.active {
            guard.active = false;
            guard.pauses += 1;
        }
        Ok(())
    }

    fn is_active(&self) -> bool {
        self.log.lock().unwrap().active
    }
}

struct OpusMockMicOutputFactory {
    opens: Arc<AtomicUsize>,
    playback: SharedPlayback,
}

impl OpusMockMicOutputFactory {
    fn new() -> Self {
        Self {
            opens: Arc::new(AtomicUsize::new(0)),
            playback: SharedPlayback::new(ChannelLayout::Mono),
        }
    }
}

impl MicOutputFactory for OpusMockMicOutputFactory {
    type Decoder = OpusAudioDecoder;
    type Playback = SharedPlayback;

    fn open_mic_output(&self) -> Result<(Self::Decoder, Self::Playback)> {
        self.opens.fetch_add(1, Ordering::SeqCst);
        Ok((
            OpusAudioDecoder::try_new(ChannelLayout::Mono)?,
            self.playback.clone(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e2e_opus_sine_wave_streaming_and_dtx_pause_resume() {
        let (dir, sock_path) = temp_socket("opus-dtx");
        let listener = UnixListener::bind(&sock_path).unwrap();
        let srv_shutdown = Arc::new(
            EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC)
                .unwrap(),
        );
        let cli_shutdown = Arc::new(
            EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC)
                .unwrap(),
        );
        let cap_factory = Arc::new(MockCaptureFactory::new(ChannelLayout::Stereo));

        let srv_cap = Arc::clone(&cap_factory);
        let srv_shut_clone = Arc::clone(&srv_shutdown);
        let srv_cfg = ServerConfig {
            dtx_config: DtxConfig {
                enabled: true,
                peak_threshold: 16,
                hangover_frames: 4,
                keepalive_interval_frames: 20,
            },
            capture_suspend_timeout: Duration::from_secs(10),
            ..ServerConfig::default()
        };
        let srv_handle = thread::spawn(move || {
            run_server(
                listener,
                srv_cfg,
                srv_cap.as_ref(),
                &OpusAudioEncoderFactory::default(),
                None::<&NoMicOutput>,
                srv_shut_clone.as_fd(),
            )
            .unwrap();
        });

        let playback = SharedPlayback::new(ChannelLayout::Stereo);
        let cli_playback = playback.clone();
        let cli_shut_clone = Arc::clone(&cli_shutdown);
        let cli_cfg = ClientConfig {
            jitter: JitterConfig::try_new(2, 8, 2, MAX_PLC_FRAMES).unwrap(),
            idle_pause_frames: 4,
            reconnect: false,
            ..ClientConfig::default()
        };
        let cli_handle = thread::spawn(move || {
            let decoder = OpusAudioDecoder::try_new(ChannelLayout::Stereo).unwrap();
            run_client(
                &sock_path,
                cli_cfg,
                decoder,
                cli_playback,
                None::<&NoMicInput>,
                cli_shut_clone.as_fd(),
            )
            .unwrap();
        });

        wait_until(
            Duration::from_secs(3),
            || cap_factory.active_count.load(Ordering::SeqCst) == 1,
            "client attach to open capture",
        );

        // Phase 1: stream 15 frames of 440 Hz / 660 Hz stereo sine wave.
        for idx in 0..15 {
            let pcm = stereo_sine_frame(idx, 440.0, 14_000.0);
            cap_factory.push_pcm(&pcm);
            thread::sleep(Duration::from_millis(5));
        }
        wait_until(
            Duration::from_secs(3),
            || playback.loud_frame_count(3_000.0) >= 8,
            "decoded Opus sine wave frames",
        );
        let phase1_loud = playback.loud_frame_count(3_000.0);

        // Phase 2: stream digital silence -> DTX hangover expires -> server emits
        // Silence marker -> client drains idle_pause_frames and pauses local playback!
        let silent = [0i16; FRAME_SAMPLES_INTERLEAVED];
        for _ in 0..12 {
            cap_factory.push_pcm(&silent);
            thread::sleep(Duration::from_millis(5));
        }
        wait_until(
            Duration::from_secs(3),
            || playback.pause_count() >= 1 && !playback.is_currently_active(),
            "local playback pause on extended DTX silence",
        );

        // Phase 3: resume active audio -> client transparently restarts playback!
        for idx in 30..45 {
            let pcm = stereo_sine_frame(idx, 520.0, 14_000.0);
            cap_factory.push_pcm(&pcm);
            thread::sleep(Duration::from_millis(5));
        }
        wait_until(
            Duration::from_secs(3),
            || playback.loud_frame_count(3_000.0) >= phase1_loud + 8,
            "decoded Opus frames after DTX resume",
        );

        cli_shutdown.write(1).unwrap();
        cli_handle.join().unwrap();
        wait_until(
            Duration::from_secs(2),
            || cap_factory.active_count.load(Ordering::SeqCst) == 0,
            "server capture teardown after client disconnect",
        );

        srv_shutdown.write(1).unwrap();
        srv_handle.join().unwrap();
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn e2e_opus_fec_recovery_and_plc_fadeout_over_socket() {
        let (mut server_stream, client_stream) = UnixStream::pair().unwrap();
        let shutdown = Arc::new(
            EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC)
                .unwrap(),
        );
        let playback = SharedPlayback::new(ChannelLayout::Stereo);
        let mut cli_playback = playback.clone();
        let cli_shut = Arc::clone(&shutdown);
        let cli_cfg = ClientConfig {
            jitter: JitterConfig::try_new(2, 8, 3, 2).unwrap(),
            idle_pause_frames: 3,
            reconnect: false,
            ..ClientConfig::default()
        };

        let cli_handle = thread::spawn(move || {
            let mut decoder = OpusAudioDecoder::try_new(ChannelLayout::Stereo).unwrap();
            run_client_on_stream(
                client_stream,
                cli_cfg,
                &mut decoder,
                &mut cli_playback,
                None::<&NoMicInput>,
                cli_shut.as_fd(),
            )
            .unwrap()
        });

        // Perform handshake on server side.
        server_stream
            .set_read_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        read_header(&mut server_stream).unwrap();
        assert!(matches!(
            read_frame(&mut server_stream).unwrap(),
            Frame::ClientHello { .. }
        ));
        write_header(&mut server_stream).unwrap();
        write_frame(
            &mut server_stream,
            &Frame::ServerHello {
                sample_rate: SAMPLE_RATE,
                channels: STEREO_CHANNELS,
                frame_samples: FRAME_SAMPLES_PER_CH as u16,
                bitrate_bps: 128_000,
                dtx_enabled: true,
                flags: 0,
            },
        )
        .unwrap();

        // Encode 12 real Opus frames at real-time 20 ms cadence and intentionally
        // drop seq 5 so the client's jitter buffer triggers DecodeFec from seq 6,
        // then stall to trigger PLC fade-out.
        let mut encoder = OpusAudioEncoder::try_new(OpusEncoderConfig::default()).unwrap();
        for seq in 0..12u32 {
            let pcm = stereo_sine_frame(seq as usize, 440.0, 14_000.0);
            let opus_data = encoder.encode_frame(&pcm).unwrap();
            if seq >= 3 {
                thread::sleep(Duration::from_millis(18));
            }
            if seq == 5 {
                continue;
            }
            write_frame(
                &mut server_stream,
                &Frame::AudioPacket {
                    stream_id: STREAM_PLAYBACK,
                    seq,
                    timestamp_samples: u64::from(seq) * FRAME_SAMPLES_PER_CH as u64,
                    opus_data,
                },
            )
            .unwrap();
        }

        // Wait for all 12 slots (including FEC recovery on slot 5) plus PLC fade-out
        // + idle pause after the link stalls!
        wait_until(
            Duration::from_secs(4),
            || playback.pause_count() >= 1 && !playback.is_currently_active(),
            "PLC fade-out and idle pause after stream stall",
        );

        let log = playback.log.lock().unwrap();
        // 12 audio/FEC frames + 3 PLC frames (2 full + 1 fade) + 2 silence frames before 3rd pauses.
        assert!(
            log.rms_values.len() >= 15,
            "expected >= 15 played frames, got {}",
            log.rms_values.len(),
        );
        // Slot 5 (FEC recovered) must retain significant audio energy, and final
        // frames before pause must be silent zeros (0.0 RMS).
        assert!(
            log.rms_values[5] > 500.0,
            "expected FEC-recovered slot 5 to remain audible, got RMS {}",
            log.rms_values[5],
        );
        assert_eq!(
            *log.rms_values.last().unwrap(),
            0.0,
            "expected stalled PLC to fade completely to silence before pause",
        );
        drop(log);

        shutdown.write(1).unwrap();
        let outcome = cli_handle.join().unwrap();
        assert_eq!(outcome, SessionOutcome::Shutdown);
    }

    #[test]
    fn e2e_client_displacement_cleanly_hands_off_to_new_client() {
        let (dir, sock_path) = temp_socket("displacement");
        let listener = UnixListener::bind(&sock_path).unwrap();
        let srv_shutdown = Arc::new(
            EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC)
                .unwrap(),
        );
        let cap_factory = Arc::new(MockCaptureFactory::new(ChannelLayout::Stereo));

        let srv_cap = Arc::clone(&cap_factory);
        let srv_shut = Arc::clone(&srv_shutdown);
        let srv_handle = thread::spawn(move || {
            run_server(
                listener,
                ServerConfig::default(),
                srv_cap.as_ref(),
                &OpusAudioEncoderFactory::default(),
                None::<&NoMicOutput>,
                srv_shut.as_fd(),
            )
            .unwrap();
        });

        // Attach client 1 (reconnect=false so displacement causes clean exit).
        let shut1 = Arc::new(
            EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC)
                .unwrap(),
        );
        let pb1 = SharedPlayback::new(ChannelLayout::Stereo);
        let pb1_clone = pb1.clone();
        let sock1 = sock_path.clone();
        let shut1_clone = Arc::clone(&shut1);
        let cli_cfg = ClientConfig {
            jitter: JitterConfig::try_new(2, 8, 2, MAX_PLC_FRAMES).unwrap(),
            reconnect: false,
            ..ClientConfig::default()
        };
        let h1 = thread::spawn(move || {
            let dec = OpusAudioDecoder::try_new(ChannelLayout::Stereo).unwrap();
            run_client(
                &sock1,
                cli_cfg,
                dec,
                pb1_clone,
                None::<&NoMicInput>,
                shut1_clone.as_fd(),
            )
            .unwrap();
        });

        wait_until(
            Duration::from_secs(3),
            || cap_factory.opens.load(Ordering::SeqCst) == 1,
            "client 1 attach",
        );
        for idx in 0..8 {
            cap_factory.push_pcm(&stereo_sine_frame(idx, 440.0, 14_000.0));
            thread::sleep(Duration::from_millis(5));
        }
        wait_until(
            Duration::from_secs(3),
            || pb1.loud_frame_count(3_000.0) >= 3,
            "client 1 decoded audio",
        );

        // Attach client 2 -> immediately displaces client 1!
        let shut2 = Arc::new(
            EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC)
                .unwrap(),
        );
        let pb2 = SharedPlayback::new(ChannelLayout::Stereo);
        let pb2_clone = pb2.clone();
        let shut2_clone = Arc::clone(&shut2);
        let h2 = thread::spawn(move || {
            let dec = OpusAudioDecoder::try_new(ChannelLayout::Stereo).unwrap();
            run_client(
                &sock_path,
                cli_cfg,
                dec,
                pb2_clone,
                None::<&NoMicInput>,
                shut2_clone.as_fd(),
            )
            .unwrap();
        });

        // Client 1 must exit cleanly on displacement without signalling shut1!
        h1.join().unwrap();
        wait_until(
            Duration::from_secs(3),
            || cap_factory.opens.load(Ordering::SeqCst) == 2,
            "client 2 fresh capture",
        );
        assert_eq!(cap_factory.active_count.load(Ordering::SeqCst), 1);

        for idx in 0..8 {
            cap_factory.push_pcm(&stereo_sine_frame(idx, 660.0, 14_000.0));
            thread::sleep(Duration::from_millis(5));
        }
        wait_until(
            Duration::from_secs(3),
            || pb2.loud_frame_count(3_000.0) >= 3,
            "client 2 decoded audio after displacement",
        );

        shut2.write(1).unwrap();
        h2.join().unwrap();
        srv_shutdown.write(1).unwrap();
        srv_handle.join().unwrap();
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn e2e_client_auto_reconnect_recovers_after_server_restart() {
        let (dir, sock_path) = temp_socket("reconnect");

        // Server instance 1.
        let listener1 = UnixListener::bind(&sock_path).unwrap();
        let srv1_shut = Arc::new(
            EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC)
                .unwrap(),
        );
        let cap1 = Arc::new(MockCaptureFactory::new(ChannelLayout::Stereo));
        let cap1_clone = Arc::clone(&cap1);
        let srv1_shut_clone = Arc::clone(&srv1_shut);
        let srv1_handle = thread::spawn(move || {
            run_server(
                listener1,
                ServerConfig::default(),
                cap1_clone.as_ref(),
                &OpusAudioEncoderFactory::default(),
                None::<&NoMicOutput>,
                srv1_shut_clone.as_fd(),
            )
            .unwrap();
        });

        // Client with reconnect enabled and fast test backoff.
        let cli_shut = Arc::new(
            EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC)
                .unwrap(),
        );
        let playback = SharedPlayback::new(ChannelLayout::Stereo);
        let cli_playback = playback.clone();
        let cli_sock = sock_path.clone();
        let cli_shut_clone = Arc::clone(&cli_shut);
        let cli_cfg = ClientConfig {
            jitter: JitterConfig::try_new(2, 8, 2, MAX_PLC_FRAMES).unwrap(),
            reconnect: true,
            reconnect_initial_backoff: Duration::from_millis(20),
            reconnect_max_backoff: Duration::from_millis(100),
            ..ClientConfig::default()
        };
        let cli_handle = thread::spawn(move || {
            let dec = OpusAudioDecoder::try_new(ChannelLayout::Stereo).unwrap();
            run_client(
                &cli_sock,
                cli_cfg,
                dec,
                cli_playback,
                None::<&NoMicInput>,
                cli_shut_clone.as_fd(),
            )
            .unwrap();
        });

        wait_until(
            Duration::from_secs(3),
            || cap1.active_count.load(Ordering::SeqCst) == 1,
            "initial client connection to server 1",
        );
        for idx in 0..8 {
            cap1.push_pcm(&stereo_sine_frame(idx, 440.0, 14_000.0));
            thread::sleep(Duration::from_millis(5));
        }
        wait_until(
            Duration::from_secs(3),
            || playback.loud_frame_count(3_000.0) >= 3,
            "phase 1 audio frames",
        );
        let phase1_loud = playback.loud_frame_count(3_000.0);

        // Tear down server 1 and remove its socket file while client backs off.
        srv1_shut.write(1).unwrap();
        srv1_handle.join().unwrap();
        fs::remove_file(&sock_path).unwrap();
        thread::sleep(Duration::from_millis(60));

        // Start server 2 on the same socket path.
        let listener2 = UnixListener::bind(&sock_path).unwrap();
        let srv2_shut = Arc::new(
            EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC)
                .unwrap(),
        );
        let cap2 = Arc::new(MockCaptureFactory::new(ChannelLayout::Stereo));
        let cap2_clone = Arc::clone(&cap2);
        let srv2_shut_clone = Arc::clone(&srv2_shut);
        let srv2_handle = thread::spawn(move || {
            run_server(
                listener2,
                ServerConfig::default(),
                cap2_clone.as_ref(),
                &OpusAudioEncoderFactory::default(),
                None::<&NoMicOutput>,
                srv2_shut_clone.as_fd(),
            )
            .unwrap();
        });

        wait_until(
            Duration::from_secs(3),
            || cap2.active_count.load(Ordering::SeqCst) == 1,
            "client automatic reconnect to server 2",
        );
        for idx in 0..10 {
            cap2.push_pcm(&stereo_sine_frame(idx, 550.0, 14_000.0));
            thread::sleep(Duration::from_millis(5));
        }
        wait_until(
            Duration::from_secs(3),
            || playback.loud_frame_count(3_000.0) >= phase1_loud + 4,
            "phase 2 audio frames after reconnect",
        );

        cli_shut.write(1).unwrap();
        cli_handle.join().unwrap();
        srv2_shut.write(1).unwrap();
        srv2_handle.join().unwrap();
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn e2e_bidirectional_opus_playback_and_reverse_mic_with_dtx_and_reconnect() {
        let (dir, sock_path) = temp_socket("bidir-mic");
        let listener = UnixListener::bind(&sock_path).unwrap();
        let srv_shut = Arc::new(
            EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC)
                .unwrap(),
        );
        let playback_cap = Arc::new(MockCaptureFactory::new(ChannelLayout::Stereo));
        let remote_mic_out = Arc::new(OpusMockMicOutputFactory::new());

        let srv_cap = Arc::clone(&playback_cap);
        let srv_mic = Arc::clone(&remote_mic_out);
        let srv_shut_clone = Arc::clone(&srv_shut);
        let srv_cfg = ServerConfig {
            allow_mic: true,
            mic_jitter: JitterConfig::try_new(2, 8, 2, MAX_PLC_FRAMES).unwrap(),
            mic_idle_pause_frames: 4,
            capture_suspend_timeout: Duration::from_secs(10),
            ..ServerConfig::default()
        };
        let srv_handle = thread::spawn(move || {
            run_server(
                listener,
                srv_cfg,
                srv_cap.as_ref(),
                &OpusAudioEncoderFactory::default(),
                Some(srv_mic.as_ref()),
                srv_shut_clone.as_fd(),
            )
            .unwrap();
        });

        // 1. First client session: simultaneous stereo playback + 30 kbps mono VoIP mic.
        let cli1_shut = Arc::new(
            EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC)
                .unwrap(),
        );
        let local_pb1 = SharedPlayback::new(ChannelLayout::Stereo);
        let local_mic1 = Arc::new(OpusMockMicInputFactory::new());
        let cli1_pb = local_pb1.clone();
        let cli1_mic = Arc::clone(&local_mic1);
        let cli1_shut_clone = Arc::clone(&cli1_shut);
        let cli1_sock = sock_path.clone();
        let cli_cfg = ClientConfig {
            jitter: JitterConfig::try_new(2, 8, 2, MAX_PLC_FRAMES).unwrap(),
            idle_pause_frames: 4,
            reconnect: false,
            mic_enabled: true,
            mic_dtx: true,
            mic_dtx_config: DtxConfig {
                enabled: true,
                peak_threshold: 16,
                hangover_frames: 4,
                keepalive_interval_frames: 20,
            },
            mic_suspend_timeout: Duration::from_secs(10),
            ..ClientConfig::default()
        };
        let cli1_handle = thread::spawn(move || {
            let dec = OpusAudioDecoder::try_new(ChannelLayout::Stereo).unwrap();
            run_client(
                &cli1_sock,
                cli_cfg,
                dec,
                cli1_pb,
                Some(cli1_mic.as_ref()),
                cli1_shut_clone.as_fd(),
            )
            .unwrap();
        });

        wait_until(
            Duration::from_secs(3),
            || {
                playback_cap.active_count.load(Ordering::SeqCst) == 1
                    && local_mic1.capture.active_count.load(Ordering::SeqCst) == 1
                    && remote_mic_out.opens.load(Ordering::SeqCst) == 1
            },
            "bidirectional playback + mic session attach",
        );

        // Interleave stereo playback (server -> client) and mono mic (client -> server).
        for idx in 0..15 {
            playback_cap.push_pcm(&stereo_sine_frame(idx, 440.0, 14_000.0));
            local_mic1
                .capture
                .push_pcm(&mono_sine_frame(idx, 350.0, 14_000.0));
            thread::sleep(Duration::from_millis(5));
        }
        wait_until(
            Duration::from_secs(3),
            || {
                local_pb1.loud_frame_count(3_000.0) >= 6
                    && remote_mic_out.playback.loud_frame_count(3_000.0) >= 6
            },
            "simultaneous decoded stereo playback and mono VoIP mic audio",
        );
        let phase1_mic_loud = remote_mic_out.playback.loud_frame_count(3_000.0);

        // Stream mono silence on mic -> DTX triggers remote virtual mic idle pause!
        let mono_silent = [0i16; MONO_FRAME_SAMPLES];
        for _ in 0..12 {
            local_mic1.capture.push_pcm(&mono_silent);
            thread::sleep(Duration::from_millis(5));
        }
        wait_until(
            Duration::from_secs(3),
            || {
                remote_mic_out.playback.pause_count() >= 1
                    && !remote_mic_out.playback.is_currently_active()
            },
            "remote virtual mic idle pause during DTX silence",
        );

        // Disconnect client 1 -> local mic capture and remote playback capture drop to 0.
        cli1_shut.write(1).unwrap();
        cli1_handle.join().unwrap();
        assert_eq!(local_mic1.capture.active_count.load(Ordering::SeqCst), 0);
        wait_until(
            Duration::from_secs(3),
            || playback_cap.active_count.load(Ordering::SeqCst) == 0,
            "server capture teardown after client 1 disconnect",
        );

        // 2. Reconnect client 2 with mic enabled -> both directions resume cleanly!
        let cli2_shut = Arc::new(
            EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC)
                .unwrap(),
        );
        let local_pb2 = SharedPlayback::new(ChannelLayout::Stereo);
        let local_mic2 = Arc::new(OpusMockMicInputFactory::new());
        let cli2_pb = local_pb2.clone();
        let cli2_mic = Arc::clone(&local_mic2);
        let cli2_shut_clone = Arc::clone(&cli2_shut);
        let cli2_handle = thread::spawn(move || {
            let dec = OpusAudioDecoder::try_new(ChannelLayout::Stereo).unwrap();
            run_client(
                &sock_path,
                cli_cfg,
                dec,
                cli2_pb,
                Some(cli2_mic.as_ref()),
                cli2_shut_clone.as_fd(),
            )
            .unwrap();
        });

        wait_until(
            Duration::from_secs(3),
            || {
                playback_cap.active_count.load(Ordering::SeqCst) == 1
                    && local_mic2.capture.active_count.load(Ordering::SeqCst) == 1
                    && remote_mic_out.opens.load(Ordering::SeqCst) == 2
            },
            "client 2 reconnect with reverse mic",
        );
        for idx in 20..35 {
            playback_cap.push_pcm(&stereo_sine_frame(idx, 520.0, 14_000.0));
            local_mic2
                .capture
                .push_pcm(&mono_sine_frame(idx, 420.0, 14_000.0));
            thread::sleep(Duration::from_millis(5));
        }
        wait_until(
            Duration::from_secs(3),
            || {
                local_pb2.loud_frame_count(3_000.0) >= 6
                    && remote_mic_out.playback.loud_frame_count(3_000.0) >= phase1_mic_loud + 6
            },
            "client 2 bidirectional playback and reverse mic audio after reconnect",
        );

        cli2_shut.write(1).unwrap();
        cli2_handle.join().unwrap();
        assert_eq!(local_mic2.capture.active_count.load(Ordering::SeqCst), 0);
        srv_shut.write(1).unwrap();
        srv_handle.join().unwrap();
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn e2e_mic_disabled_by_default_and_server_allow_mic_false_fallback() {
        // Part A: default ClientConfig (mic_enabled=false) never touches local
        // mic or remote virtual mic even when server allows mic.
        let (dir_a, sock_a) = temp_socket("mic-default-off");
        let listener_a = UnixListener::bind(&sock_a).unwrap();
        let srv_shut_a = Arc::new(
            EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC)
                .unwrap(),
        );
        let cap_a = Arc::new(MockCaptureFactory::new(ChannelLayout::Stereo));
        let mic_out_a = Arc::new(OpusMockMicOutputFactory::new());

        let srv_cap_a = Arc::clone(&cap_a);
        let srv_mic_a = Arc::clone(&mic_out_a);
        let srv_shut_a_clone = Arc::clone(&srv_shut_a);
        let srv_a = thread::spawn(move || {
            run_server(
                listener_a,
                ServerConfig::default(),
                srv_cap_a.as_ref(),
                &OpusAudioEncoderFactory::default(),
                Some(srv_mic_a.as_ref()),
                srv_shut_a_clone.as_fd(),
            )
            .unwrap();
        });

        let cli_shut_a = Arc::new(
            EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC)
                .unwrap(),
        );
        let pb_a = SharedPlayback::new(ChannelLayout::Stereo);
        let mic_in_a = Arc::new(OpusMockMicInputFactory::new());
        let cli_pb_a = pb_a.clone();
        let cli_mic_a = Arc::clone(&mic_in_a);
        let cli_shut_a_clone = Arc::clone(&cli_shut_a);
        let cli_a = thread::spawn(move || {
            let dec = OpusAudioDecoder::try_new(ChannelLayout::Stereo).unwrap();
            let cfg = ClientConfig {
                jitter: JitterConfig::try_new(2, 8, 2, MAX_PLC_FRAMES).unwrap(),
                reconnect: false,
                ..ClientConfig::default()
            };
            assert!(!cfg.mic_enabled);
            run_client(
                &sock_a,
                cfg,
                dec,
                cli_pb_a,
                Some(cli_mic_a.as_ref()),
                cli_shut_a_clone.as_fd(),
            )
            .unwrap();
        });

        wait_until(
            Duration::from_secs(3),
            || cap_a.active_count.load(Ordering::SeqCst) == 1,
            "default playback-only attach",
        );
        for idx in 0..10 {
            cap_a.push_pcm(&stereo_sine_frame(idx, 440.0, 14_000.0));
            thread::sleep(Duration::from_millis(5));
        }
        wait_until(
            Duration::from_secs(3),
            || pb_a.loud_frame_count(3_000.0) >= 4,
            "default playback audio frames",
        );
        assert_eq!(mic_in_a.capture.opens.load(Ordering::SeqCst), 0);
        assert_eq!(mic_out_a.opens.load(Ordering::SeqCst), 0);

        cli_shut_a.write(1).unwrap();
        cli_a.join().unwrap();
        srv_shut_a.write(1).unwrap();
        srv_a.join().unwrap();
        fs::remove_dir_all(&dir_a).unwrap();

        // Part B: client opts into mic_enabled=true, server has allow_mic=false ->
        // server declines mic cleanly, local mic is never opened, playback works!
        let (dir_b, sock_b) = temp_socket("mic-server-disallow");
        let listener_b = UnixListener::bind(&sock_b).unwrap();
        let srv_shut_b = Arc::new(
            EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC)
                .unwrap(),
        );
        let cap_b = Arc::new(MockCaptureFactory::new(ChannelLayout::Stereo));
        let mic_out_b = Arc::new(OpusMockMicOutputFactory::new());

        let srv_cap_b = Arc::clone(&cap_b);
        let srv_mic_b = Arc::clone(&mic_out_b);
        let srv_shut_b_clone = Arc::clone(&srv_shut_b);
        let srv_b = thread::spawn(move || {
            let cfg = ServerConfig {
                allow_mic: false,
                ..ServerConfig::default()
            };
            run_server(
                listener_b,
                cfg,
                srv_cap_b.as_ref(),
                &OpusAudioEncoderFactory::default(),
                Some(srv_mic_b.as_ref()),
                srv_shut_b_clone.as_fd(),
            )
            .unwrap();
        });

        let cli_shut_b = Arc::new(
            EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC)
                .unwrap(),
        );
        let pb_b = SharedPlayback::new(ChannelLayout::Stereo);
        let mic_in_b = Arc::new(OpusMockMicInputFactory::new());
        let cli_pb_b = pb_b.clone();
        let cli_mic_b = Arc::clone(&mic_in_b);
        let cli_shut_b_clone = Arc::clone(&cli_shut_b);
        let cli_b = thread::spawn(move || {
            let dec = OpusAudioDecoder::try_new(ChannelLayout::Stereo).unwrap();
            let cfg = ClientConfig {
                jitter: JitterConfig::try_new(2, 8, 2, MAX_PLC_FRAMES).unwrap(),
                reconnect: false,
                mic_enabled: true,
                ..ClientConfig::default()
            };
            run_client(
                &sock_b,
                cfg,
                dec,
                cli_pb_b,
                Some(cli_mic_b.as_ref()),
                cli_shut_b_clone.as_fd(),
            )
            .unwrap();
        });

        wait_until(
            Duration::from_secs(3),
            || cap_b.active_count.load(Ordering::SeqCst) == 1,
            "client attach with allow_mic=false fallback",
        );
        for idx in 0..10 {
            cap_b.push_pcm(&stereo_sine_frame(idx, 440.0, 14_000.0));
            thread::sleep(Duration::from_millis(5));
        }
        wait_until(
            Duration::from_secs(3),
            || pb_b.loud_frame_count(3_000.0) >= 4,
            "playback audio frames after server declined mic",
        );
        assert_eq!(mic_in_b.capture.opens.load(Ordering::SeqCst), 0);
        assert_eq!(mic_out_b.opens.load(Ordering::SeqCst), 0);

        cli_shut_b.write(1).unwrap();
        cli_b.join().unwrap();
        srv_shut_b.write(1).unwrap();
        srv_b.join().unwrap();
        fs::remove_dir_all(&dir_b).unwrap();
    }
}
