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
use audiofwd::av_sync::AvSyncShm;
use audiofwd::av_sync::ContentType;
use audiofwd::av_sync::VideoSyncSnapshot;
use audiofwd::client::ClientConfig;
use audiofwd::client::SessionOutcome;
use audiofwd::client::run_client;
use audiofwd::client::run_client_on_stream;
use audiofwd::codec::AudioEncoder;
use audiofwd::codec::MAX_PLC_FRAMES;
use audiofwd::codec::OpusAudioDecoder;
use audiofwd::codec::OpusAudioEncoder;
use audiofwd::codec::OpusAudioEncoderFactory;
use audiofwd::codec::OpusEncoderConfig;
use audiofwd::codec::pcm_i16_to_s16le_bytes;
use audiofwd::codec::s16le_bytes_to_pcm_i16;
use audiofwd::dtx::DtxConfig;
use audiofwd::jitter::JitterConfig;
use audiofwd::protocol::FRAME_SAMPLES_PER_CH;
use audiofwd::protocol::Frame;
use audiofwd::protocol::FrameDuration;
use audiofwd::protocol::MAX_OPUS_PACKET_LEN;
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
use audiofwd::server::ServerConfig;
use audiofwd::server::run_server;
use audiofwd::time::monotonic_now_us;
use nix::sys::eventfd::EfdFlags;
use nix::sys::eventfd::EventFd;

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_socket(label: &str) -> (PathBuf, PathBuf) {
    let dir = env::temp_dir().join(format!(
        "af-e2e-{label}-{}-{}",
        process::id(),
        TEST_SEQ.fetch_add(1, Ordering::Relaxed),
    ));
    fs::create_dir_all(&dir).unwrap();
    let sock = dir.join("audiofwd.sock");
    (dir, sock)
}

fn stereo_sine_frame(
    frame_idx: usize,
    duration: FrameDuration,
    freq_hz: f64,
    amplitude: f64,
) -> Vec<i16> {
    let samples_per_ch = duration.samples_per_ch();
    let mut pcm = vec![0i16; duration.stereo_samples()];
    let base = frame_idx * samples_per_ch;
    for i in 0..samples_per_ch {
        let t = (base + i) as f64 / f64::from(SAMPLE_RATE);
        let l = (amplitude * (TAU * freq_hz * t).sin()).round() as i16;
        let r = (amplitude * (TAU * (freq_hz * 1.5) * t).sin()).round() as i16;
        pcm[2 * i] = l;
        pcm[2 * i + 1] = r;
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
    rx: UnixStream,
    buf: Vec<u8>,
    filled: usize,
    active_count: Arc<AtomicUsize>,
}

impl AudioCapture for MockCapture {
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

impl Drop for MockCapture {
    fn drop(&mut self) {
        self.active_count.fetch_sub(1, Ordering::SeqCst);
    }
}

struct MockCaptureFactory {
    opens: Arc<AtomicUsize>,
    active_count: Arc<AtomicUsize>,
    writers: Arc<Mutex<Vec<(UnixStream, FrameDuration)>>>,
}

impl MockCaptureFactory {
    fn new() -> Self {
        Self {
            opens: Arc::new(AtomicUsize::new(0)),
            active_count: Arc::new(AtomicUsize::new(0)),
            writers: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn push_pcm(&self, pcm: &[i16]) {
        let mut raw = vec![0u8; pcm.len() * 2];
        pcm_i16_to_s16le_bytes(pcm, &mut raw);
        let mut guard = self.writers.lock().unwrap();
        let (writer, _) = guard.last_mut().expect("active capture writer");
        writer.write_all(&raw).unwrap();
    }
}

impl AudioCaptureFactory for MockCaptureFactory {
    type Capture = MockCapture;

    fn open_capture(&self, frame_duration: FrameDuration) -> Result<Self::Capture> {
        let (rx, tx) = UnixStream::pair()?;
        rx.set_nonblocking(true)?;
        self.opens.fetch_add(1, Ordering::SeqCst);
        self.active_count.fetch_add(1, Ordering::SeqCst);
        self.writers.lock().unwrap().push((tx, frame_duration));
        Ok(MockCapture {
            rx,
            buf: vec![0u8; frame_duration.stereo_pcm_bytes()],
            filled: 0,
            active_count: Arc::clone(&self.active_count),
        })
    }
}

#[derive(Default)]
struct PlaybackLog {
    active: bool,
    rms_values: Vec<f64>,
    pauses: usize,
    last_frame_duration: Option<FrameDuration>,
}

#[derive(Clone, Default)]
struct SharedPlayback {
    log: Arc<Mutex<PlaybackLog>>,
}

impl SharedPlayback {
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
    fn configure_frame_duration(&mut self, frame_duration: FrameDuration) {
        self.log.lock().unwrap().last_frame_duration = Some(frame_duration);
    }

    fn write_frame(&mut self, pcm: &[i16]) -> Result<()> {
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
        let cap_factory = Arc::new(MockCaptureFactory::new());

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
                &OpusAudioEncoderFactory,
                srv_shut_clone.as_fd(),
            )
            .unwrap();
        });

        let playback = SharedPlayback::default();
        let cli_playback = playback.clone();
        let cli_shut_clone = Arc::clone(&cli_shutdown);
        let cli_cfg = ClientConfig {
            jitter: JitterConfig::try_new(2, 8, 2, MAX_PLC_FRAMES).unwrap(),
            idle_pause_frames: 4,
            reconnect: false,
            ..ClientConfig::default()
        };
        let cli_handle = thread::spawn(move || {
            let decoder = OpusAudioDecoder::try_new().unwrap();
            run_client(
                &sock_path,
                cli_cfg,
                decoder,
                cli_playback,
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
            let pcm = stereo_sine_frame(idx, FrameDuration::Ms20, 440.0, 14_000.0);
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
        let silent = vec![0i16; FrameDuration::Ms20.stereo_samples()];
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
            let pcm = stereo_sine_frame(idx, FrameDuration::Ms20, 520.0, 14_000.0);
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
    fn e2e_10ms_lowdelay_and_av_sync_shm_telemetry_over_socket() {
        let (dir, sock_path) = temp_socket("10ms-avsync");
        let shm_path = dir.join("av-sync.shm");
        let shm = AvSyncShm::open_or_create(&shm_path).unwrap();
        let now_us = monotonic_now_us();
        shm.write_video_snapshot(VideoSyncSnapshot {
            content_type: ContentType::Game,
            video_offset_us: 80_000,
            video_capture_ts_us: now_us,
            updated_local_mono_us: now_us,
        });

        let listener = UnixListener::bind(&sock_path).unwrap();
        let srv_shutdown = Arc::new(
            EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC)
                .unwrap(),
        );
        let cli_shutdown = Arc::new(
            EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC)
                .unwrap(),
        );
        let cap_factory = Arc::new(MockCaptureFactory::new());
        let srv_cap = Arc::clone(&cap_factory);
        let srv_shut = Arc::clone(&srv_shutdown);
        let srv_handle = thread::spawn(move || {
            run_server(
                listener,
                ServerConfig::default(),
                srv_cap.as_ref(),
                &OpusAudioEncoderFactory,
                srv_shut.as_fd(),
            )
            .unwrap();
        });

        let playback = SharedPlayback::default();
        let cli_playback = playback.clone();
        let cli_shut = Arc::clone(&cli_shutdown);
        let cli_cfg = ClientConfig {
            requested_frame_duration: Some(FrameDuration::Ms10),
            jitter: JitterConfig::try_new_with_duration(
                2,
                12,
                3,
                MAX_PLC_FRAMES,
                FrameDuration::Ms10,
            )
            .unwrap(),
            av_sync_shm_path: Some(shm_path),
            output_latency_ms: Some(10),
            reconnect: false,
            ..ClientConfig::default()
        };
        let cli_handle = thread::spawn(move || {
            let dec = OpusAudioDecoder::try_new().unwrap();
            run_client(&sock_path, cli_cfg, dec, cli_playback, cli_shut.as_fd()).unwrap();
        });

        wait_until(
            Duration::from_secs(3),
            || cap_factory.active_count.load(Ordering::SeqCst) == 1,
            "10ms client attach",
        );

        // Stream ~700 ms of 10 ms frames so the 2 Hz AV sync ticker publishes telemetry.
        for idx in 0..70 {
            let now_us = monotonic_now_us();
            shm.write_video_snapshot(VideoSyncSnapshot {
                content_type: ContentType::Game,
                video_offset_us: 80_000,
                video_capture_ts_us: now_us,
                updated_local_mono_us: now_us,
            });
            let pcm = stereo_sine_frame(idx, FrameDuration::Ms10, 440.0, 14_000.0);
            cap_factory.push_pcm(&pcm);
            thread::sleep(Duration::from_millis(10));
        }

        wait_until(
            Duration::from_secs(3),
            || playback.loud_frame_count(3_000.0) >= 20 && shm.read_audio_telemetry().is_some(),
            "10 ms decoded audio and AV sync telemetry writeback",
        );
        assert_eq!(
            playback.log.lock().unwrap().last_frame_duration,
            Some(FrameDuration::Ms10),
        );
        let telem = shm.read_audio_telemetry().unwrap();
        assert_eq!(telem.audio_output_latency_us, 10_000);

        cli_shutdown.write(1).unwrap();
        cli_handle.join().unwrap();
        srv_shutdown.write(1).unwrap();
        srv_handle.join().unwrap();
        drop(shm);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn e2e_opus_fec_recovery_and_plc_fadeout_over_socket() {
        let (mut server_stream, client_stream) = UnixStream::pair().unwrap();
        let shutdown = Arc::new(
            EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC)
                .unwrap(),
        );
        let playback = SharedPlayback::default();
        let mut cli_playback = playback.clone();
        let cli_shut = Arc::clone(&shutdown);
        let cli_cfg = ClientConfig {
            jitter: JitterConfig::try_new(2, 8, 3, 2).unwrap(),
            idle_pause_frames: 3,
            reconnect: false,
            ..ClientConfig::default()
        };

        let cli_handle = thread::spawn(move || {
            let mut decoder = OpusAudioDecoder::try_new().unwrap();
            run_client_on_stream(
                client_stream,
                &cli_cfg,
                &mut decoder,
                &mut cli_playback,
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
        let mut opus_scratch = Vec::with_capacity(MAX_OPUS_PACKET_LEN);
        for seq in 0..12u32 {
            let pcm = stereo_sine_frame(seq as usize, FrameDuration::Ms20, 440.0, 14_000.0);
            encoder.encode_frame(&pcm, &mut opus_scratch).unwrap();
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
                    opus_data: opus_scratch.clone(),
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
        // Slot 5 (FEC/PLC recovered) must retain significant audio energy, and final
        // frames before pause must be silent zeros (0.0 RMS).
        assert!(
            log.rms_values[5] > 500.0,
            "expected recovered slot 5 to remain audible, got RMS {}",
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
        let cap_factory = Arc::new(MockCaptureFactory::new());

        let srv_cap = Arc::clone(&cap_factory);
        let srv_shut = Arc::clone(&srv_shutdown);
        let srv_handle = thread::spawn(move || {
            run_server(
                listener,
                ServerConfig::default(),
                srv_cap.as_ref(),
                &OpusAudioEncoderFactory,
                srv_shut.as_fd(),
            )
            .unwrap();
        });

        // Attach client 1 (reconnect=false so displacement causes clean exit).
        let shut1 = Arc::new(
            EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC)
                .unwrap(),
        );
        let pb1 = SharedPlayback::default();
        let pb1_clone = pb1.clone();
        let sock1 = sock_path.clone();
        let shut1_clone = Arc::clone(&shut1);
        let cli_cfg = ClientConfig {
            jitter: JitterConfig::try_new(2, 8, 2, MAX_PLC_FRAMES).unwrap(),
            reconnect: false,
            ..ClientConfig::default()
        };
        let cli_cfg2 = cli_cfg.clone();
        let h1 = thread::spawn(move || {
            let dec = OpusAudioDecoder::try_new().unwrap();
            run_client(&sock1, cli_cfg, dec, pb1_clone, shut1_clone.as_fd()).unwrap();
        });

        wait_until(
            Duration::from_secs(3),
            || cap_factory.opens.load(Ordering::SeqCst) == 1,
            "client 1 attach",
        );
        for idx in 0..8 {
            cap_factory.push_pcm(&stereo_sine_frame(
                idx,
                FrameDuration::Ms20,
                440.0,
                14_000.0,
            ));
            thread::sleep(Duration::from_millis(5));
        }
        wait_until(
            Duration::from_secs(3),
            || pb1.loud_frame_count(3_000.0) >= 3,
            "client 1 decoded audio",
        );

        // Attach client 2 -> immediately displaces client 1 after valid handshake!
        let shut2 = Arc::new(
            EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC)
                .unwrap(),
        );
        let pb2 = SharedPlayback::default();
        let pb2_clone = pb2.clone();
        let shut2_clone = Arc::clone(&shut2);
        let h2 = thread::spawn(move || {
            let dec = OpusAudioDecoder::try_new().unwrap();
            run_client(&sock_path, cli_cfg2, dec, pb2_clone, shut2_clone.as_fd()).unwrap();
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
            cap_factory.push_pcm(&stereo_sine_frame(
                idx,
                FrameDuration::Ms20,
                660.0,
                14_000.0,
            ));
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
        let cap1 = Arc::new(MockCaptureFactory::new());
        let cap1_clone = Arc::clone(&cap1);
        let srv1_shut_clone = Arc::clone(&srv1_shut);
        let srv1_handle = thread::spawn(move || {
            run_server(
                listener1,
                ServerConfig::default(),
                cap1_clone.as_ref(),
                &OpusAudioEncoderFactory,
                srv1_shut_clone.as_fd(),
            )
            .unwrap();
        });

        // Client with reconnect enabled and fast test backoff.
        let cli_shut = Arc::new(
            EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC)
                .unwrap(),
        );
        let playback = SharedPlayback::default();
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
            let dec = OpusAudioDecoder::try_new().unwrap();
            run_client(
                &cli_sock,
                cli_cfg,
                dec,
                cli_playback,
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
            cap1.push_pcm(&stereo_sine_frame(
                idx,
                FrameDuration::Ms20,
                440.0,
                14_000.0,
            ));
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
        let cap2 = Arc::new(MockCaptureFactory::new());
        let cap2_clone = Arc::clone(&cap2);
        let srv2_shut_clone = Arc::clone(&srv2_shut);
        let srv2_handle = thread::spawn(move || {
            run_server(
                listener2,
                ServerConfig::default(),
                cap2_clone.as_ref(),
                &OpusAudioEncoderFactory,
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
            cap2.push_pcm(&stereo_sine_frame(
                idx,
                FrameDuration::Ms20,
                550.0,
                14_000.0,
            ));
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
}
