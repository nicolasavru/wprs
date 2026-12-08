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

use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::thread;

use nix::sys::eventfd::EfdFlags;
use nix::sys::eventfd::EventFd;

use super::*;
use crate::codec::pcm_i16_to_s16le_bytes;
use crate::codec::s16le_bytes_to_pcm_i16;
use crate::protocol::MONO_FRAME_PCM_BYTES;
use crate::protocol::read_frame;
use crate::protocol::read_header;
use crate::protocol::write_frame;
use crate::protocol::write_header;

struct RecordingDecoder {
    layout: ChannelLayout,
    packets_decoded: usize,
    fec_decoded: usize,
    plc_decoded: usize,
    resets: usize,
}

impl RecordingDecoder {
    fn new(layout: ChannelLayout) -> Self {
        Self {
            layout,
            packets_decoded: 0,
            fec_decoded: 0,
            plc_decoded: 0,
            resets: 0,
        }
    }
}

impl AudioDecoder for RecordingDecoder {
    fn layout(&self) -> ChannelLayout {
        self.layout
    }

    fn decode_packet(&mut self, packet: &[u8], out: &mut [i16]) -> Result<()> {
        assert_eq!(out.len(), self.layout.frame_samples());
        self.packets_decoded += 1;
        let val = i16::from_be_bytes([packet[0], packet[1]]);
        out.fill(val);
        Ok(())
    }

    fn decode_fec(&mut self, next_packet: &[u8], out: &mut [i16]) -> Result<()> {
        assert_eq!(out.len(), self.layout.frame_samples());
        self.fec_decoded += 1;
        let val = i16::from_be_bytes([next_packet[0], next_packet[1]]);
        out.fill(val);
        Ok(())
    }

    fn decode_plc(&mut self, out: &mut [i16]) -> Result<()> {
        assert_eq!(out.len(), self.layout.frame_samples());
        self.plc_decoded += 1;
        out.fill(5000);
        Ok(())
    }

    fn reset(&mut self) -> Result<()> {
        self.resets += 1;
        Ok(())
    }
}

struct RecordingPlayback {
    layout: ChannelLayout,
    active: bool,
    frames: Vec<i16>,
    pauses: usize,
}

impl RecordingPlayback {
    fn new(layout: ChannelLayout) -> Self {
        Self {
            layout,
            active: false,
            frames: Vec::new(),
            pauses: 0,
        }
    }
}

impl AudioPlayback for RecordingPlayback {
    fn layout(&self) -> ChannelLayout {
        self.layout
    }

    fn write_frame(&mut self, pcm: &[i16]) -> Result<()> {
        assert_eq!(pcm.len(), self.layout.frame_samples());
        self.active = true;
        self.frames.push(pcm[0]);
        Ok(())
    }

    fn pause_idle(&mut self) -> Result<()> {
        if self.active {
            self.active = false;
            self.pauses += 1;
        }
        Ok(())
    }

    fn is_active(&self) -> bool {
        self.active
    }
}

struct MockMonoCapture {
    rx: UnixStream,
    buf: [u8; MONO_FRAME_PCM_BYTES],
    filled: usize,
    active_count: Arc<AtomicUsize>,
}

impl AudioCapture for MockMonoCapture {
    fn layout(&self) -> ChannelLayout {
        ChannelLayout::Mono
    }

    fn poll_fd(&self) -> BorrowedFd<'_> {
        self.rx.as_fd()
    }

    fn try_read_frame(&mut self, out: &mut [i16]) -> io::Result<CaptureRead> {
        assert_eq!(out.len(), MONO_FRAME_SAMPLES);
        loop {
            match self.rx.read(&mut self.buf[self.filled..]) {
                Ok(0) => return Ok(CaptureRead::Eof),
                Ok(n) => {
                    self.filled += n;
                    if self.filled == MONO_FRAME_PCM_BYTES {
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

impl Drop for MockMonoCapture {
    fn drop(&mut self) {
        self.active_count.fetch_sub(1, Ordering::SeqCst);
    }
}

struct MockMonoEncoder;

impl AudioEncoder for MockMonoEncoder {
    fn layout(&self) -> ChannelLayout {
        ChannelLayout::Mono
    }

    fn encode_frame(&mut self, pcm: &[i16]) -> Result<Vec<u8>> {
        assert_eq!(pcm.len(), MONO_FRAME_SAMPLES);
        Ok(pcm[0].to_be_bytes().to_vec())
    }

    fn reset(&mut self) -> Result<()> {
        Ok(())
    }
}

struct MockMicInputFactory {
    opens: Arc<AtomicUsize>,
    active_count: Arc<AtomicUsize>,
    writers: Arc<Mutex<Vec<Option<UnixStream>>>>,
}

impl MockMicInputFactory {
    fn new() -> Self {
        Self {
            opens: Arc::new(AtomicUsize::new(0)),
            active_count: Arc::new(AtomicUsize::new(0)),
            writers: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn push_frame(&self, sample_val: i16) {
        let pcm = [sample_val; MONO_FRAME_SAMPLES];
        let mut raw = [0u8; MONO_FRAME_PCM_BYTES];
        pcm_i16_to_s16le_bytes(&pcm, &mut raw);
        let mut guard = self.writers.lock().unwrap();
        let writer = guard
            .last_mut()
            .and_then(Option::as_mut)
            .expect("active mic writer");
        writer.write_all(&raw).unwrap();
    }

    fn close_current_writer(&self) {
        let mut guard = self.writers.lock().unwrap();
        if let Some(slot) = guard.last_mut() {
            slot.take();
        }
    }
}

impl MicInputFactory for MockMicInputFactory {
    type Capture = MockMonoCapture;
    type Encoder = MockMonoEncoder;

    fn open_capture(&self) -> Result<Self::Capture> {
        let (rx, tx) = UnixStream::pair()?;
        rx.set_nonblocking(true)?;
        self.opens.fetch_add(1, Ordering::SeqCst);
        self.active_count.fetch_add(1, Ordering::SeqCst);
        self.writers.lock().unwrap().push(Some(tx));
        Ok(MockMonoCapture {
            rx,
            buf: [0u8; MONO_FRAME_PCM_BYTES],
            filled: 0,
            active_count: Arc::clone(&self.active_count),
        })
    }

    fn create_encoder(&self, _bitrate_kbps: u16, _dtx_enabled: bool) -> Result<Self::Encoder> {
        Ok(MockMonoEncoder)
    }
}

#[test]
fn client_config_defaults_and_mic_input_factory_validation() {
    let cfg = ClientConfig::default();
    assert!(!cfg.mic_enabled);
    assert_eq!(cfg.mic_bitrate_kbps, DEFAULT_MIC_BITRATE_KBPS);
    assert!(cfg.mic_dtx);

    assert!(PulseCliMicInputFactory::try_new(None).is_ok());
    assert!(PulseCliMicInputFactory::try_new(Some("@DEFAULT_SOURCE@".to_string())).is_ok());
    assert!(PulseCliMicInputFactory::try_new(Some("bad device".to_string())).is_err());
}

#[test]
fn next_reconnect_backoff_doubles_and_caps() {
    let min = Duration::from_millis(200);
    let max = Duration::from_secs(5);
    assert_eq!(next_reconnect_backoff(min, max), Duration::from_millis(400));
    assert_eq!(
        next_reconnect_backoff(Duration::from_millis(400), max),
        Duration::from_millis(800),
    );
    assert_eq!(
        next_reconnect_backoff(Duration::from_millis(3200), max),
        Duration::from_secs(5),
    );
    assert_eq!(next_reconnect_backoff(max, max), max);
}

#[test]
fn playout_driver_pauses_on_extended_dtx_silence_and_resumes_cleanly() {
    for layout in [ChannelLayout::Stereo, ChannelLayout::Mono] {
        let mut driver = PlayoutDriver::new(
            JitterBuffer::new(JitterConfig::try_new(2, 6, 2, 3).unwrap()),
            RecordingDecoder::new(layout),
            RecordingPlayback::new(layout),
            3, // pause after 3 consecutive silence frames
            "test-playout",
        );

        // Starts parked idle without opening playback.
        assert!(driver.is_parked_idle());
        driver.tick_once();
        assert!(!driver.playback.is_active());

        // Push 2 audio frames + explicit DTX silence marker.
        driver
            .jitter
            .push_audio(0, 100i16.to_be_bytes().to_vec(), Duration::from_millis(0));
        driver
            .jitter
            .push_audio(1, 200i16.to_be_bytes().to_vec(), Duration::from_millis(20));
        driver.jitter.push_silence(2, Duration::from_millis(40));

        driver.tick_once(); // plays 100
        driver.tick_once(); // plays 200
        assert!(driver.playback.is_active());
        assert_eq!(driver.playback.frames, vec![100, 200]);

        // First 2 silence frames write zeros while active; 3rd triggers pause_idle + decoder reset!
        driver.tick_once();
        driver.tick_once();
        assert!(driver.playback.is_active());
        driver.tick_once();
        assert!(!driver.playback.is_active());
        assert!(driver.is_parked_idle());
        assert_eq!(driver.playback.pauses, 1);
        assert_eq!(driver.decoder.resets, 1);
        assert_eq!(driver.decoder.plc_decoded, 0);

        // Resume after DTX silence with new talkspurt.
        driver.jitter.push_audio(
            50,
            300i16.to_be_bytes().to_vec(),
            Duration::from_millis(1000),
        );
        driver.jitter.push_audio(
            51,
            400i16.to_be_bytes().to_vec(),
            Duration::from_millis(1020),
        );
        driver.tick_once();
        driver.tick_once();
        assert!(driver.playback.is_active());
        assert_eq!(driver.playback.frames, vec![100, 200, 0, 0, 300, 400]);
        assert_eq!(driver.decoder.plc_decoded, 0);
    }
}

#[test]
fn playout_driver_fades_out_plc_and_pauses_on_sustained_stall() {
    let mut driver = PlayoutDriver::new(
        JitterBuffer::new(JitterConfig::try_new(2, 6, 2, 2).unwrap()),
        RecordingDecoder::new(ChannelLayout::Stereo),
        RecordingPlayback::new(ChannelLayout::Stereo),
        2,
        "test-plc",
    );

    driver
        .jitter
        .push_audio(0, 1000i16.to_be_bytes().to_vec(), Duration::from_millis(0));
    driver
        .jitter
        .push_audio(1, 1000i16.to_be_bytes().to_vec(), Duration::from_millis(20));

    driver.tick_once(); // seq 0
    driver.tick_once(); // seq 1
    // 2 full PLC frames (consecutive_plc 1, 2) + 1 fade-out frame (3) -> 3 PLC calls.
    driver.tick_once();
    driver.tick_once();
    driver.tick_once();
    assert_eq!(driver.decoder.plc_decoded, 3);

    // Subsequent lost frames skip decode_plc and pause playback cleanly!
    driver.tick_once(); // silence 1
    driver.tick_once(); // silence 2 -> pause_idle
    assert_eq!(driver.decoder.plc_decoded, 3);
    assert!(!driver.playback.is_active());
    assert_eq!(driver.playback.pauses, 1);
}

#[cfg_attr(miri, ignore)]
#[test]
fn client_mic_disabled_by_default_and_server_decline_never_opens_local_mic() {
    // Case 1: mic_enabled=false never requests mic or opens factory even if server sets flag.
    let (mut srv1, cli1) = UnixStream::pair().unwrap();
    let shut1 = Arc::new(
        EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC).unwrap(),
    );
    let mic_factory1 = Arc::new(MockMicInputFactory::new());
    let mf1 = Arc::clone(&mic_factory1);
    let s1 = Arc::clone(&shut1);
    let h1 = thread::spawn(move || {
        let mut dec = RecordingDecoder::new(ChannelLayout::Stereo);
        let mut pb = RecordingPlayback::new(ChannelLayout::Stereo);
        run_client_on_stream(
            cli1,
            ClientConfig::default(),
            &mut dec,
            &mut pb,
            Some(mf1.as_ref()),
            s1.as_fd(),
        )
        .unwrap()
    });

    srv1.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    read_header(&mut srv1).unwrap();
    assert_eq!(
        read_frame(&mut srv1).unwrap(),
        Frame::ClientHello {
            requested_bitrate_kbps: None,
            requested_dtx: None,
            flags: 0,
        },
    );
    write_header(&mut srv1).unwrap();
    write_frame(
        &mut srv1,
        &Frame::ServerHello {
            sample_rate: SAMPLE_RATE,
            channels: STEREO_CHANNELS,
            frame_samples: FRAME_SAMPLES_PER_CH as u16,
            bitrate_bps: 128_000,
            dtx_enabled: true,
            flags: HELLO_FLAG_MIC_ENABLED,
        },
    )
    .unwrap();
    write_frame(&mut srv1, &Frame::Ping).unwrap();
    assert_eq!(read_frame(&mut srv1).unwrap(), Frame::Pong);
    assert_eq!(mic_factory1.opens.load(Ordering::SeqCst), 0);
    shut1.write(1).unwrap();
    assert_eq!(h1.join().unwrap(), SessionOutcome::Shutdown);

    // Case 2: mic_enabled=true requests HELLO_FLAG_MIC_ENABLED, server declines (flags=0):
    // client keeps playback working and never opens local mic capture.
    let (mut srv2, cli2) = UnixStream::pair().unwrap();
    let shut2 = Arc::new(
        EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC).unwrap(),
    );
    let mic_factory2 = Arc::new(MockMicInputFactory::new());
    let mf2 = Arc::clone(&mic_factory2);
    let s2 = Arc::clone(&shut2);
    let cfg2 = ClientConfig {
        mic_enabled: true,
        ..ClientConfig::default()
    };
    let h2 = thread::spawn(move || {
        let mut dec = RecordingDecoder::new(ChannelLayout::Stereo);
        let mut pb = RecordingPlayback::new(ChannelLayout::Stereo);
        run_client_on_stream(
            cli2,
            cfg2,
            &mut dec,
            &mut pb,
            Some(mf2.as_ref()),
            s2.as_fd(),
        )
        .unwrap()
    });

    srv2.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    read_header(&mut srv2).unwrap();
    assert_eq!(
        read_frame(&mut srv2).unwrap(),
        Frame::ClientHello {
            requested_bitrate_kbps: None,
            requested_dtx: None,
            flags: HELLO_FLAG_MIC_ENABLED,
        },
    );
    write_header(&mut srv2).unwrap();
    write_frame(
        &mut srv2,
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
    write_frame(&mut srv2, &Frame::Ping).unwrap();
    assert_eq!(read_frame(&mut srv2).unwrap(), Frame::Pong);
    assert_eq!(mic_factory2.opens.load(Ordering::SeqCst), 0);
    shut2.write(1).unwrap();
    assert_eq!(h2.join().unwrap(), SessionOutcome::Shutdown);
}

#[cfg_attr(miri, ignore)]
#[test]
fn client_mic_streams_recovers_after_unplug_eof_and_drops_on_shutdown() {
    let (mut srv, cli) = UnixStream::pair().unwrap();
    let shut = Arc::new(
        EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC).unwrap(),
    );
    let mic_factory = Arc::new(MockMicInputFactory::new());
    let mf = Arc::clone(&mic_factory);
    let s = Arc::clone(&shut);
    let cfg = ClientConfig {
        mic_enabled: true,
        mic_retry_interval: Duration::from_millis(60),
        mic_suspend_timeout: Duration::from_secs(10),
        ..ClientConfig::default()
    };

    let handle = thread::spawn(move || {
        let mut dec = RecordingDecoder::new(ChannelLayout::Stereo);
        let mut pb = RecordingPlayback::new(ChannelLayout::Stereo);
        run_client_on_stream(cli, cfg, &mut dec, &mut pb, Some(mf.as_ref()), s.as_fd()).unwrap()
    });

    srv.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    read_header(&mut srv).unwrap();
    assert_eq!(
        read_frame(&mut srv).unwrap(),
        Frame::ClientHello {
            requested_bitrate_kbps: None,
            requested_dtx: None,
            flags: HELLO_FLAG_MIC_ENABLED,
        },
    );
    write_header(&mut srv).unwrap();
    write_frame(
        &mut srv,
        &Frame::ServerHello {
            sample_rate: SAMPLE_RATE,
            channels: STEREO_CHANNELS,
            frame_samples: FRAME_SAMPLES_PER_CH as u16,
            bitrate_bps: 128_000,
            dtx_enabled: true,
            flags: HELLO_FLAG_MIC_ENABLED,
        },
    )
    .unwrap();

    // Wait for initial mic open and stream one frame.
    let deadline = Instant::now() + Duration::from_secs(3);
    while mic_factory.opens.load(Ordering::SeqCst) < 1 {
        assert!(Instant::now() < deadline, "timed out waiting for mic open");
        thread::sleep(Duration::from_millis(10));
    }
    mic_factory.push_frame(1234);
    assert_eq!(
        read_frame(&mut srv).unwrap(),
        Frame::AudioPacket {
            stream_id: STREAM_MIC,
            seq: 0,
            timestamp_samples: 0,
            opus_data: 1234i16.to_be_bytes().to_vec(),
        },
    );

    // Simulate local mic unplug (EOF): client must emit STREAM_MIC Silence,
    // keep playback/control alive, and reopen mic after retry cooldown!
    mic_factory.close_current_writer();
    assert_eq!(
        read_frame(&mut srv).unwrap(),
        Frame::Silence {
            stream_id: STREAM_MIC,
            seq: 1,
            timestamp_samples: 960,
        },
    );

    // Control Ping/Pong still works while mic is waiting to reopen.
    write_frame(&mut srv, &Frame::Ping).unwrap();
    assert_eq!(read_frame(&mut srv).unwrap(), Frame::Pong);

    // Wait for bounded reopen (hot-replug).
    let deadline = Instant::now() + Duration::from_secs(3);
    while mic_factory.opens.load(Ordering::SeqCst) < 2 {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for mic reopen"
        );
        thread::sleep(Duration::from_millis(10));
    }
    mic_factory.push_frame(4321);
    assert_eq!(
        read_frame(&mut srv).unwrap(),
        Frame::AudioPacket {
            stream_id: STREAM_MIC,
            seq: 2,
            timestamp_samples: 1920,
            opus_data: 4321i16.to_be_bytes().to_vec(),
        },
    );

    // On shutdown, active mic capture must drop to 0 immediately.
    shut.write(1).unwrap();
    assert_eq!(handle.join().unwrap(), SessionOutcome::Shutdown);
    assert_eq!(mic_factory.active_count.load(Ordering::SeqCst), 0);
}
