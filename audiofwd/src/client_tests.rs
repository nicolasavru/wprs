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
use crate::protocol::FRAME_SAMPLES_PER_CH;
use crate::protocol::read_frame;
use crate::protocol::read_header;
use crate::protocol::write_frame;
use crate::protocol::write_header;

#[derive(Default)]
struct RecordingDecoder {
    packets_decoded: usize,
    fec_decoded: usize,
    plc_decoded: usize,
    resets: usize,
}

impl AudioDecoder for RecordingDecoder {
    fn layout(&self) -> ChannelLayout {
        ChannelLayout::Stereo
    }

    fn decode_packet(&mut self, packet: &[u8], out: &mut [i16]) -> Result<()> {
        self.packets_decoded += 1;
        let val = i16::from_be_bytes([packet[0], packet[1]]);
        out.fill(val);
        Ok(())
    }

    fn decode_fec(&mut self, next_packet: &[u8], out: &mut [i16]) -> Result<()> {
        self.fec_decoded += 1;
        let val = i16::from_be_bytes([next_packet[0], next_packet[1]]);
        out.fill(val);
        Ok(())
    }

    fn decode_plc(&mut self, out: &mut [i16]) -> Result<()> {
        self.plc_decoded += 1;
        out.fill(5000);
        Ok(())
    }

    fn reset(&mut self) -> Result<()> {
        self.resets += 1;
        Ok(())
    }
}

#[derive(Default)]
struct RecordingPlayback {
    active: bool,
    first_samples: Vec<i16>,
    tail_samples: Vec<i16>,
    pauses: usize,
}

impl AudioPlayback for RecordingPlayback {
    fn layout(&self) -> ChannelLayout {
        ChannelLayout::Stereo
    }

    fn write_frame(&mut self, pcm: &[i16]) -> Result<()> {
        self.active = true;
        self.first_samples.push(pcm[0]);
        self.tail_samples.push(*pcm.last().unwrap());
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

struct MockMicCapture {
    rx: UnixStream,
    buf: Vec<u8>,
    filled: usize,
    active_count: Arc<AtomicUsize>,
}

impl AudioCapture for MockMicCapture {
    fn layout(&self) -> ChannelLayout {
        ChannelLayout::Mono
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

impl Drop for MockMicCapture {
    fn drop(&mut self) {
        self.active_count.fetch_sub(1, Ordering::SeqCst);
    }
}

struct MockMonoEncoder {
    frame_samples: usize,
}

impl AudioEncoder for MockMonoEncoder {
    fn layout(&self) -> ChannelLayout {
        ChannelLayout::Mono
    }

    fn frame_samples(&self) -> usize {
        self.frame_samples
    }

    fn encode_frame(&mut self, pcm: &[i16], out: &mut Vec<u8>) -> Result<()> {
        out.clear();
        out.extend_from_slice(&pcm[0].to_be_bytes());
        Ok(())
    }

    fn reset(&mut self) -> Result<()> {
        Ok(())
    }
}

struct MockMicInputFactory {
    opens: Arc<AtomicUsize>,
    active_count: Arc<AtomicUsize>,
    writers: Arc<Mutex<Vec<(UnixStream, FrameDuration)>>>,
}

impl MockMicInputFactory {
    fn new() -> Self {
        Self {
            opens: Arc::new(AtomicUsize::new(0)),
            active_count: Arc::new(AtomicUsize::new(0)),
            writers: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn push_sample(&self, val: i16) {
        let mut guard = self.writers.lock().unwrap();
        let (tx, dur) = guard.last_mut().expect("active mic writer");
        let pcm = vec![val; dur.mono_samples()];
        let mut raw = vec![0u8; dur.mono_pcm_bytes()];
        pcm_i16_to_s16le_bytes(&pcm, &mut raw);
        tx.write_all(&raw).unwrap();
    }

    fn unplug_current(&self) {
        self.writers.lock().unwrap().pop();
    }
}

impl MicInputFactory for MockMicInputFactory {
    type Capture = MockMicCapture;
    type Encoder = MockMonoEncoder;

    fn open_capture(&self, frame_duration: FrameDuration) -> Result<Self::Capture> {
        let (rx, tx) = UnixStream::pair()?;
        rx.set_nonblocking(true)?;
        self.opens.fetch_add(1, Ordering::SeqCst);
        self.active_count.fetch_add(1, Ordering::SeqCst);
        self.writers.lock().unwrap().push((tx, frame_duration));
        Ok(MockMicCapture {
            rx,
            buf: vec![0u8; frame_duration.mono_pcm_bytes()],
            filled: 0,
            active_count: Arc::clone(&self.active_count),
        })
    }

    fn create_encoder(
        &self,
        _bitrate_kbps: u16,
        _dtx_enabled: bool,
        frame_duration: FrameDuration,
    ) -> Result<Self::Encoder> {
        Ok(MockMonoEncoder {
            frame_samples: frame_duration.mono_samples(),
        })
    }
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
fn playout_driver_pauses_on_extended_dtx_silence_and_fades_in_on_resume() {
    let mut driver = PlayoutDriver::new(
        JitterBuffer::new(JitterConfig::try_new(2, 6, 2, 3).unwrap()),
        RecordingDecoder::default(),
        RecordingPlayback::default(),
        FrameDuration::Ms20,
        3,
        "playback",
    );

    assert!(driver.is_parked_idle());
    driver.tick_once();
    assert!(!driver.playback.is_active());

    driver
        .jitter
        .push_audio(0, 1000i16.to_be_bytes().to_vec(), Duration::from_millis(0));
    driver
        .jitter
        .push_audio(1, 2000i16.to_be_bytes().to_vec(), Duration::from_millis(20));
    driver.jitter.push_silence(2, Duration::from_millis(40));

    driver.tick_once();
    driver.tick_once();
    assert!(driver.playback.is_active());
    assert!(
        driver.playback.first_samples[0] < 50,
        "first resumed frame must start with smooth fade-in ramp, got {}",
        driver.playback.first_samples[0],
    );
    assert_eq!(driver.playback.first_samples[1], 2000);
    assert_eq!(driver.playback.tail_samples, vec![1000, 2000]);

    driver.tick_once();
    driver.tick_once();
    assert!(driver.playback.is_active());
    driver.tick_once();
    assert!(!driver.playback.is_active());
    assert!(driver.is_parked_idle());
    assert_eq!(driver.playback.pauses, 1);
    assert_eq!(driver.decoder.resets, 1);
    assert_eq!(driver.decoder.plc_decoded, 0);

    driver.jitter.push_audio(
        50,
        3000i16.to_be_bytes().to_vec(),
        Duration::from_millis(1000),
    );
    driver.jitter.push_audio(
        51,
        4000i16.to_be_bytes().to_vec(),
        Duration::from_millis(1020),
    );
    driver.tick_once();
    driver.tick_once();
    assert!(driver.playback.is_active());
    assert!(
        driver.playback.first_samples[4] < 50,
        "post-DTX resume frame must fade in cleanly, got {}",
        driver.playback.first_samples[4],
    );
    assert_eq!(
        driver.playback.tail_samples,
        vec![1000, 2000, 0, 0, 3000, 4000],
    );
    assert_eq!(driver.decoder.plc_decoded, 0);
}

#[test]
fn playout_driver_fades_out_plc_and_pauses_on_sustained_stall() {
    let mut driver = PlayoutDriver::new(
        JitterBuffer::new(JitterConfig::try_new(2, 6, 2, 2).unwrap()),
        RecordingDecoder::default(),
        RecordingPlayback::default(),
        FrameDuration::Ms20,
        2,
        "playback",
    );

    driver
        .jitter
        .push_audio(0, 1000i16.to_be_bytes().to_vec(), Duration::from_millis(0));
    driver
        .jitter
        .push_audio(1, 1000i16.to_be_bytes().to_vec(), Duration::from_millis(20));

    driver.tick_once();
    driver.tick_once();
    driver.tick_once();
    driver.tick_once();
    driver.tick_once();
    assert_eq!(driver.decoder.plc_decoded, 3);

    driver.tick_once();
    driver.tick_once();
    assert_eq!(driver.decoder.plc_decoded, 3);
    assert!(!driver.playback.is_active());
    assert_eq!(driver.playback.pauses, 1);
}

#[cfg_attr(miri, ignore)]
#[test]
fn client_mic_unplug_recovers_after_cooldown_and_drops_capture_on_shutdown() {
    let (mut server_stream, client_stream) = UnixStream::pair().unwrap();
    server_stream
        .set_read_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    let shutdown = Arc::new(
        EventFd::from_value_and_flags(0, EfdFlags::EFD_NONBLOCK | EfdFlags::EFD_CLOEXEC).unwrap(),
    );
    let mic_factory = Arc::new(MockMicInputFactory::new());
    let cli_mic = Arc::clone(&mic_factory);
    let cli_shut = Arc::clone(&shutdown);
    let cfg = ClientConfig {
        mic_enabled: true,
        mic_retry_interval: Duration::from_millis(60),
        reconnect: false,
        ..ClientConfig::default()
    };

    let cli_handle = thread::spawn(move || {
        let mut dec = RecordingDecoder::default();
        let mut pb = RecordingPlayback::default();
        run_client_on_stream(
            client_stream,
            &cfg,
            &mut dec,
            &mut pb,
            Some(cli_mic.as_ref()),
            cli_shut.as_fd(),
        )
        .unwrap()
    });

    read_header(&mut server_stream).unwrap();
    assert!(matches!(
        read_frame(&mut server_stream).unwrap(),
        Frame::ClientHello {
            flags: HELLO_FLAG_MIC_ENABLED,
            ..
        }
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
            flags: HELLO_FLAG_MIC_ENABLED,
        },
    )
    .unwrap();

    // Wait for initial mic open, push a frame above mic DTX threshold, then unplug.
    let deadline = BootTime::now() + Duration::from_secs(2);
    while mic_factory.opens.load(Ordering::SeqCst) < 1 {
        assert!(BootTime::now() < deadline, "mic capture did not open");
        thread::sleep(Duration::from_millis(5));
    }
    mic_factory.push_sample(3000);
    assert!(matches!(
        read_frame(&mut server_stream).unwrap(),
        Frame::AudioPacket {
            stream_id: STREAM_MIC,
            seq: 0,
            ..
        }
    ));

    // Simulate unplug/EOF -> client emits Silence and reopens after 60 ms cooldown!
    mic_factory.unplug_current();
    assert!(matches!(
        read_frame(&mut server_stream).unwrap(),
        Frame::Silence {
            stream_id: STREAM_MIC,
            ..
        }
    ));
    let deadline = BootTime::now() + Duration::from_secs(2);
    while mic_factory.opens.load(Ordering::SeqCst) < 2 {
        assert!(BootTime::now() < deadline, "mic capture did not reopen");
        thread::sleep(Duration::from_millis(10));
    }
    mic_factory.push_sample(4000);
    assert!(matches!(
        read_frame(&mut server_stream).unwrap(),
        Frame::AudioPacket {
            stream_id: STREAM_MIC,
            ..
        }
    ));

    shutdown.write(1).unwrap();
    assert_eq!(cli_handle.join().unwrap(), SessionOutcome::Shutdown);
    assert_eq!(mic_factory.active_count.load(Ordering::SeqCst), 0);
}
