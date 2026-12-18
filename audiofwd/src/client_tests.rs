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

use super::*;

#[derive(Default)]
struct RecordingDecoder {
    packets_decoded: usize,
    fec_decoded: usize,
    plc_decoded: usize,
    resets: usize,
}

impl AudioDecoder for RecordingDecoder {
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
        3, // pause after 3 consecutive silence frames
        "playback",
    );

    // Starts parked idle without opening playback.
    assert!(driver.is_parked_idle());
    driver.tick_once();
    assert!(!driver.playback.is_active());

    // Push 2 audio frames + explicit DTX silence marker.
    driver
        .jitter
        .push_audio(0, 1000i16.to_be_bytes().to_vec(), Duration::from_millis(0));
    driver
        .jitter
        .push_audio(1, 2000i16.to_be_bytes().to_vec(), Duration::from_millis(20));
    driver.jitter.push_silence(2, Duration::from_millis(40));

    driver.tick_once(); // plays 1000 with clickless 4 ms fade-in
    driver.tick_once(); // plays 2000 at full gain
    assert!(driver.playback.is_active());
    assert!(
        driver.playback.first_samples[0] < 50,
        "first resumed frame must start with smooth fade-in ramp, got {}",
        driver.playback.first_samples[0],
    );
    assert_eq!(driver.playback.first_samples[1], 2000);
    assert_eq!(driver.playback.tail_samples, vec![1000, 2000]);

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

    // Resume after DTX silence with new talkspurt (also applies clickless fade-in!).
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
        vec![1000, 2000, 0, 0, 3000, 4000]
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
