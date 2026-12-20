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

use std::collections::VecDeque;
use std::io;
use std::io::ErrorKind;
use std::io::Read;
use std::io::Write;

use super::*;

struct ScriptedReader {
    steps: VecDeque<io::Result<Vec<u8>>>,
}

impl Read for ScriptedReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let Some(step) = self.steps.pop_front() else {
            return Ok(0);
        };
        match step {
            Ok(bytes) => {
                let n = bytes.len().min(buf.len());
                buf[..n].copy_from_slice(&bytes[..n]);
                if n < bytes.len() {
                    self.steps.push_front(Ok(bytes[n..].to_vec()));
                }
                Ok(n)
            },
            Err(err) => Err(err),
        }
    }
}

struct ScriptedWriter {
    max_write: usize,
    fail_with: Option<ErrorKind>,
    written: Vec<u8>,
    would_block_once: bool,
}

impl Write for ScriptedWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if let Some(kind) = self.fail_with {
            return Err(io::Error::new(kind, "injected failure"));
        }
        if self.would_block_once {
            self.would_block_once = false;
            return Err(io::Error::new(ErrorKind::WouldBlock, "eagain"));
        }
        let n = buf.len().min(self.max_write);
        self.written.extend_from_slice(&buf[..n]);
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn test_chunk_reader_state_boundaries_eintr_wouldblock_and_cap() {
    // 1. Empty EOF -> single empty_eof chunk.
    let mut state = ChunkReaderState::default();
    let mut chunks = Vec::new();
    assert_eq!(
        state.step(&mut &b""[..], 1024, 4, &mut |c| {
            chunks.push(c);
            true
        }),
        ReadStep::Done
    );
    assert_eq!(chunks, vec![DataToTransfer::empty_eof()]);

    // 2. Short reads + EINTR + WouldBlock resume cleanly to a single final chunk.
    let mut state = ChunkReaderState::default();
    let mut reader = ScriptedReader {
        steps: VecDeque::from([
            Ok(b"hello ".to_vec()),
            Err(io::Error::new(ErrorKind::Interrupted, "eintr")),
            Err(io::Error::new(ErrorKind::WouldBlock, "eagain")),
            Ok(b"world".to_vec()),
        ]),
    };
    let mut chunks = Vec::new();
    assert_eq!(
        state.step(&mut reader, 1024, 4, &mut |c| {
            chunks.push(c);
            true
        }),
        ReadStep::Continue {
            made_progress: true
        }
    );
    assert!(chunks.is_empty());
    assert_eq!(
        state.step(&mut reader, 1024, 4, &mut |c| {
            chunks.push(c);
            true
        }),
        ReadStep::Done
    );
    assert_eq!(
        chunks,
        vec![DataToTransfer::final_chunk(b"hello world".to_vec())]
    );

    // 3. Exact byte cap succeeds; 1 byte over cap returns CapExceeded + EOF.
    let mut state = ChunkReaderState::default();
    let exact = vec![0x41u8; 16];
    let mut chunks = Vec::new();
    assert_eq!(
        state.step(&mut exact.as_slice(), 16, 4, &mut |c| {
            chunks.push(c);
            true
        }),
        ReadStep::Done
    );
    assert_eq!(chunks, vec![DataToTransfer::final_chunk(exact)]);

    let mut state = ChunkReaderState::default();
    let over = vec![0x42u8; 17];
    let mut chunks = Vec::new();
    assert_eq!(
        state.step(&mut over.as_slice(), 16, 4, &mut |c| {
            chunks.push(c);
            true
        }),
        ReadStep::CapExceeded
    );
    assert_eq!(chunks, vec![DataToTransfer::empty_eof()]);
}

#[test]
fn test_write_queue_state_backpressure_caps_and_broken_pipe() {
    let mut q = WriteQueueState::default();
    q.push(DataToTransfer::chunk(b"abcdef".to_vec(), false), 16, 8)
        .unwrap();
    assert_eq!(
        q.push(DataToTransfer::chunk(b"123".to_vec(), false), 16, 8),
        Err(WriteLimitError::QueueCapExceeded)
    );
    assert_eq!(
        q.push(DataToTransfer::chunk(vec![0u8; 11], false), 16, 32),
        Err(WriteLimitError::TransferCapExceeded)
    );

    // Partial write + WouldBlock preserves front offset accurately.
    let mut w = ScriptedWriter {
        max_write: 2,
        fail_with: None,
        written: Vec::new(),
        would_block_once: true,
    };
    assert_eq!(
        q.drain(&mut w, 4),
        DrainOutcome::Blocked {
            made_progress: false
        }
    );
    assert_eq!(
        q.drain(&mut w, 4),
        DrainOutcome::Blocked {
            made_progress: true
        }
    );
    assert_eq!(w.written, b"abcd");
    assert_eq!(
        q.drain(&mut w, 4),
        DrainOutcome::DrainedWaitingForMore {
            made_progress: true
        }
    );
    assert_eq!(w.written, b"abcdef");

    // Final chunk drains and finishes cleanly.
    q.push(DataToTransfer::final_chunk(b"gh".to_vec()), 16, 8)
        .unwrap();
    assert_eq!(q.drain(&mut w, 16), DrainOutcome::Finished);
    assert_eq!(w.written, b"abcdefgh");

    // BrokenPipe finishes cleanly without error.
    let mut q2 = WriteQueueState::default();
    q2.push(DataToTransfer::chunk(b"xyz".to_vec(), false), 16, 8)
        .unwrap();
    let mut broken = ScriptedWriter {
        max_write: 16,
        fail_with: Some(ErrorKind::BrokenPipe),
        written: Vec::new(),
        would_block_once: false,
    };
    assert_eq!(q2.drain(&mut broken, 16), DrainOutcome::Finished);
}

struct TestPumpHost {
    pump: PipePump<Self>,
}

impl PipePumpHost for TestPumpHost {
    fn pipe_pump_mut(&mut self) -> &mut PipePump<Self> {
        &mut self.pump
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_pipe_pump_multichunk_roundtrip_over_256k_with_eagain_backpressure() {
    use std::cell::RefCell;
    use std::rc::Rc;

    use calloop::EventLoop;

    let mut event_loop: EventLoop<TestPumpHost> = EventLoop::try_new().unwrap();
    let mut host = TestPumpHost {
        pump: PipePump::new(event_loop.handle()),
    };

    // 300 KiB > 4x Linux 64 KiB pipe buffer, exercising `EAGAIN` backpressure
    // on both outbound read and inbound write on a single event-loop thread.
    let payload: Vec<u8> = (0..(300 * 1024 + 37))
        .map(|i: usize| (i.wrapping_mul(31) ^ (i >> 7)) as u8)
        .collect();

    let (src_r, src_w) = create_nonblocking_read_pipe().unwrap();
    let (dst_r, dst_w) = create_nonblocking_read_pipe().unwrap();
    set_nonblocking(src_w.as_fd()).unwrap();
    let mut src_writer = Some(File::from(src_w));
    let mut dst_reader = File::from(dst_r);

    let chunks: Rc<RefCell<Vec<DataToTransfer>>> = Rc::new(RefCell::new(Vec::new()));
    let chunks_out = Rc::clone(&chunks);
    host.pump.start_read(TransferId(1), src_r, move |chunk| {
        chunks_out.borrow_mut().push(chunk);
        true
    });
    host.pump.start_write(TransferId(2), dst_w);

    let mut written = 0usize;
    let mut received = Vec::with_capacity(payload.len());
    let mut dst_eof = false;
    let mut read_buf = [0u8; 16 * 1024];
    let mut chunk_count = 0usize;
    let deadline = Instant::now() + Duration::from_secs(10);

    while !dst_eof {
        assert!(
            Instant::now() < deadline,
            "timed out pumping 300 KiB roundtrip"
        );

        if let Some(file) = src_writer.as_mut() {
            loop {
                if written == payload.len() {
                    src_writer = None;
                    break;
                }
                match file.write(&payload[written..]) {
                    Ok(n) => written += n,
                    Err(err) if err.kind() == ErrorKind::WouldBlock => break,
                    Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                    Err(err) => panic!("unexpected src write error: {err}"),
                }
            }
        }

        event_loop
            .dispatch(Some(Duration::from_millis(2)), &mut host)
            .unwrap();

        for chunk in chunks.borrow_mut().drain(..) {
            assert!(chunk.data.len() <= DATA_TRANSFER_CHUNK_BYTES);
            chunk_count += 1;
            host.pump.push_chunk(TransferId(2), chunk);
        }

        loop {
            match dst_reader.read(&mut read_buf) {
                Ok(0) => {
                    dst_eof = true;
                    break;
                },
                Ok(n) => received.extend_from_slice(&read_buf[..n]),
                Err(err) if err.kind() == ErrorKind::WouldBlock => break,
                Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                Err(err) => panic!("unexpected dst read error: {err}"),
            }
        }
    }

    assert!(chunk_count >= 5, "expected >= 5 chunks, got {chunk_count}");
    assert_eq!(received, payload);
    assert!(host.pump.is_empty());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_pipe_pump_byte_cap_idle_timeout_epipe_and_cancel_on_drop() {
    use std::cell::RefCell;
    use std::rc::Rc;

    use calloop::EventLoop;

    let config = PipePumpConfig {
        max_transfer_bytes: 128 * 1024,
        max_queued_write_bytes: 128 * 1024,
        idle_timeout: Duration::from_millis(200),
        max_concurrent_transfers: DEFAULT_MAX_CONCURRENT_TRANSFERS,
    };
    let mut event_loop: EventLoop<TestPumpHost> = EventLoop::try_new().unwrap();
    let mut host = TestPumpHost {
        pump: PipePump::with_config(event_loop.handle(), config),
    };

    // 1. Outbound byte cap enforcement: writing > 128 KiB aborts cleanly with EOF.
    let (r_cap, w_cap) = create_nonblocking_read_pipe().unwrap();
    set_nonblocking(w_cap.as_fd()).unwrap();
    let mut w_cap_file = File::from(w_cap);
    let cap_chunks: Rc<RefCell<Vec<DataToTransfer>>> = Rc::new(RefCell::new(Vec::new()));
    let cap_chunks_cb = Rc::clone(&cap_chunks);
    host.pump.start_read(TransferId(10), r_cap, move |chunk| {
        cap_chunks_cb.borrow_mut().push(chunk);
        true
    });
    let big = vec![0xABu8; 200 * 1024];
    let mut sent = 0usize;
    let deadline = Instant::now() + Duration::from_secs(5);
    while host.pump.active_reader_count() > 0 {
        assert!(Instant::now() < deadline, "byte cap did not abort reader");
        while sent < big.len() {
            match w_cap_file.write(&big[sent..]) {
                Ok(n) => sent += n,
                Err(err) if err.kind() == ErrorKind::WouldBlock => break,
                Err(err) if err.kind() == ErrorKind::BrokenPipe => {
                    sent = big.len();
                    break;
                },
                Err(err) => panic!("unexpected error: {err}"),
            }
        }
        event_loop
            .dispatch(Some(Duration::from_millis(5)), &mut host)
            .unwrap();
    }
    let received_chunks = cap_chunks.borrow();
    assert!(received_chunks.last().is_some_and(|c| c.eof));
    let total_emitted: usize = received_chunks.iter().map(|c| c.data.len()).sum();
    assert!(
        total_emitted <= config.max_transfer_bytes,
        "emitted {total_emitted} > cap {}",
        config.max_transfer_bytes
    );

    // 2. Idle timeout aborts stalled reader (emitting EOF) and stalled writer (closing fd).
    let (r_idle, _w_idle_held_open) = create_nonblocking_read_pipe().unwrap();
    let idle_eof = Rc::new(RefCell::new(false));
    let idle_eof_cb = Rc::clone(&idle_eof);
    host.pump.start_read(TransferId(11), r_idle, move |chunk| {
        if chunk.eof {
            *idle_eof_cb.borrow_mut() = true;
        }
        true
    });

    let (r_write_idle, w_write_idle) = create_nonblocking_read_pipe().unwrap();
    host.pump.start_write(TransferId(12), w_write_idle);
    assert_eq!(host.pump.active_reader_count(), 1);
    assert_eq!(host.pump.active_writer_count(), 1);

    let timeout_deadline = Instant::now() + Duration::from_secs(5);
    while !host.pump.is_empty() {
        assert!(
            Instant::now() < timeout_deadline,
            "idle timeout did not clear stalled transfers"
        );
        event_loop
            .dispatch(Some(Duration::from_millis(25)), &mut host)
            .unwrap();
    }
    assert!(*idle_eof.borrow(), "timed-out reader must emit EOF");
    let mut got_idle = Vec::new();
    assert_eq!(
        File::from(r_write_idle).read_to_end(&mut got_idle).unwrap(),
        0
    );

    // 3. Early reader close (EPIPE) cleans up writer without corrupting other transfers.
    let (r_epipe, w_epipe) = create_nonblocking_read_pipe().unwrap();
    drop(r_epipe);
    let (r_ok, w_ok) = create_nonblocking_read_pipe().unwrap();
    host.pump.start_write(TransferId(20), w_epipe);
    host.pump.start_write(TransferId(21), w_ok);

    host.pump.push_chunk(
        TransferId(20),
        DataToTransfer::chunk(vec![0x55; 1024], false),
    );
    // Stale/closed transfer ID chunks are dropped cleanly.
    host.pump
        .push_chunk(TransferId(20), DataToTransfer::empty_eof());
    host.pump.push_chunk(
        TransferId(999),
        DataToTransfer::final_chunk(b"stale".to_vec()),
    );
    assert_eq!(host.pump.active_writer_count(), 1);

    host.pump.push_chunk(
        TransferId(21),
        DataToTransfer::final_chunk(b"intact".to_vec()),
    );
    assert!(host.pump.is_empty());
    let mut got_ok = Vec::new();
    File::from(r_ok).read_to_end(&mut got_ok).unwrap();
    assert_eq!(got_ok, b"intact");

    // 4. Pipe-to-pipe relay roundtrip over > 256 KiB and cancellation on drop.
    let (rel_src_r, rel_src_w) = create_nonblocking_read_pipe().unwrap();
    let (rel_dst_r, rel_dst_w) = create_nonblocking_read_pipe().unwrap();
    set_nonblocking(rel_src_w.as_fd()).unwrap();
    let mut rel_src_file = Some(File::from(rel_src_w));
    let mut rel_dst_file = File::from(rel_dst_r);
    let relay_payload: Vec<u8> = (0..(96 * 1024 + 13))
        .map(|i: usize| (i.wrapping_mul(17) & 0xFF) as u8)
        .collect();
    host.pump.start_relay(rel_src_r, rel_dst_w);
    assert_eq!(host.pump.active_relay_count(), 1);

    let mut r_written = 0usize;
    let mut r_got = Vec::new();
    let mut r_eof = false;
    let mut tmp = [0u8; 8192];
    let relay_deadline = Instant::now() + Duration::from_secs(5);
    while !r_eof {
        assert!(Instant::now() < relay_deadline, "pipe relay timed out");
        if let Some(f) = rel_src_file.as_mut() {
            loop {
                if r_written == relay_payload.len() {
                    rel_src_file = None;
                    break;
                }
                match f.write(&relay_payload[r_written..]) {
                    Ok(n) => r_written += n,
                    Err(err) if err.kind() == ErrorKind::WouldBlock => break,
                    Err(err) => panic!("relay src write error: {err}"),
                }
            }
        }
        event_loop
            .dispatch(Some(Duration::from_millis(2)), &mut host)
            .unwrap();
        loop {
            match rel_dst_file.read(&mut tmp) {
                Ok(0) => {
                    r_eof = true;
                    break;
                },
                Ok(n) => r_got.extend_from_slice(&tmp[..n]),
                Err(err) if err.kind() == ErrorKind::WouldBlock => break,
                Err(err) => panic!("relay dst read error: {err}"),
            }
        }
    }
    assert_eq!(r_got, relay_payload);
    assert!(host.pump.is_empty());

    // 5. Dropping PipePump cancels active writers and closes their fds immediately.
    let (r_drop, w_drop) = create_nonblocking_read_pipe().unwrap();
    host.pump.start_write(TransferId(30), w_drop);
    drop(host);
    let mut got_drop = Vec::new();
    assert_eq!(File::from(r_drop).read_to_end(&mut got_drop).unwrap(), 0);
}

#[test]
fn test_chunk_reader_state_wan_16k_cap_and_mid_transfer_shrink() {
    assert_eq!(WAN_DATA_TRANSFER_CHUNK_BYTES, 16 * 1024);
    assert_eq!(DATA_TRANSFER_CHUNK_BYTES, 64 * 1024);
    // Keep the exact 1:4 WAN:LAN ratio and 2.5x / 1.25x payload sizes while
    // staying well under the per-test Miri budget.
    #[cfg(miri)]
    let (wan_cap, lan_cap, part1_len, part2_len) = (128usize, 512usize, 320usize, 160usize);
    #[cfg(not(miri))]
    let (wan_cap, lan_cap, part1_len, part2_len) = (
        WAN_DATA_TRANSFER_CHUNK_BYTES,
        DATA_TRANSFER_CHUNK_BYTES,
        40 * 1024,
        20 * 1024,
    );

    let reassemble = |chunks: Vec<DataToTransfer>| -> Vec<u8> {
        let mut out = Vec::with_capacity(chunks.iter().map(|c| c.data.len()).sum());
        for chunk in chunks {
            out.extend_from_slice(&chunk.data);
        }
        out
    };

    // 1. Steady WAN cap splits a 2.5-chunk payload into 1 + 1 + 0.5 chunks.
    let payload: Vec<u8> = (0..part1_len).map(|i| (i % 251) as u8).collect();
    let mut reader = ScriptedReader {
        steps: VecDeque::from([Ok(payload.clone())]),
    };
    let mut state = ChunkReaderState::default();
    let mut chunks = Vec::new();
    assert_eq!(
        state.step_with_chunk_bytes(&mut reader, 1024 * 1024, 8, wan_cap, &mut |c| {
            chunks.push(c);
            true
        }),
        ReadStep::Done
    );
    let sizes: Vec<usize> = chunks.iter().map(|c| c.data.len()).collect();
    assert_eq!(sizes, vec![wan_cap, wan_cap, part1_len - 2 * wan_cap]);
    assert_eq!(reassemble(chunks), payload);

    // 2. Mid-transfer shrink from LAN to WAN cap after 2.5 WAN chunks are
    //    already buffered emits without losing or reordering bytes.
    let tail: Vec<u8> = (0..part2_len).map(|i| ((i * 7) % 251) as u8).collect();
    let mut expected = payload.clone();
    expected.extend_from_slice(&tail);
    let mut reader = ScriptedReader {
        steps: VecDeque::from([
            Ok(payload),
            Err(io::Error::new(ErrorKind::WouldBlock, "eagain")),
            Ok(tail),
        ]),
    };
    let mut state = ChunkReaderState::default();
    let mut chunks = Vec::new();
    assert_eq!(
        state.step_with_chunk_bytes(&mut reader, 1024 * 1024, 8, lan_cap, &mut |c| {
            chunks.push(c);
            true
        }),
        ReadStep::Continue {
            made_progress: true
        }
    );
    assert!(chunks.is_empty());
    loop {
        let step = state.step_with_chunk_bytes(&mut reader, 1024 * 1024, 2, wan_cap, &mut |c| {
            chunks.push(c);
            true
        });
        if step == ReadStep::Done {
            break;
        }
    }
    assert!(
        chunks.iter().all(|c| c.data.len() <= wan_cap),
        "expected every chunk <= {wan_cap} bytes after shrink, got {:?}",
        chunks.iter().map(|c| c.data.len()).collect::<Vec<_>>()
    );
    assert_eq!(reassemble(chunks), expected);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_pipe_pump_max_concurrent_transfers_cap() {
    use std::cell::RefCell;
    use std::rc::Rc;

    use calloop::EventLoop;

    assert_eq!(
        PipePumpConfig::default().max_concurrent_transfers,
        DEFAULT_MAX_CONCURRENT_TRANSFERS
    );

    let config = PipePumpConfig {
        max_concurrent_transfers: 3,
        ..PipePumpConfig::default()
    };
    let mut event_loop: EventLoop<TestPumpHost> = EventLoop::try_new().unwrap();
    let mut host = TestPumpHost {
        pump: PipePump::with_config(event_loop.handle(), config),
    };
    assert_eq!(host.pump.active_transfer_count(), 0);

    // Fill all 3 slots across readers, writers, and relays combined.
    let (r1, _w1_held) = create_nonblocking_read_pipe().unwrap();
    let (r2, w2) = create_nonblocking_read_pipe().unwrap();
    let (rel_src_r, _rel_src_w_held) = create_nonblocking_read_pipe().unwrap();
    let (_rel_dst_r_held, rel_dst_w) = create_nonblocking_read_pipe().unwrap();

    host.pump.start_read(TransferId(1), r1, |_| true);
    assert!(host.pump.start_write(TransferId(2), w2));
    host.pump.start_relay(rel_src_r, rel_dst_w);
    assert_eq!(host.pump.active_reader_count(), 1);
    assert_eq!(host.pump.active_writer_count(), 1);
    assert_eq!(host.pump.active_relay_count(), 1);
    assert_eq!(host.pump.active_transfer_count(), 3);

    // 1. (cap + 1)th `start_read` emits immediate `empty_eof`, closes its fd,
    // and leaves active count unchanged.
    let (rej_r, rej_w) = create_nonblocking_read_pipe().unwrap();
    let rej_chunks: Rc<RefCell<Vec<DataToTransfer>>> = Rc::new(RefCell::new(Vec::new()));
    let rej_chunks_cb = Rc::clone(&rej_chunks);
    host.pump.start_read(TransferId(100), rej_r, move |chunk| {
        rej_chunks_cb.borrow_mut().push(chunk);
        true
    });
    assert_eq!(*rej_chunks.borrow(), vec![DataToTransfer::empty_eof()]);
    assert_eq!(
        File::from(rej_w).write(b"x").unwrap_err().kind(),
        ErrorKind::BrokenPipe
    );
    assert_eq!(host.pump.active_transfer_count(), 3);

    // 2. (cap + 1)th `start_write` returns false, closes its fd immediately so
    // the destination sees EOF, and subsequent `push_chunk` drops cleanly.
    let (rej_dst_r, rej_dst_w) = create_nonblocking_read_pipe().unwrap();
    assert!(!host.pump.start_write(TransferId(101), rej_dst_w));
    let mut got_rej = Vec::new();
    assert_eq!(File::from(rej_dst_r).read_to_end(&mut got_rej).unwrap(), 0);
    host.pump.push_chunk(
        TransferId(101),
        DataToTransfer::final_chunk(b"ignored".to_vec()),
    );
    assert_eq!(host.pump.active_transfer_count(), 3);

    // 3. (cap + 1)th `start_relay` closes both fds immediately.
    let (rej_rel_src_r, rej_rel_src_w) = create_nonblocking_read_pipe().unwrap();
    let (rej_rel_dst_r, rej_rel_dst_w) = create_nonblocking_read_pipe().unwrap();
    host.pump.start_relay(rej_rel_src_r, rej_rel_dst_w);
    assert_eq!(
        File::from(rej_rel_src_w).write(b"x").unwrap_err().kind(),
        ErrorKind::BrokenPipe
    );
    let mut got_rel_rej = Vec::new();
    assert_eq!(
        File::from(rej_rel_dst_r)
            .read_to_end(&mut got_rel_rej)
            .unwrap(),
        0
    );
    assert_eq!(host.pump.active_transfer_count(), 3);

    // 4. Overwriting an existing `transfer_id` while at cap removes the old
    // entry first without leaking fds or exceeding the cap.
    let (r1_rep, _w1_rep_held) = create_nonblocking_read_pipe().unwrap();
    let rep_chunks: Rc<RefCell<Vec<DataToTransfer>>> = Rc::new(RefCell::new(Vec::new()));
    let rep_chunks_cb = Rc::clone(&rep_chunks);
    host.pump.start_read(TransferId(1), r1_rep, move |chunk| {
        rep_chunks_cb.borrow_mut().push(chunk);
        true
    });
    assert!(rep_chunks.borrow().is_empty());
    assert_eq!(host.pump.active_transfer_count(), 3);

    let (r2_rep, w2_rep) = create_nonblocking_read_pipe().unwrap();
    assert!(host.pump.start_write(TransferId(2), w2_rep));
    // Replaced old writer fd (`w2`) closed immediately.
    let mut old_r2 = Vec::new();
    assert_eq!(File::from(r2).read_to_end(&mut old_r2).unwrap(), 0);
    assert_eq!(host.pump.active_transfer_count(), 3);

    // 5. Finishing one transfer frees a slot for new writer, reader, and relay
    // transfers.
    host.pump
        .push_chunk(TransferId(2), DataToTransfer::final_chunk(b"done".to_vec()));
    assert_eq!(host.pump.active_transfer_count(), 2);
    let mut got_r2_rep = Vec::new();
    File::from(r2_rep).read_to_end(&mut got_r2_rep).unwrap();
    assert_eq!(got_r2_rep, b"done");

    // Accepted writer finishes cleanly.
    let (new_w_r, new_w_w) = create_nonblocking_read_pipe().unwrap();
    assert!(host.pump.start_write(TransferId(200), new_w_w));
    assert_eq!(host.pump.active_transfer_count(), 3);
    host.pump.push_chunk(
        TransferId(200),
        DataToTransfer::final_chunk(b"fresh-write".to_vec()),
    );
    assert_eq!(host.pump.active_transfer_count(), 2);
    let mut got_new_w = Vec::new();
    File::from(new_w_r).read_to_end(&mut got_new_w).unwrap();
    assert_eq!(got_new_w, b"fresh-write");

    // Accepted reader streams payload and frees slot on EOF.
    let (new_r_r, new_r_w) = create_nonblocking_read_pipe().unwrap();
    File::from(new_r_w).write_all(b"fresh-read").unwrap();
    let new_r_chunks: Rc<RefCell<Vec<DataToTransfer>>> = Rc::new(RefCell::new(Vec::new()));
    let new_r_chunks_cb = Rc::clone(&new_r_chunks);
    host.pump
        .start_read(TransferId(201), new_r_r, move |chunk| {
            new_r_chunks_cb.borrow_mut().push(chunk);
            true
        });
    assert_eq!(host.pump.active_transfer_count(), 3);
    let deadline = Instant::now() + Duration::from_secs(5);
    while host.pump.active_transfer_count() > 2 {
        assert!(Instant::now() < deadline, "new reader did not finish");
        event_loop
            .dispatch(Some(Duration::from_millis(5)), &mut host)
            .unwrap();
    }
    assert_eq!(
        *new_r_chunks.borrow(),
        vec![DataToTransfer::final_chunk(b"fresh-read".to_vec())]
    );

    // Accepted relay copies payload and frees slot on EOF.
    let (new_rel_src_r, new_rel_src_w) = create_nonblocking_read_pipe().unwrap();
    let (new_rel_dst_r, new_rel_dst_w) = create_nonblocking_read_pipe().unwrap();
    File::from(new_rel_src_w).write_all(b"fresh-relay").unwrap();
    host.pump.start_relay(new_rel_src_r, new_rel_dst_w);
    assert_eq!(host.pump.active_transfer_count(), 3);
    let deadline = Instant::now() + Duration::from_secs(5);
    while host.pump.active_transfer_count() > 2 {
        assert!(Instant::now() < deadline, "new relay did not finish");
        event_loop
            .dispatch(Some(Duration::from_millis(5)), &mut host)
            .unwrap();
    }
    let mut got_new_rel = Vec::new();
    File::from(new_rel_dst_r)
        .read_to_end(&mut got_new_rel)
        .unwrap();
    assert_eq!(got_new_rel, b"fresh-relay");

    // 6. Zero cap rejects every transfer immediately.
    let zero_loop: EventLoop<TestPumpHost> = EventLoop::try_new().unwrap();
    let mut zero_host = TestPumpHost {
        pump: PipePump::with_config(
            zero_loop.handle(),
            PipePumpConfig {
                max_concurrent_transfers: 0,
                ..PipePumpConfig::default()
            },
        ),
    };
    let (zr, zw) = create_nonblocking_read_pipe().unwrap();
    let zero_eof = Rc::new(RefCell::new(false));
    let zero_eof_cb = Rc::clone(&zero_eof);
    zero_host.pump.start_read(TransferId(1), zr, move |chunk| {
        if chunk.eof && chunk.data.is_empty() {
            *zero_eof_cb.borrow_mut() = true;
        }
        true
    });
    assert!(*zero_eof.borrow());
    assert_eq!(
        File::from(zw).write(b"x").unwrap_err().kind(),
        ErrorKind::BrokenPipe
    );
    let (zwr, zww) = create_nonblocking_read_pipe().unwrap();
    assert!(!zero_host.pump.start_write(TransferId(2), zww));
    let mut zgot = Vec::new();
    assert_eq!(File::from(zwr).read_to_end(&mut zgot).unwrap(), 0);
    let (zrr, zrw) = create_nonblocking_read_pipe().unwrap();
    let (zdr, zdw) = create_nonblocking_read_pipe().unwrap();
    zero_host.pump.start_relay(zrr, zdw);
    assert_eq!(
        File::from(zrw).write(b"x").unwrap_err().kind(),
        ErrorKind::BrokenPipe
    );
    assert_eq!(File::from(zdr).read_to_end(&mut zgot).unwrap(), 0);
    assert_eq!(zero_host.pump.active_transfer_count(), 0);
    drop(zero_host);
    drop(zero_loop);
}

#[test]
fn test_bounded_reader_state_exact_cap_and_overflow() {
    let mut exact = BoundedReaderState::default();
    let mut exact_src = ScriptedReader {
        steps: VecDeque::from([
            Ok(b"file:///a\r\n".to_vec()),
            Err(io::Error::new(ErrorKind::WouldBlock, "eagain")),
            Ok(b"file:///b".to_vec()),
        ]),
    };
    let exact_len = b"file:///a\r\nfile:///b".len();
    assert_eq!(
        exact.step(&mut exact_src, exact_len, 1024),
        BoundedReadStep::Continue {
            made_progress: true
        }
    );
    assert_eq!(
        exact.step(&mut exact_src, exact_len, 1024),
        BoundedReadStep::Complete
    );
    assert_eq!(exact.into_bytes(), b"file:///a\r\nfile:///b");

    let mut over = BoundedReaderState::default();
    let mut over_src = ScriptedReader {
        steps: VecDeque::from([Ok(b"12345".to_vec()), Ok(b"6".to_vec())]),
    };
    assert_eq!(
        over.step(&mut over_src, 5, 1024),
        BoundedReadStep::CapExceeded
    );
    assert!(over.into_bytes().is_empty());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_pipe_pump_start_read_bounded_and_touch_write() {
    use std::cell::RefCell;
    use std::rc::Rc;

    use calloop::EventLoop;

    let mut event_loop: EventLoop<TestPumpHost> = EventLoop::try_new().unwrap();
    let mut host = TestPumpHost {
        pump: PipePump::with_config(
            event_loop.handle(),
            PipePumpConfig {
                idle_timeout: Duration::from_millis(150),
                ..PipePumpConfig::default()
            },
        ),
    };

    // Exact cap succeeds.
    let (r1, w1) = create_nonblocking_read_pipe().unwrap();
    File::from(w1).write_all(b"abcdef").unwrap();
    let out1: Rc<RefCell<Option<BoundedReadOutcome>>> = Rc::new(RefCell::new(None));
    let out1_cb = Rc::clone(&out1);
    host.pump
        .start_read_bounded(TransferId(1), r1, 6, move |outcome| {
            *out1_cb.borrow_mut() = Some(outcome);
        });
    let deadline = Instant::now() + Duration::from_secs(5);
    while out1.borrow().is_none() {
        assert!(Instant::now() < deadline, "bounded read 1 timed out");
        event_loop
            .dispatch(Some(Duration::from_millis(5)), &mut host)
            .unwrap();
    }
    assert_eq!(
        *out1.borrow(),
        Some(BoundedReadOutcome::Complete(b"abcdef".to_vec()))
    );

    // Cap + 1 reports CapExceeded.
    let (r2, w2) = create_nonblocking_read_pipe().unwrap();
    File::from(w2).write_all(b"abcdefg").unwrap();
    let out2: Rc<RefCell<Option<BoundedReadOutcome>>> = Rc::new(RefCell::new(None));
    let out2_cb = Rc::clone(&out2);
    host.pump
        .start_read_bounded(TransferId(2), r2, 6, move |outcome| {
            *out2_cb.borrow_mut() = Some(outcome);
        });
    let deadline = Instant::now() + Duration::from_secs(5);
    while out2.borrow().is_none() {
        assert!(Instant::now() < deadline, "bounded read 2 timed out");
        event_loop
            .dispatch(Some(Duration::from_millis(5)), &mut host)
            .unwrap();
    }
    assert_eq!(*out2.borrow(), Some(BoundedReadOutcome::CapExceeded));

    // `touch_write` returns false for unknown transfer IDs and true for active ones.
    assert!(!host.pump.touch_write(TransferId(99)));
    let (dst_r, dst_w) = create_nonblocking_read_pipe().unwrap();
    assert!(host.pump.start_write(TransferId(99), dst_w));
    assert!(host.pump.touch_write(TransferId(99)));
    host.pump
        .push_payload_eof(TransferId(99), b"rewritten\r\n".to_vec());
    assert!(!host.pump.touch_write(TransferId(99)));
    let mut got = Vec::new();
    File::from(dst_r).read_to_end(&mut got).unwrap();
    assert_eq!(got, b"rewritten\r\n");
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_portable_pipe_helpers_set_cloexec_and_nonblocking_flags() {
    let is_cloexec = |fd: BorrowedFd<'_>| {
        FdFlag::from_bits_retain(fcntl(fd, FcntlArg::F_GETFD).unwrap()).contains(FdFlag::FD_CLOEXEC)
    };
    let is_nonblocking = |fd: BorrowedFd<'_>| {
        OFlag::from_bits_retain(fcntl(fd, FcntlArg::F_GETFL).unwrap()).contains(OFlag::O_NONBLOCK)
    };

    let (r_clo, w_clo) = create_cloexec_pipe().unwrap();
    assert!(is_cloexec(r_clo.as_fd()));
    assert!(is_cloexec(w_clo.as_fd()));
    assert!(!is_nonblocking(r_clo.as_fd()));
    assert!(!is_nonblocking(w_clo.as_fd()));

    let (r_nb, w_nb) = create_nonblocking_pipe().unwrap();
    assert!(is_cloexec(r_nb.as_fd()));
    assert!(is_cloexec(w_nb.as_fd()));
    assert!(is_nonblocking(r_nb.as_fd()));
    assert!(is_nonblocking(w_nb.as_fd()));

    let (r_read_nb, w_read_nb) = create_nonblocking_read_pipe().unwrap();
    assert!(is_cloexec(r_read_nb.as_fd()));
    assert!(is_cloexec(w_read_nb.as_fd()));
    assert!(is_nonblocking(r_read_nb.as_fd()));
    assert!(!is_nonblocking(w_read_nb.as_fd()));
}
