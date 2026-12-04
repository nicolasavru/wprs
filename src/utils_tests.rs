// Copyright 2024 Google LLC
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

#[test]
fn test_serial_map_get_is_nondestructive() {
    let mut map = SerialMap::new();
    let s1 = map.insert(42);
    let s2 = map.insert(99);
    assert_eq!(map.get(s1), Some(42));
    assert_eq!(map.get(s1), Some(42));
    assert_eq!(map.get(s2), Some(99));
    assert_eq!(map.remove(s1), Some(42));
    assert_eq!(map.get(s1), None);
    assert_eq!(map.get(s2), Some(99));
    map.clear();
    assert_eq!(map.get(s2), None);
}

#[test]
fn test_stream_read_pipe_chunks_boundaries_eintr_error_and_early_stop() {
    // 1. Empty input -> 1 chunk (empty, eof: true).
    let mut chunks = Vec::new();
    stream_read_pipe_chunks(&b""[..], |c| {
        chunks.push(c);
        true
    });
    assert_eq!(chunks, vec![DataToTransfer::empty_eof()]);

    // 2. Small input delivered across multiple short reads + EINTR -> 1 chunk (eof: true).
    struct ScriptedReader {
        steps: std::collections::VecDeque<io::Result<Vec<u8>>>,
    }
    impl io::Read for ScriptedReader {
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
    let mut chunks = Vec::new();
    stream_read_pipe_chunks(
        ScriptedReader {
            steps: std::collections::VecDeque::from([
                Ok(b"hello ".to_vec()),
                Err(io::Error::new(io::ErrorKind::Interrupted, "eintr")),
                Ok(b"world".to_vec()),
            ]),
        },
        |c| {
            chunks.push(c);
            true
        },
    );
    assert_eq!(
        chunks,
        vec![DataToTransfer::final_chunk(b"hello world".to_vec())]
    );

    let fill_pattern = |len: usize, mult: usize, modulo: usize| -> Vec<u8> {
        let mut pat = vec![0u8; modulo];
        for (i, b) in pat.iter_mut().enumerate() {
            *b = (i.wrapping_mul(mult) % modulo) as u8;
        }
        let mut out = vec![0u8; len];
        for chunk in out.chunks_mut(modulo) {
            chunk.copy_from_slice(&pat[..chunk.len()]);
        }
        out
    };

    // 3. Exact 64 KiB -> 1 full chunk (eof: false) + 1 empty EOF chunk.
    let exact_64k = fill_pattern(DATA_TRANSFER_CHUNK_BYTES, 31, 251);
    let mut chunks = Vec::new();
    stream_read_pipe_chunks(exact_64k.as_slice(), |c| {
        chunks.push(c);
        true
    });
    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0].data, exact_64k);
    assert!(!chunks[0].eof);
    assert_eq!(chunks[1], DataToTransfer::empty_eof());

    // 4. 256 KiB + 13 B -> 4 full 64 KiB chunks + 13 B final chunk.
    let payload_256k_plus = fill_pattern(4 * DATA_TRANSFER_CHUNK_BYTES + 13, 17, 256);
    let mut chunks = Vec::new();
    stream_read_pipe_chunks(payload_256k_plus.as_slice(), |c| {
        chunks.push(c);
        true
    });
    assert_eq!(chunks.len(), 5);
    for chunk in &chunks[..4] {
        assert_eq!(chunk.data.len(), DATA_TRANSFER_CHUNK_BYTES);
        assert!(!chunk.eof);
    }
    assert_eq!(chunks[4].data.len(), 13);
    assert!(chunks[4].eof);
    let mut reassembled = Vec::with_capacity(payload_256k_plus.len());
    for chunk in chunks {
        reassembled.extend_from_slice(&chunk.data);
    }
    assert_eq!(reassembled, payload_256k_plus);

    // 5. Read error flushes partial bytes with eof: true.
    let mut chunks = Vec::new();
    stream_read_pipe_chunks(
        ScriptedReader {
            steps: std::collections::VecDeque::from([
                Ok(b"partial".to_vec()),
                Err(io::Error::other("io failure")),
                Ok(b"unreachable".to_vec()),
            ]),
        },
        |c| {
            chunks.push(c);
            true
        },
    );
    assert_eq!(
        chunks,
        vec![DataToTransfer::final_chunk(b"partial".to_vec())]
    );

    // 6. Early stop (`send_chunk` returning `false`) halts immediately.
    let payload_early = vec![0x5Au8; 3 * DATA_TRANSFER_CHUNK_BYTES];
    let mut count = 0usize;
    stream_read_pipe_chunks(payload_early.as_slice(), |_| {
        count += 1;
        count < 2
    });
    assert_eq!(count, 2);
}

#[test]
#[cfg_attr(miri, ignore)]
#[allow(clippy::verbose_file_reads)]
fn test_pending_data_transfers_streaming_broken_pipe_and_disconnect() {
    use std::io::Read;

    use nix::fcntl::OFlag;
    use nix::unistd;

    let mut pending = PendingDataTransfers::new();
    assert!(
        pending
            .handle_chunk(999, DataToTransfer::empty_eof())
            .is_err()
    );

    // 1. Empty EOF closes pipe immediately with 0 bytes.
    let (r0, w0) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    pending.insert(1, w0);
    pending
        .handle_chunk(1, DataToTransfer::empty_eof())
        .unwrap();
    assert!(pending.is_empty());
    let mut got0 = Vec::new();
    File::from(r0).read_to_end(&mut got0).unwrap();
    assert!(got0.is_empty());

    // 2. Multi-chunk 1 MiB transfer streams byte-exact in strict order and
    // closes pipe on EOF.
    let (r1, w1) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    pending.insert(2, w1);
    let expected_1m: Vec<u8> = (0..(16 * DATA_TRANSFER_CHUNK_BYTES))
        .map(|i| (i.wrapping_mul(13) ^ (i >> 8)) as u8)
        .collect();
    let reader_thread = thread::spawn(move || {
        let mut got = Vec::new();
        File::from(r1).read_to_end(&mut got).unwrap();
        got
    });
    for chunk in expected_1m.chunks(DATA_TRANSFER_CHUNK_BYTES) {
        pending
            .handle_chunk(2, DataToTransfer::chunk(chunk.to_vec(), false))
            .unwrap();
    }
    pending
        .handle_chunk(2, DataToTransfer::empty_eof())
        .unwrap();
    assert!(pending.is_empty());
    assert_eq!(reader_thread.join().unwrap(), expected_1m);

    // 3. BrokenPipe early close transitions to Closed, absorbs subsequent
    // non-EOF chunks cleanly, and removes entry on EOF.
    let (r2, w2) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    drop(r2);
    pending.insert(3, w2);
    pending
        .handle_chunk(3, DataToTransfer::chunk(vec![0xAA; 1024], false))
        .unwrap();
    // Give the writer thread a moment to hit BrokenPipe and exit, then push
    // additional chunks; none may error and EOF must remove the entry.
    let closed_deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while std::time::Instant::now() < closed_deadline {
        thread::sleep(std::time::Duration::from_millis(2));
        pending
            .handle_chunk(3, DataToTransfer::chunk(vec![0xBB; 1024], false))
            .unwrap();
        if matches!(pending.transfers.get(&3), Some(PendingPipeTransfer::Closed)) {
            break;
        }
    }
    assert!(matches!(
        pending.transfers.get(&3),
        Some(PendingPipeTransfer::Closed)
    ));
    pending
        .handle_chunk(3, DataToTransfer::chunk(vec![0xCC; 1024], false))
        .unwrap();
    pending
        .handle_chunk(3, DataToTransfer::empty_eof())
        .unwrap();
    assert!(pending.is_empty());

    // 4. Disconnect (`clear`) mid-stream drops writer channel so destination
    // sees EOF instead of hanging forever.
    let (r3, w3) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
    pending.insert(4, w3);
    pending
        .handle_chunk(
            4,
            DataToTransfer::chunk(b"before-disconnect".to_vec(), false),
        )
        .unwrap();
    pending.clear();
    assert!(pending.is_empty());
    let mut got3 = Vec::new();
    File::from(r3).read_to_end(&mut got3).unwrap();
    assert_eq!(got3, b"before-disconnect");
}
