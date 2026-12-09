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

use wprs_proto::serialization::PriorityReceiver;
use wprs_proto::serialization::Request;
use wprs_proto::serialization::Serializer;

use super::*;

fn drain_events(rx: &PriorityReceiver<SendType<Event>>) -> Vec<Event> {
    let mut out = Vec::new();
    while let Ok(item) = rx.try_recv() {
        if let SendType::Object(ev) = item {
            out.push(ev);
        }
    }
    out
}

#[test]
fn test_host_caps_from_v3_modifiers_dedups_and_drops_zero() {
    let modifiers = [(0, 0), (0x3432_5241, 0), (0x3432_5241, 0), (0x3432_5258, 1)];
    let caps = host_caps_from_format_pairs(modifiers, true);
    assert_eq!(caps.main_device, None);
    assert!(caps.supports_explicit_sync);
    assert_eq!(
        caps.formats,
        vec![
            LocalDmabufFormat {
                fourcc: 0x3432_5241,
                modifier: 0,
            },
            LocalDmabufFormat {
                fourcc: 0x3432_5258,
                modifier: 1,
            },
        ]
    );
}

#[test]
fn test_local_dmabuf_buffer_data_fifo_release_relay() {
    let (ser, rx) = Serializer::<Event, Request>::new_test_client();
    let data = LocalDmabufBufferData::new(77, ser.writer());

    // Release on uncommitted buffer is ignored cleanly.
    data.handle_release();
    assert!(drain_events(&rx).is_empty());

    // Two commits on the same cached buffer release in strict FIFO order.
    data.record_commit(10);
    data.record_commit(11);
    data.handle_release();
    data.handle_release();
    data.handle_release(); // extra unexpected release ignored

    assert_eq!(
        drain_events(&rx),
        vec![
            Event::LocalDmabufBufferReleased {
                local_buf_id: 77,
                commit_seq: 10,
            },
            Event::LocalDmabufBufferReleased {
                local_buf_id: 77,
                commit_seq: 11,
            },
        ]
    );

    // Direct release relay for superseded undrawn commits.
    data.send_released(12);
    assert_eq!(
        drain_events(&rx),
        vec![Event::LocalDmabufBufferReleased {
            local_buf_id: 77,
            commit_seq: 12,
        }]
    );
}
