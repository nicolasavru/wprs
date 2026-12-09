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

use speshka::filtering::ShadowBuffer;

use super::*;

fn assert_send<T: Send>() {}

#[test]
fn test_encode_worker_types_are_send() {
    assert_send::<ShadowBuffer>();
    assert_send::<SyncedSurfaceBuffer>();
    assert_send::<ServerTileCache>();
    assert_send::<ShardingCompressor>();
    assert_send::<PreparedFrame>();
    assert_send::<EncodeJob>();
    assert_send::<EncodeJobDone>();
}
