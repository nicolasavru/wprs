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
