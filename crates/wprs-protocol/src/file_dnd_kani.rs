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

//! Kani bounded model-checking proofs for file DnD action clamping and UTF-8
//! filename boundary helpers.

use super::DND_ACTION_COPY_BIT;
use super::MAX_PRESERVED_EXT_BYTES;
use super::clamp_file_dnd_actions;
use super::split_preserved_extension;
use super::truncate_utf8_bytes;

#[kani::proof]
fn verify_clamp_file_dnd_actions_copy_only() {
    let actions: u32 = kani::any();
    let clamped = clamp_file_dnd_actions(actions);
    assert!(clamped == 0 || clamped == DND_ACTION_COPY_BIT);
    assert_eq!(clamped & !DND_ACTION_COPY_BIT, 0);
    assert_eq!(
        clamped == DND_ACTION_COPY_BIT,
        (actions & DND_ACTION_COPY_BIT) != 0
    );
    assert_eq!(clamp_file_dnd_actions(clamped), clamped);
}

#[kani::proof]
#[kani::unwind(9)]
fn verify_truncate_utf8_bytes_boundary_safety() {
    // Representative UTF-8 strings spanning 1-, 2-, 3-, and 4-byte codepoints
    // with arbitrary `max_bytes: usize`.
    let s: &str = match kani::any::<u8>() % 5 {
        0 => "",
        1 => "ab.txt",
        2 => "\u{00E9}a",
        3 => "a\u{20AC}b",
        _ => "\u{1F600}.rs",
    };
    let max_bytes: usize = kani::any();
    let truncated = truncate_utf8_bytes(s, max_bytes);
    assert!(truncated.len() <= max_bytes.min(s.len()));
    assert!(s.is_char_boundary(truncated.len()));
    assert_eq!(truncated.as_bytes(), &s.as_bytes()[..truncated.len()]);
    if max_bytes >= s.len() {
        assert_eq!(truncated, s);
    }
}

#[kani::proof]
#[kani::unwind(6)]
fn verify_split_preserved_extension_bounds() {
    let raw: [u8; 4] = kani::any();
    for b in &raw {
        kani::assume(*b == b'a' || *b == b'.');
    }
    let slice: &[u8] = match kani::any::<u8>() % 5 {
        0 => &raw[..0],
        1 => &raw[..1],
        2 => &raw[..2],
        3 => &raw[..3],
        _ => &raw[..4],
    };
    // SAFETY: Every byte is ASCII `'a'` or `'.'`.
    let s = unsafe { std::str::from_utf8_unchecked(slice) };

    if let Some((stem, ext)) = split_preserved_extension(s) {
        assert!(!stem.is_empty());
        assert!(ext.len() > 1 && ext.len() <= MAX_PRESERVED_EXT_BYTES);
        assert!(ext.as_bytes()[0] == b'.');
        assert_eq!(stem.len() + ext.len(), s.len());
    }
}
