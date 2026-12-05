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

use std::collections::HashSet;

use super::*;

#[test]
fn test_pending_activation_tokens_cap_fallback_complete_and_drain() {
    let mut pending = PendingActivationTokens::new();
    assert_eq!(pending.len(), 0);

    // Fill up to `MAX_PENDING_ACTIVATION_TOKENS` with strictly monotonic IDs.
    let mut ids = Vec::with_capacity(MAX_PENDING_ACTIVATION_TOKENS);
    for idx in 0..MAX_PENDING_ACTIVATION_TOKENS {
        let id = pending
            .try_insert(idx)
            .expect("Pending slot below limit must succeed.");
        assert_eq!(id, (idx as u64) + 1);
        ids.push(id);
    }
    assert_eq!(pending.len(), MAX_PENDING_ACTIVATION_TOKENS);

    // Exceeding the cap returns unique valid fallback tokens without growing
    // the pending map.
    let overflow_a = pending.try_insert(1000).unwrap_err();
    let overflow_b = pending.try_insert(1001).unwrap_err();
    assert_eq!(pending.len(), MAX_PENDING_ACTIVATION_TOKENS);
    assert_ne!(overflow_a, overflow_b);
    assert!(sanitize_activation_token(overflow_a.clone()).is_some());
    assert!(sanitize_activation_token(overflow_b.clone()).is_some());

    // Valid host token completes verbatim and frees a pending slot.
    assert_eq!(
        pending.complete(ids[0], Some("host-tok-1".to_string())),
        Some((0, "host-tok-1".to_string()))
    );
    assert_eq!(pending.len(), MAX_PENDING_ACTIVATION_TOKENS - 1);
    // Duplicate or unknown request IDs are ignored.
    assert_eq!(pending.complete(ids[0], Some("dup".to_string())), None);
    assert_eq!(pending.complete(999_999, Some("unknown".to_string())), None);

    // `None` and invalid host tokens fall back to unique local tokens.
    let (entry_1, fallback_none) = pending.complete(ids[1], None).unwrap();
    assert_eq!(entry_1, 1);
    assert_eq!(
        fallback_none,
        PendingActivationTokens::<usize>::fallback_token(ids[1])
    );
    let (entry_2, fallback_empty) = pending.complete(ids[2], Some(String::new())).unwrap();
    assert_eq!(entry_2, 2);
    assert_eq!(
        fallback_empty,
        PendingActivationTokens::<usize>::fallback_token(ids[2])
    );
    let (entry_3, fallback_oversized) = pending
        .complete(ids[3], Some("x".repeat(MAX_ACTIVATION_TOKEN_LEN + 1)))
        .unwrap();
    assert_eq!(entry_3, 3);
    assert_eq!(
        fallback_oversized,
        PendingActivationTokens::<usize>::fallback_token(ids[3])
    );
    let (entry_4, fallback_nul) = pending
        .complete(ids[4], Some("bad\0tok".to_string()))
        .unwrap();
    assert_eq!(entry_4, 4);
    assert_eq!(
        fallback_nul,
        PendingActivationTokens::<usize>::fallback_token(ids[4])
    );

    // Explicit removal (destroyed client token) frees a slot cleanly.
    assert_eq!(pending.remove(ids[5]), Some(5));
    assert_eq!(pending.remove(ids[5]), None);

    // Newly freed slots accept fresh requests with continuing monotonic IDs.
    let fresh_id = pending.try_insert(777).unwrap();
    assert!(fresh_id > *ids.last().unwrap());

    // Immediate fallback also allocates unique monotonic tokens.
    let immediate_a = pending.mint_immediate_fallback();
    let immediate_b = pending.mint_immediate_fallback();
    assert_ne!(immediate_a, immediate_b);

    // Draining completes every remaining entry with a distinct valid fallback.
    let remaining_count = pending.len();
    let drained = pending.drain_all_with_fallback();
    assert_eq!(pending.len(), 0);
    assert_eq!(drained.len(), remaining_count);
    let mut seen_tokens: HashSet<String> = [
        overflow_a,
        overflow_b,
        fallback_none,
        fallback_empty,
        fallback_oversized,
        fallback_nul,
        immediate_a,
        immediate_b,
    ]
    .into_iter()
    .collect();
    for (_, tok) in drained {
        assert!(sanitize_activation_token(tok.clone()).is_some());
        assert!(
            seen_tokens.insert(tok),
            "Every fallback activation token must be unique."
        );
    }
}
