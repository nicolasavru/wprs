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

use loom::sync::Arc;
use loom::thread;

use super::SessionLimitError;
use super::SessionRegistry;

#[test]
fn loom_session_registry_global_limit_and_drop_return_to_zero() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
    builder.check(|| {
        const MAX_TOTAL: usize = 2;
        const MAX_PER_UID: usize = 2;
        let reg = Arc::new(SessionRegistry::new(MAX_TOTAL, MAX_PER_UID));

        let mut handles = Vec::new();
        for uid in [1001u32, 1002u32] {
            let reg = Arc::clone(&reg);
            handles.push(thread::spawn(move || match reg.try_acquire_inner(uid) {
                Ok(permit) => {
                    let (total, per_uid) = reg.snapshot(uid);
                    assert!(
                        (1..=MAX_TOTAL).contains(&total),
                        "global total {total} out of bounds 1..={MAX_TOTAL}"
                    );
                    assert!(
                        (1..=MAX_PER_UID).contains(&per_uid),
                        "per-uid count {per_uid} out of bounds 1..={MAX_PER_UID}"
                    );
                    drop(permit);
                    true
                },
                Err(SessionLimitError::GlobalLimitReached { max }) => {
                    assert_eq!(max, MAX_TOTAL);
                    false
                },
                Err(other) => panic!("unexpected limit error for distinct uid: {other:?}"),
            }));
        }

        let main_acquired = match reg.try_acquire_inner(1000) {
            Ok(permit) => {
                let (total, per_uid) = reg.snapshot(1000);
                assert!((1..=MAX_TOTAL).contains(&total));
                assert!((1..=MAX_PER_UID).contains(&per_uid));
                drop(permit);
                true
            },
            Err(SessionLimitError::GlobalLimitReached { max }) => {
                assert_eq!(max, MAX_TOTAL);
                false
            },
            Err(other) => panic!("unexpected limit error for distinct uid: {other:?}"),
        };

        let acquired = usize::from(main_acquired)
            + handles
                .into_iter()
                .map(|h| usize::from(h.join().unwrap()))
                .sum::<usize>();
        assert!(
            (MAX_TOTAL..=3).contains(&acquired),
            "at least {MAX_TOTAL} permits must be acquired, got {acquired}"
        );
        assert_eq!(reg.snapshot(1000), (0, 0));
        assert_eq!(reg.snapshot(1001), (0, 0));
        assert_eq!(reg.snapshot(1002), (0, 0));
        assert_eq!(reg.tracked_uids(), 0);
    });
}

#[test]
fn loom_session_registry_per_uid_limit_same_uid_three_threads() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
    builder.check(|| {
        const MAX_TOTAL: usize = 4;
        const MAX_PER_UID: usize = 1;
        const UID: u32 = 2000;
        let reg = Arc::new(SessionRegistry::new(MAX_TOTAL, MAX_PER_UID));

        let mut handles = Vec::new();
        for _ in 0..2 {
            let reg = Arc::clone(&reg);
            handles.push(thread::spawn(move || match reg.try_acquire_inner(UID) {
                Ok(permit) => {
                    let (total, per_uid) = reg.snapshot(UID);
                    assert_eq!(per_uid, 1, "same-uid count must never exceed 1");
                    assert!(total <= MAX_TOTAL);
                    drop(permit);
                    true
                },
                Err(SessionLimitError::PerUidLimitReached { uid, max }) => {
                    assert_eq!(uid, UID);
                    assert_eq!(max, MAX_PER_UID);
                    false
                },
                Err(other) => panic!("unexpected global limit error: {other:?}"),
            }));
        }

        let main_acquired = match reg.try_acquire_inner(UID) {
            Ok(permit) => {
                let (total, per_uid) = reg.snapshot(UID);
                assert_eq!(per_uid, 1);
                assert!(total <= MAX_TOTAL);
                drop(permit);
                true
            },
            Err(SessionLimitError::PerUidLimitReached { uid, max }) => {
                assert_eq!(uid, UID);
                assert_eq!(max, MAX_PER_UID);
                false
            },
            Err(other) => panic!("unexpected global limit error: {other:?}"),
        };

        let acquired = usize::from(main_acquired)
            + handles
                .into_iter()
                .map(|h| usize::from(h.join().unwrap()))
                .sum::<usize>();
        assert!((1..=3).contains(&acquired));
        assert_eq!(reg.snapshot(UID), (0, 0));
        assert_eq!(reg.tracked_uids(), 0);
    });
}

#[test]
fn loom_session_registry_mixed_uids_reacquire_never_exceeds_caps() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(2);
    builder.check(|| {
        const MAX_TOTAL: usize = 2;
        const MAX_PER_UID: usize = 1;
        let reg = Arc::new(SessionRegistry::new(MAX_TOTAL, MAX_PER_UID));

        let r1 = Arc::clone(&reg);
        let t1 = thread::spawn(move || {
            for _ in 0..2 {
                if let Ok(permit) = r1.try_acquire_inner(1000) {
                    let (total, per_uid) = r1.snapshot(1000);
                    assert!(total <= MAX_TOTAL);
                    assert!(per_uid <= MAX_PER_UID);
                    drop(permit);
                }
            }
        });

        let r2 = Arc::clone(&reg);
        let t2 = thread::spawn(move || {
            if let Ok(permit) = r2.try_acquire_inner(1000) {
                let (total, per_uid) = r2.snapshot(1000);
                assert!(total <= MAX_TOTAL);
                assert!(per_uid <= MAX_PER_UID);
                drop(permit);
            }
        });

        if let Ok(permit) = reg.try_acquire_inner(1001) {
            let (total, per_uid) = reg.snapshot(1001);
            assert!(total <= MAX_TOTAL);
            assert!(per_uid <= MAX_PER_UID);
            drop(permit);
        }

        t1.join().unwrap();
        t2.join().unwrap();
        assert_eq!(reg.snapshot(1000), (0, 0));
        assert_eq!(reg.snapshot(1001), (0, 0));
        assert_eq!(reg.tracked_uids(), 0);
    });
}
