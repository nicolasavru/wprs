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
use std::path::PathBuf;
use std::time::Duration;

use smithay::reexports::wayland_server::protocol::wl_data_device_manager::DndAction as ServerDndAction;
use smithay_client_toolkit::reexports::client::protocol::wl_data_device_manager::DndAction as ClientDndAction;

use super::*;

#[test]
fn test_mime_detection_and_clamp_file_dnd_actions() {
    assert_eq!(
        file_dnd_mime_kind(MIME_URI_LIST),
        Some(FileDropMimeKind::UriList)
    );
    assert_eq!(
        file_dnd_mime_kind(MIME_GNOME_COPIED_FILES),
        Some(FileDropMimeKind::GnomeCopiedFiles)
    );
    assert_eq!(file_dnd_mime_kind("text/plain"), None);
    assert!(is_file_dnd_mime(MIME_URI_LIST));
    assert!(is_file_dnd_mime(MIME_GNOME_COPIED_FILES));
    assert!(!is_file_dnd_mime("text/plain;charset=utf-8"));
    assert!(mime_list_has_file_dnd(&[
        "text/plain".to_string(),
        MIME_URI_LIST.to_string(),
    ]));
    assert!(!mime_list_has_file_dnd(&[
        "text/plain".to_string(),
        "image/png".to_string(),
    ]));

    let copy: u32 = ClientDndAction::Copy.into();
    let mv: u32 = ClientDndAction::Move.into();
    let ask: u32 = ClientDndAction::Ask.into();
    let none: u32 = ClientDndAction::None.into();
    assert_eq!(copy, u32::from(ServerDndAction::Copy));
    assert_eq!(mv, u32::from(ServerDndAction::Move));
    assert_eq!(ask, u32::from(ServerDndAction::Ask));
    assert_eq!(none, u32::from(ServerDndAction::None));

    assert_eq!(clamp_file_dnd_actions(copy | mv | ask), copy);
    assert_eq!(clamp_file_dnd_actions(copy | mv), copy);
    assert_eq!(clamp_file_dnd_actions(copy), copy);
    assert_eq!(clamp_file_dnd_actions(mv), none);
    assert_eq!(clamp_file_dnd_actions(ask), none);
    assert_eq!(clamp_file_dnd_actions(mv | ask), none);
    assert_eq!(clamp_file_dnd_actions(none), none);
}

#[test]
fn test_parse_uri_list_for_file_drop() {
    // 1. Standard RFC 2483 text/uri-list with comments, CRLF, spaces, localhost.
    let raw = b"# comment line\r\n\r\nfile:///tmp/hello%20world.txt\r\nfile://localhost/var/tmp/doc%231.pdf\r\n";
    assert_eq!(
        parse_uri_list_for_file_drop(FileDropMimeKind::UriList, raw).unwrap(),
        ParsedUriList::Files(vec![
            PathBuf::from("/tmp/hello world.txt"),
            PathBuf::from("/var/tmp/doc#1.pdf"),
        ])
    );

    // 2. x-special/gnome-copied-files supports both "copy" and "cut".
    let gnome_copy = b"copy\nfile:///tmp/a.txt\nfile:///tmp/b%20c.txt\n";
    assert_eq!(
        parse_uri_list_for_file_drop(FileDropMimeKind::GnomeCopiedFiles, gnome_copy).unwrap(),
        ParsedUriList::Files(vec![
            PathBuf::from("/tmp/a.txt"),
            PathBuf::from("/tmp/b c.txt"),
        ])
    );
    let gnome_cut = b"cut\nfile:///tmp/moved.bin";
    assert_eq!(
        parse_uri_list_for_file_drop(FileDropMimeKind::GnomeCopiedFiles, gnome_cut).unwrap(),
        ParsedUriList::Files(vec![PathBuf::from("/tmp/moved.bin")])
    );

    // 3. Zero file:// URIs (browser link drag / comment-only) -> Passthrough.
    assert_eq!(
        parse_uri_list_for_file_drop(
            FileDropMimeKind::UriList,
            b"https://example.com/page?q=1\r\n"
        )
        .unwrap(),
        ParsedUriList::Passthrough
    );
    assert_eq!(
        parse_uri_list_for_file_drop(FileDropMimeKind::UriList, b"# just a comment\r\n").unwrap(),
        ParsedUriList::Passthrough
    );
    assert_eq!(
        parse_uri_list_for_file_drop(
            FileDropMimeKind::GnomeCopiedFiles,
            b"copy\nhttps://example.com/\n"
        )
        .unwrap(),
        ParsedUriList::Passthrough
    );

    // 4. Reject remote host, mixed schemes, NUL bytes (raw and %00), bad headers,
    //    bad UTF-8, > 32 files, and > 64 KiB URI lists.
    assert!(
        parse_uri_list_for_file_drop(
            FileDropMimeKind::UriList,
            b"file://remote-host/tmp/secret.txt\r\n"
        )
        .is_err()
    );
    assert!(
        parse_uri_list_for_file_drop(
            FileDropMimeKind::UriList,
            b"file:///tmp/a.txt\r\nhttps://example.com/\r\n"
        )
        .is_err()
    );
    assert!(
        parse_uri_list_for_file_drop(FileDropMimeKind::UriList, b"file:///tmp/a\0b.txt\r\n")
            .is_err()
    );
    assert!(
        parse_uri_list_for_file_drop(FileDropMimeKind::UriList, b"file:///tmp/a%00b.txt\r\n")
            .is_err()
    );
    assert!(parse_uri_list_for_file_drop(FileDropMimeKind::UriList, &[0xFF, 0xFE]).is_err());
    assert!(
        parse_uri_list_for_file_drop(
            FileDropMimeKind::GnomeCopiedFiles,
            b"move\nfile:///tmp/a.txt"
        )
        .is_err()
    );
    assert!(parse_uri_list_for_file_drop(FileDropMimeKind::GnomeCopiedFiles, b"").is_err());

    let mut exact_max = String::new();
    for i in 0..MAX_FILE_DND_FILE_COUNT {
        exact_max.push_str(&format!("file:///tmp/f{i}.txt\r\n"));
    }
    let ParsedUriList::Files(files) =
        parse_uri_list_for_file_drop(FileDropMimeKind::UriList, exact_max.as_bytes()).unwrap()
    else {
        panic!("expected Files for exact MAX_FILE_DND_FILE_COUNT");
    };
    assert_eq!(files.len(), MAX_FILE_DND_FILE_COUNT);

    let mut over_max = exact_max;
    over_max.push_str("file:///tmp/extra.txt\r\n");
    assert!(parse_uri_list_for_file_drop(FileDropMimeKind::UriList, over_max.as_bytes()).is_err());

    let oversized = vec![b'a'; MAX_FILE_DND_URI_LIST_BYTES + 1];
    assert!(parse_uri_list_for_file_drop(FileDropMimeKind::UriList, &oversized).is_err());
}

#[test]
fn test_sanitize_and_deduplicate_drop_filename() {
    assert_eq!(sanitize_drop_filename("../../etc/passwd"), "etcpasswd");
    assert_eq!(
        sanitize_drop_filename("a/b\\c\0d\ne\x7ff.txt"),
        "abcdef.txt"
    );
    assert_eq!(sanitize_drop_filename(".bashrc"), "bashrc");
    assert_eq!(sanitize_drop_filename("."), "file");
    assert_eq!(sanitize_drop_filename(".."), "file");
    assert_eq!(sanitize_drop_filename("..."), "file");
    assert_eq!(sanitize_drop_filename(" . . / \\ \t "), "file");
    assert_eq!(sanitize_drop_filename("  my report.pdf  "), "my report.pdf");

    // Multi-byte UTF-8 name exceeding 128 bytes preserves extension and char boundaries.
    let long_utf8 = format!("{}.txt", "🦀".repeat(40));
    let sanitized = sanitize_drop_filename(&long_utf8);
    assert!(sanitized.len() <= MAX_SANITIZED_FILENAME_BYTES);
    assert!(sanitized.ends_with(".txt"));
    assert!(sanitized.starts_with('🦀'));

    let long_no_ext = "あ".repeat(60);
    let sanitized_no_ext = sanitize_drop_filename(&long_no_ext);
    assert!(sanitized_no_ext.len() <= MAX_SANITIZED_FILENAME_BYTES);
    assert!(sanitized_no_ext.chars().all(|c| c == 'あ'));

    // Deduplication preserves extension and handles colliding basenames cleanly.
    let mut used = HashSet::new();
    assert_eq!(
        deduplicate_drop_filename("report.txt", &mut used),
        "report.txt"
    );
    assert_eq!(
        deduplicate_drop_filename("report.txt", &mut used),
        "report (2).txt"
    );
    assert_eq!(
        deduplicate_drop_filename("report.txt", &mut used),
        "report (3).txt"
    );
    assert_eq!(deduplicate_drop_filename("Makefile", &mut used), "Makefile");
    assert_eq!(
        deduplicate_drop_filename("Makefile", &mut used),
        "Makefile (2)"
    );

    // Colliding max-length UTF-8 names remain <= 128 bytes and unique.
    let mut used_long = HashSet::new();
    let d1 = deduplicate_drop_filename(&long_utf8, &mut used_long);
    let d2 = deduplicate_drop_filename(&long_utf8, &mut used_long);
    assert_ne!(d1, d2);
    assert!(d1.len() <= MAX_SANITIZED_FILENAME_BYTES);
    assert!(d2.len() <= MAX_SANITIZED_FILENAME_BYTES);
    assert!(d2.ends_with(" (2).txt"));
}

#[test]
fn test_format_rewritten_uri_list() {
    let paths = vec![
        PathBuf::from("/run/user/1000/wprs-drops/1/hello world.txt"),
        PathBuf::from("/run/user/1000/wprs-drops/1/doc#2%final.pdf"),
    ];

    let uri_list = format_rewritten_uri_list(FileDropMimeKind::UriList, &paths).unwrap();
    assert_eq!(
        std::str::from_utf8(&uri_list).unwrap(),
        "file:///run/user/1000/wprs-drops/1/hello%20world.txt\r\nfile:///run/user/1000/wprs-drops/1/doc%232%25final.pdf\r\n"
    );

    // GnomeCopiedFiles MUST always emit "copy\n" (never "cut").
    let gnome = format_rewritten_uri_list(FileDropMimeKind::GnomeCopiedFiles, &paths).unwrap();
    let gnome_str = std::str::from_utf8(&gnome).unwrap();
    assert!(gnome_str.starts_with("copy\n"));
    assert!(!gnome_str.starts_with("cut"));
    assert_eq!(
        gnome_str,
        "copy\nfile:///run/user/1000/wprs-drops/1/hello%20world.txt\nfile:///run/user/1000/wprs-drops/1/doc%232%25final.pdf"
    );

    // Empty and relative paths are rejected.
    assert!(format_rewritten_uri_list(FileDropMimeKind::UriList, &[]).is_err());
    assert!(
        format_rewritten_uri_list(FileDropMimeKind::UriList, &[PathBuf::from("relative.txt")])
            .is_err()
    );
}

#[test]
fn test_file_drop_transfer_validator_state_machine() {
    let limits = FileDropLimits {
        max_file_count: 2,
        max_file_bytes: 100,
        max_total_bytes: 150,
        max_staged_drop_bytes: 200,
        max_staged_drops: 2,
        staged_drop_ttl: Duration::from_secs(60),
    };

    // Happy path: 2 files (one 10-byte split across chunks + one 0-byte), colliding names.
    let mut v = FileDropTransferValidator::begin(FileDropMimeKind::GnomeCopiedFiles, 2, 10, limits)
        .unwrap();
    assert_eq!(v.on_file_start(0, "../../a.txt", 10).unwrap(), "a.txt");
    v.on_file_chunk(0, 4).unwrap();
    v.on_file_chunk(0, 6).unwrap();
    // Duplicate name gets deduplicated on receiver even if sender lied.
    assert_eq!(v.on_file_start(1, "a.txt", 0).unwrap(), "a (2).txt");
    v.on_complete().unwrap();

    // Begin rejections.
    assert!(FileDropTransferValidator::begin(FileDropMimeKind::UriList, 0, 0, limits).is_err());
    assert!(FileDropTransferValidator::begin(FileDropMimeKind::UriList, 3, 10, limits).is_err());
    assert!(FileDropTransferValidator::begin(FileDropMimeKind::UriList, 1, 151, limits).is_err());

    let small_budget = FileDropLimits {
        max_staged_drop_bytes: 50,
        ..limits
    };
    assert!(
        FileDropTransferValidator::begin(FileDropMimeKind::UriList, 1, 60, small_budget).is_err()
    );

    // Wrong file_index, oversized file, oversized chunk, extra bytes, premature complete.
    let mut v2 =
        FileDropTransferValidator::begin(FileDropMimeKind::UriList, 2, 20, limits).unwrap();
    assert!(v2.on_file_start(1, "out-of-order.txt", 10).is_err());
    assert!(v2.on_file_chunk(0, 5).is_err());
    assert!(v2.on_file_start(0, "too-big.txt", 101).is_err());
    assert!(v2.on_file_start(0, "over-total.txt", 21).is_err());
    assert_eq!(v2.on_file_start(0, "first.txt", 10).unwrap(), "first.txt");
    assert!(v2.on_file_chunk(0, 0).is_err());
    assert!(v2.on_file_chunk(0, FILE_DND_CHUNK_BYTES + 1).is_err());
    assert!(v2.on_file_chunk(1, 5).is_err());
    v2.on_file_chunk(0, 6).unwrap();
    assert!(v2.on_file_start(1, "second.txt", 10).is_err());
    assert!(v2.on_file_chunk(0, 5).is_err());
    v2.on_file_chunk(0, 4).unwrap();
    assert!(v2.on_complete().is_err());
    assert_eq!(v2.on_file_start(1, "second.txt", 10).unwrap(), "second.txt");
    v2.on_file_chunk(1, 9).unwrap();
    assert!(v2.on_complete().is_err());
    v2.on_file_chunk(1, 1).unwrap();
    v2.on_complete().unwrap();
}

#[test]
fn test_i19_validate_peer_file_dnd_trust_enforces_uid_pid_and_mount_namespace() {
    use std::ffi::OsStr;

    let ns_host = OsStr::new("mnt:[4026531840]");
    let ns_sandbox = OsStr::new("mnt:[4026532999]");

    assert!(validate_peer_file_dnd_trust(1000, 4242, 1000, Some(ns_host), Some(ns_host)).is_ok());

    // Different UID must fail closed.
    assert!(validate_peer_file_dnd_trust(1001, 4242, 1000, Some(ns_host), Some(ns_host)).is_err());
    // Invalid / missing PID (e.g. PID namespace boundary or zero) must fail closed.
    assert!(validate_peer_file_dnd_trust(1000, 0, 1000, Some(ns_host), Some(ns_host)).is_err());
    assert!(validate_peer_file_dnd_trust(1000, -1, 1000, Some(ns_host), Some(ns_host)).is_err());
    // Differing mount namespace (Flatpak / Bubblewrap container) must fail closed.
    assert!(
        validate_peer_file_dnd_trust(1000, 4242, 1000, Some(ns_host), Some(ns_sandbox)).is_err()
    );
    // Unreadable peer or self mount namespace must fail closed.
    assert!(validate_peer_file_dnd_trust(1000, 4242, 1000, Some(ns_host), None).is_err());
    assert!(validate_peer_file_dnd_trust(1000, 4242, 1000, None, Some(ns_host)).is_err());
}

#[cfg(not(miri))]
mod os_tests {
    use std::fs;
    use std::os::unix::fs::MetadataExt;
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::fs::symlink;
    use std::path::Path;
    use std::sync::atomic::AtomicU64;
    use std::sync::mpsc;

    use nix::sys::stat::Mode;
    use nix::unistd::mkfifo;

    use super::*;

    fn create_dir_0700(path: &Path) {
        fs::create_dir_all(path).unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
    }

    struct TempTestDir(PathBuf);

    impl TempTestDir {
        fn new(tag: &str) -> Self {
            static NEXT_ID: AtomicU64 = AtomicU64::new(1);
            let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let path =
                env::temp_dir().join(format!("wprs-file-dnd-test-{}-{id}-{tag}", process::id()));
            create_dir_0700(&path);
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempTestDir {
        fn drop(&mut self) {
            _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn test_open_validated_source_files_rejects_fifo_dir_and_oversized() {
        let dir = TempTestDir::new("source-validate");
        let fifo_path = dir.path().join("pipe.fifo");
        mkfifo(&fifo_path, Mode::S_IRUSR | Mode::S_IWUSR).unwrap();

        let limits = FileDropLimits {
            max_file_count: 4,
            max_file_bytes: 16,
            max_total_bytes: 24,
            ..FileDropLimits::default()
        };

        // FIFO must fail immediately without blocking on open(2).
        let start = Instant::now();
        let err =
            open_validated_source_files(std::slice::from_ref(&fifo_path), limits).unwrap_err();
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "FIFO open blocked unexpectedly: {:?}",
            start.elapsed()
        );
        assert!(
            err.to_string().contains("non-regular"),
            "unexpected err: {err}"
        );

        // Symlink to FIFO also fails immediately.
        let fifo_link = dir.path().join("link-to-fifo");
        symlink(&fifo_path, &fifo_link).unwrap();
        assert!(open_validated_source_files(&[fifo_link], limits).is_err());

        // I19: Symlink to regular file must be refused via O_NOFOLLOW.
        let secret_file = dir.path().join("secret.txt");
        fs::write(&secret_file, b"secret").unwrap();
        let regular_link = dir.path().join("link-to-secret.txt");
        symlink(&secret_file, &regular_link).unwrap();
        assert!(
            open_validated_source_files(&[regular_link], limits).is_err(),
            "I19: O_NOFOLLOW must reject symlink pointing to regular file"
        );

        // Directory is rejected.
        let sub_dir = dir.path().join("subdir");
        create_dir_0700(&sub_dir);
        assert!(open_validated_source_files(&[sub_dir], limits).is_err());

        // Oversized single file is rejected.
        let big_file = dir.path().join("big.bin");
        fs::write(&big_file, vec![0xAA; 17]).unwrap();
        assert!(open_validated_source_files(&[big_file], limits).is_err());

        // Two valid files exceeding aggregate total cap are rejected.
        let d1 = dir.path().join("d1");
        let d2 = dir.path().join("d2");
        create_dir_0700(&d1);
        create_dir_0700(&d2);
        let f1 = d1.join("same.txt");
        let f2 = d2.join("same.txt");
        fs::write(&f1, vec![b'a'; 15]).unwrap();
        fs::write(&f2, vec![b'b'; 15]).unwrap();
        assert!(open_validated_source_files(&[f1.clone(), f2.clone()], limits).is_err());

        // Within limits: colliding basenames deduplicate cleanly.
        fs::write(&f2, vec![b'b'; 9]).unwrap();
        let (validated, total) = open_validated_source_files(&[f1, f2], limits).unwrap();
        assert_eq!(total, 24);
        assert_eq!(validated.len(), 2);
        assert_eq!(validated[0].filename, "same.txt");
        assert_eq!(validated[1].filename, "same (2).txt");
    }

    #[test]
    fn test_drop_staging_store_permissions_symlink_eviction_ttl_and_cleanup() {
        let dir = TempTestDir::new("staging-store");

        // 1. Refuses symlinked base directory.
        let real_target = dir.path().join("real-target");
        create_dir_0700(&real_target);
        let symlink_base = dir.path().join("symlink-drops");
        symlink(&real_target, &symlink_base).unwrap();
        let mut sym_store =
            DropStagingStore::with_base_dir(symlink_base, FileDropLimits::default());
        let now = Instant::now();
        assert_eq!(
            sym_store.handle_message(
                FileDropMessage::Begin {
                    transfer_id: TransferId(1),
                    mime_kind: FileDropMimeKind::UriList,
                    file_count: 1,
                    total_bytes: 3,
                },
                now,
            ),
            FileDropOutcome::Aborted {
                transfer_id: TransferId(1),
            }
        );
        assert_eq!(sym_store.in_progress_count(), 0);

        // 2. Pre-existing 0755 base dir is tightened to 0700; drop dir is 0700; files are 0600.
        let staging_base = dir.path().join("drops");
        fs::create_dir(&staging_base).unwrap();
        fs::set_permissions(&staging_base, fs::Permissions::from_mode(0o755)).unwrap();

        // Prepare source files (including > 128 KiB multi-chunk file and colliding names).
        let src_a = dir.path().join("src_a");
        let src_b = dir.path().join("src_b");
        create_dir_0700(&src_a);
        create_dir_0700(&src_b);
        let big_payload: Vec<u8> = (0..(140 * 1024))
            .map(|i| ((i * 31 + 7) & 0xFF) as u8)
            .collect();
        let path_a = src_a.join("photo 1.bin");
        let path_b = src_b.join("photo 1.bin");
        let path_empty = src_a.join("empty.txt");
        fs::write(&path_a, &big_payload).unwrap();
        fs::write(&path_b, b"second copy").unwrap();
        fs::write(&path_empty, b"").unwrap();

        let limits = FileDropLimits {
            max_file_count: 8,
            max_file_bytes: 256 * 1024,
            max_total_bytes: 256 * 1024,
            max_staged_drop_bytes: 300 * 1024,
            max_staged_drops: 2,
            staged_drop_ttl: Duration::from_secs(60),
        };
        let mut store = DropStagingStore::with_base_dir(staging_base.clone(), limits);

        let cancel = AtomicBool::new(false);
        let mut wire_msgs = Vec::new();
        stream_validated_files(
            TransferId(10),
            FileDropMimeKind::UriList,
            &[path_a, path_b, path_empty],
            limits,
            &cancel,
            |msg, _| {
                wire_msgs.push(msg);
                true
            },
        );
        // Verify chunking stayed <= 64 KiB.
        assert!(wire_msgs.iter().any(|m| matches!(
            m,
            FileDropMessage::FileChunk { data, .. } if data.len() == FILE_DND_CHUNK_BYTES
        )));

        let mut outcome = FileDropOutcome::InProgress;
        for msg in wire_msgs {
            outcome = store.handle_message(msg, now);
        }
        let FileDropOutcome::Completed {
            transfer_id,
            rewritten_uri_list,
        } = outcome
        else {
            panic!("expected Completed outcome, got {outcome:?}");
        };
        assert_eq!(transfer_id, TransferId(10));
        assert_eq!(store.completed_drop_count(), 1);
        assert_eq!(store.completed_bytes(), (big_payload.len() + 11) as u64);

        // Verify base dir tightened to 0700, drop dir 0700, files 0600 and byte-exact.
        assert_eq!(fs::metadata(&staging_base).unwrap().mode() & 0o777, 0o700);
        let ParsedUriList::Files(staged_paths) =
            parse_uri_list_for_file_drop(FileDropMimeKind::UriList, &rewritten_uri_list).unwrap()
        else {
            panic!("expected rewritten file paths");
        };
        assert_eq!(staged_paths.len(), 3);
        let drop1_dir = staged_paths[0].parent().unwrap().to_path_buf();
        assert_eq!(fs::metadata(&drop1_dir).unwrap().mode() & 0o777, 0o700);
        for p in &staged_paths {
            assert_eq!(fs::metadata(p).unwrap().mode() & 0o777, 0o600);
        }
        assert_eq!(fs::read(&staged_paths[0]).unwrap(), big_payload);
        assert_eq!(fs::read(&staged_paths[1]).unwrap(), b"second copy");
        assert_eq!(fs::read(&staged_paths[2]).unwrap(), b"");
        assert_eq!(staged_paths[0].file_name().unwrap(), "photo 1.bin");
        assert_eq!(staged_paths[1].file_name().unwrap(), "photo 1 (2).bin");
        assert_eq!(staged_paths[2].file_name().unwrap(), "empty.txt");

        // 3. Partial abort deletes staging directory immediately.
        assert_eq!(
            store.handle_message(
                FileDropMessage::Begin {
                    transfer_id: TransferId(11),
                    mime_kind: FileDropMimeKind::UriList,
                    file_count: 1,
                    total_bytes: 10,
                },
                now,
            ),
            FileDropOutcome::InProgress
        );
        assert_eq!(
            store.handle_message(
                FileDropMessage::FileStart {
                    transfer_id: TransferId(11),
                    file_index: 0,
                    filename: "partial.txt".to_string(),
                    size: 10,
                },
                now,
            ),
            FileDropOutcome::InProgress
        );
        assert_eq!(store.in_progress_count(), 1);
        assert_eq!(
            store.handle_message(
                FileDropMessage::Abort {
                    transfer_id: TransferId(11),
                },
                now,
            ),
            FileDropOutcome::Aborted {
                transfer_id: TransferId(11),
            }
        );
        assert_eq!(store.in_progress_count(), 0);
        // Only drop1_dir remains inside staging_base.
        assert_eq!(fs::read_dir(&staging_base).unwrap().count(), 1);

        // 4. LRU byte eviction evicts drop 1 when drop 2 pushes over max_staged_drop_bytes (300 KiB).
        let t2 = now + Duration::from_secs(5);
        assert_eq!(
            store.handle_message(
                FileDropMessage::Begin {
                    transfer_id: TransferId(12),
                    mime_kind: FileDropMimeKind::GnomeCopiedFiles,
                    file_count: 1,
                    total_bytes: 180 * 1024,
                },
                t2,
            ),
            FileDropOutcome::InProgress
        );
        assert_eq!(
            store.handle_message(
                FileDropMessage::FileStart {
                    transfer_id: TransferId(12),
                    file_index: 0,
                    filename: "drop2.bin".to_string(),
                    size: 180 * 1024,
                },
                t2,
            ),
            FileDropOutcome::InProgress
        );
        for chunk in vec![0x5Au8; 180 * 1024].chunks(FILE_DND_CHUNK_BYTES) {
            assert_eq!(
                store.handle_message(
                    FileDropMessage::FileChunk {
                        transfer_id: TransferId(12),
                        file_index: 0,
                        data: chunk.to_vec(),
                    },
                    t2,
                ),
                FileDropOutcome::InProgress
            );
        }
        let FileDropOutcome::Completed {
            rewritten_uri_list: gnome_out,
            ..
        } = store.handle_message(
            FileDropMessage::Complete {
                transfer_id: TransferId(12),
            },
            t2,
        )
        else {
            panic!("drop 2 should complete");
        };
        assert!(
            std::str::from_utf8(&gnome_out)
                .unwrap()
                .starts_with("copy\n")
        );
        assert!(
            !drop1_dir.exists(),
            "drop 1 must be evicted by byte LRU cap"
        );
        assert_eq!(store.completed_drop_count(), 1);

        // 5. LRU count eviction (max_staged_drops = 2): add drop 3 and drop 4 -> drop 2 evicted.
        let stage_small = |store: &mut DropStagingStore, id: u64, ts: Instant| -> PathBuf {
            assert_eq!(
                store.handle_message(
                    FileDropMessage::Begin {
                        transfer_id: TransferId(id),
                        mime_kind: FileDropMimeKind::UriList,
                        file_count: 1,
                        total_bytes: 4,
                    },
                    ts,
                ),
                FileDropOutcome::InProgress
            );
            assert_eq!(
                store.handle_message(
                    FileDropMessage::FileStart {
                        transfer_id: TransferId(id),
                        file_index: 0,
                        filename: format!("f{id}.txt"),
                        size: 4,
                    },
                    ts,
                ),
                FileDropOutcome::InProgress
            );
            assert_eq!(
                store.handle_message(
                    FileDropMessage::FileChunk {
                        transfer_id: TransferId(id),
                        file_index: 0,
                        data: b"test".to_vec(),
                    },
                    ts,
                ),
                FileDropOutcome::InProgress
            );
            let FileDropOutcome::Completed {
                rewritten_uri_list, ..
            } = store.handle_message(
                FileDropMessage::Complete {
                    transfer_id: TransferId(id),
                },
                ts,
            )
            else {
                panic!("drop {id} must complete");
            };
            let ParsedUriList::Files(paths) =
                parse_uri_list_for_file_drop(FileDropMimeKind::UriList, &rewritten_uri_list)
                    .unwrap()
            else {
                panic!("expected rewritten path");
            };
            paths[0].parent().unwrap().to_path_buf()
        };

        let drop3_dir = stage_small(&mut store, 13, t2 + Duration::from_secs(10));
        assert_eq!(store.completed_drop_count(), 2);
        let drop4_dir = stage_small(&mut store, 14, t2 + Duration::from_secs(20));
        assert_eq!(store.completed_drop_count(), 2);
        assert!(drop3_dir.exists());
        assert!(drop4_dir.exists());

        // 6. TTL expiry reaps drop 3 before drop 4.
        assert_eq!(store.reap_expired(t2 + Duration::from_secs(71)), 1);
        assert!(!drop3_dir.exists());
        assert!(drop4_dir.exists());
        assert_eq!(store.completed_drop_count(), 1);

        // 7. `clear_all()` removes drop 4 without touching a sibling process's subdir.
        let sibling_dir = staging_base.join("other-proc-999");
        create_dir_0700(&sibling_dir);
        store.clear_all();
        assert!(!drop4_dir.exists());
        assert!(
            sibling_dir.exists(),
            "clear_all must not touch sibling subdirs"
        );
        assert_eq!(store.completed_drop_count(), 0);
        assert_eq!(store.completed_bytes(), 0);

        // Once sibling dir is gone, another drop + clear_all removes empty base_dir cleanly.
        fs::remove_dir(&sibling_dir).unwrap();
        let drop5_dir = stage_small(&mut store, 15, t2 + Duration::from_secs(30));
        assert!(drop5_dir.exists());
        store.clear_all();
        assert!(!drop5_dir.exists());
        assert!(!staging_base.exists());
    }

    #[test]
    fn test_outbound_tracker_concurrency_cap_and_cancel() {
        let dir = TempTestDir::new("outbound-tracker");
        let f = dir.path().join("data.bin");
        fs::write(&f, vec![0x42u8; 256 * 1024]).unwrap();

        let mut tracker = OutboundFileDropTracker::with_max_concurrent(1);
        let spawner = tracker.spawner();

        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();

        let spawned1 = spawner.spawn_transfer(
            TransferId(1),
            FileDropMimeKind::UriList,
            vec![f.clone()],
            FileDropLimits::default(),
            move |msg, _cancel| {
                if matches!(msg, FileDropMessage::Begin { .. }) {
                    _ = entered_tx.send(());
                    _ = release_rx.recv();
                }
                true
            },
        );
        assert!(spawned1);
        entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();

        // Second transfer rejected while cap (1) is saturated.
        let spawned2 = spawner.spawn_transfer(
            TransferId(2),
            FileDropMimeKind::UriList,
            vec![f.clone()],
            FileDropLimits::default(),
            |_, _| true,
        );
        assert!(!spawned2);

        // Cancelling wakes/stops the worker once unblocked and rotates the cancel token.
        tracker.cancel_all();
        _ = release_tx.send(());

        let deadline = Instant::now() + Duration::from_secs(5);
        while tracker.active_count.load(Ordering::Acquire) > 0 {
            assert!(Instant::now() < deadline, "cancelled worker did not exit");
            thread::sleep(Duration::from_millis(5));
        }

        // Fresh spawner after cancel_all works normally.
        let (done_tx, done_rx) = mpsc::channel();
        let spawner2 = tracker.spawner();
        assert!(spawner2.spawn_transfer(
            TransferId(3),
            FileDropMimeKind::UriList,
            vec![f],
            FileDropLimits::default(),
            move |msg, _cancel| {
                if matches!(msg, FileDropMessage::Complete { .. }) {
                    _ = done_tx.send(());
                }
                true
            },
        ));
        done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    }

    #[test]
    fn test_i19_verify_peer_credentials_for_file_dnd_live_procfs() {
        let self_uid = Uid::effective().as_raw();
        let self_pid = i32::try_from(process::id()).unwrap();
        assert!(verify_peer_credentials_for_file_dnd(self_uid, self_pid).is_ok());
        assert!(verify_peer_credentials_for_file_dnd(self_uid.wrapping_add(1), self_pid).is_err());
        assert!(verify_peer_credentials_for_file_dnd(self_uid, 0).is_err());
        assert!(verify_peer_credentials_for_file_dnd(self_uid, -5).is_err());
        // Non-existent PID fails closed on Linux because `/proc/<pid>/ns/mnt` is missing.
        #[cfg(target_os = "linux")]
        assert!(verify_peer_credentials_for_file_dnd(self_uid, i32::MAX).is_err());
    }

    #[test]
    fn test_k7_managed_drop_staging_store_offloads_io_and_bounds_queue() {
        use std::io::Read as _;

        use nix::unistd;
        use smithay::reexports::calloop::EventLoop;

        struct TestHost {
            store: ManagedDropStagingStore<Self>,
            pipe_pump: PipePump<Self>,
        }

        impl PipePumpHost for TestHost {
            fn pipe_pump_mut(&mut self) -> &mut PipePump<Self> {
                &mut self.pipe_pump
            }
        }

        impl FileDropStoreHost for TestHost {
            fn file_drop_store_mut(&mut self) -> &mut ManagedDropStagingStore<Self> {
                &mut self.store
            }
        }

        let dir = TempTestDir::new("k7-managed-worker");
        let staging_base = dir.path().join("drops");
        let mut event_loop: EventLoop<'static, TestHost> = EventLoop::try_new().unwrap();
        let lh = event_loop.handle();
        let mut host = TestHost {
            store: ManagedDropStagingStore::with_options(
                lh.clone(),
                staging_base.clone(),
                FileDropLimits::default(),
                4,
            ),
            pipe_pump: PipePump::new(lh),
        };

        // 1. Complete multi-chunk drop stages off-thread and delivers rewritten URI list via calloop.
        let (r_fd, w_fd) = unistd::pipe2(OFlag::O_CLOEXEC).unwrap();
        let tid = TransferId(101);
        host.pipe_pump.start_write(tid, w_fd);

        let payload_a = vec![0xABu8; 4096];
        let payload_b = vec![0xCDu8; 2048];
        let total = (payload_a.len() + payload_b.len()) as u64;
        for msg in [
            FileDropMessage::Begin {
                transfer_id: tid,
                mime_kind: FileDropMimeKind::UriList,
                file_count: 1,
                total_bytes: total,
            },
            FileDropMessage::FileStart {
                transfer_id: tid,
                file_index: 0,
                filename: "report.bin".to_string(),
                size: total,
            },
            FileDropMessage::FileChunk {
                transfer_id: tid,
                file_index: 0,
                data: payload_a.clone(),
            },
            FileDropMessage::FileChunk {
                transfer_id: tid,
                file_index: 0,
                data: payload_b.clone(),
            },
            FileDropMessage::Complete { transfer_id: tid },
        ] {
            handle_incoming_file_drop(msg, &mut host.store, &mut host.pipe_pump);
            // Pump briefly between messages when queue cap is tiny (4).
            event_loop
                .dispatch(Some(Duration::from_millis(5)), &mut host)
                .unwrap();
        }

        let deadline = Instant::now() + Duration::from_secs(5);
        while host.store.completed_drop_count() < 1 || !host.pipe_pump.is_empty() {
            assert!(
                Instant::now() < deadline,
                "K7 worker did not complete staged drop delivery in time"
            );
            event_loop
                .dispatch(Some(Duration::from_millis(10)), &mut host)
                .unwrap();
        }

        let mut uri_bytes = Vec::new();
        File::from(r_fd).read_to_end(&mut uri_bytes).unwrap();
        let ParsedUriList::Files(paths) =
            parse_uri_list_for_file_drop(FileDropMimeKind::UriList, &uri_bytes).unwrap()
        else {
            panic!("expected staged file path");
        };
        assert_eq!(paths.len(), 1);
        let staged_dir = paths[0].parent().unwrap().to_path_buf();
        assert!(staged_dir.starts_with(&staging_base));
        let mut expected = payload_a;
        expected.extend_from_slice(&payload_b);
        assert_eq!(fs::read(&paths[0]).unwrap(), expected);

        // 2. Bounded queue backpressure: flooding a 1-slot queue without
        //    blocking calloop returns immediate `Aborted` (never blocks).
        {
            let dir2 = TempTestDir::new("k7-backpressure");
            let bp_loop: EventLoop<'static, TestHost> = EventLoop::try_new().unwrap();
            let bp_lh = bp_loop.handle();
            let mut bp_host = TestHost {
                store: ManagedDropStagingStore::with_options(
                    bp_lh.clone(),
                    dir2.path().join("drops"),
                    FileDropLimits::default(),
                    1,
                ),
                pipe_pump: PipePump::new(bp_lh),
            };
            let bp_tid = TransferId(202);
            let mut saw_abort = false;
            let start = Instant::now();
            let _ = bp_host.store.enqueue_message(
                FileDropMessage::Begin {
                    transfer_id: bp_tid,
                    mime_kind: FileDropMimeKind::UriList,
                    file_count: 1,
                    total_bytes: (FILE_DND_CHUNK_BYTES * 256) as u64,
                },
                start,
            );
            let _ = bp_host.store.enqueue_message(
                FileDropMessage::FileStart {
                    transfer_id: bp_tid,
                    file_index: 0,
                    filename: "flood.bin".to_string(),
                    size: (FILE_DND_CHUNK_BYTES * 256) as u64,
                },
                start,
            );
            for _ in 0..256 {
                if let Some(FileDropOutcome::Aborted { transfer_id }) =
                    bp_host.store.enqueue_message(
                        FileDropMessage::FileChunk {
                            transfer_id: bp_tid,
                            file_index: 0,
                            data: vec![0x55u8; FILE_DND_CHUNK_BYTES],
                        },
                        start,
                    )
                {
                    assert_eq!(transfer_id, bp_tid);
                    saw_abort = true;
                    break;
                }
            }
            assert!(
                start.elapsed() < Duration::from_secs(2),
                "K7 enqueue_message must never block the event loop thread."
            );
            assert!(
                saw_abort || bp_host.store.in_progress_count() <= 1,
                "bounded queue must either abort cleanly under saturation or drain on worker"
            );
            bp_host.store.clear_all_sync();
            assert_eq!(bp_host.store.completed_drop_count(), 0);
            assert_eq!(bp_host.store.in_progress_count(), 0);
        }

        // 3. Clean-shutdown Drop synchronously reaps staged directories before returning.
        assert!(staged_dir.exists());
        drop(host);
        assert!(
            !staged_dir.exists(),
            "Drop of ManagedDropStagingStore must synchronously reap staged drops."
        );
    }
}
