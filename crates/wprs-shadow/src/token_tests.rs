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

use std::ffi::OsStr;
use std::path::Path;
use std::path::PathBuf;

use super::*;

#[test]
fn sanitize_desktop_name_valid_and_invalid() {
    assert_eq!(sanitize_desktop_name("KDE").expect("KDE"), "kde");
    assert_eq!(
        sanitize_desktop_name("ubuntu:GNOME").expect("ubuntu:GNOME"),
        "ubuntu-gnome"
    );
    assert_eq!(
        sanitize_desktop_name("plasma_wayland-6").expect("plasma"),
        "plasma_wayland-6"
    );

    for bad in [
        "",
        "..",
        "gnome/../kde",
        "gnome/kde",
        "gnome\\kde",
        ":gnome",
        "gnome:",
        "gnome::kde",
        "-gnome",
        "_kde",
        "kde plasma",
        "kde\0plasma",
        "kde\n",
    ] {
        assert!(
            sanitize_desktop_name(bad).is_err(),
            "expected err for {bad:?}"
        );
    }
    let too_long = "a".repeat(MAX_DESKTOP_NAME_LEN + 1);
    assert!(sanitize_desktop_name(&too_long).is_err());
}

#[test]
fn resolve_desktop_name_priority() {
    assert_eq!(
        resolve_desktop_name(Some("Hyprland"), Some("KDE"), Some("GNOME")).expect("override"),
        "hyprland"
    );
    assert_eq!(
        resolve_desktop_name(None, Some("KDE"), Some("GNOME")).expect("session"),
        "kde"
    );
    assert_eq!(
        resolve_desktop_name(None, Some(""), Some("ubuntu:GNOME")).expect("current fallback"),
        "ubuntu-gnome"
    );
    assert!(resolve_desktop_name(None, None, None).is_err());
}

#[test]
fn resolve_default_token_path_respects_xdg_spec() {
    let path = resolve_default_token_path(
        Some(OsStr::new("/var/lib/state")),
        Some(Path::new("/home/alice")),
        "kde",
    )
    .expect("absolute XDG_STATE_HOME");
    assert_eq!(
        path,
        PathBuf::from("/var/lib/state/wprs/shadow-tokens/kde.token")
    );

    // Relative XDG_STATE_HOME must be ignored per XDG Base Directory spec.
    let fallback = resolve_default_token_path(
        Some(OsStr::new("relative/state")),
        Some(Path::new("/home/alice")),
        "gnome",
    )
    .expect("HOME fallback");
    assert_eq!(
        fallback,
        PathBuf::from("/home/alice/.local/state/wprs/shadow-tokens/gnome.token")
    );

    assert!(resolve_default_token_path(None, None, "kde").is_err());
}

#[test]
fn validate_token_bounds_and_controls() {
    assert!(validate_token("abc-123_XYZ").is_ok());
    assert!(validate_token(&"x".repeat(MAX_TOKEN_BYTES)).is_ok());
    assert!(validate_token("").is_err());
    assert!(validate_token(&"x".repeat(MAX_TOKEN_BYTES + 1)).is_err());
    assert!(validate_token("tok\nen").is_err());
    assert!(validate_token("tok\0en").is_err());
}

#[test]
#[cfg_attr(miri, ignore)]
fn token_store_roundtrip_permissions_rotation_and_symlink_rejection() {
    use std::os::unix::fs::symlink;

    let mut rand_bytes = [0u8; 8];
    getrandom::fill(&mut rand_bytes).expect("getrandom");
    let suffix = u64::from_ne_bytes(rand_bytes);
    let base = env::temp_dir().join(format!("wprs-shadow-token-test-{suffix}"));
    let dir = base.join("shadow-tokens");
    let token_path = dir.join("kde.token");
    let store = TokenStore::new(token_path.clone());

    assert_eq!(store.load().expect("missing returns None"), None);
    assert!(!store.delete().expect("delete missing returns false"));

    store.save("token-v1").expect("save v1");
    let dir_mode = fs::metadata(&dir).expect("dir meta").permissions().mode() & 0o7777;
    let file_mode = fs::metadata(&token_path)
        .expect("file meta")
        .permissions()
        .mode()
        & 0o7777;
    assert_eq!(dir_mode, 0o700);
    assert_eq!(file_mode, 0o600);
    assert_eq!(store.load().expect("load v1").as_deref(), Some("token-v1"));

    // Rotate token atomically.
    store.save("token-v2").expect("save v2");
    assert_eq!(store.load().expect("load v2").as_deref(), Some("token-v2"));

    // Reject symlink target on load and save.
    let link_path = dir.join("symlink.token");
    symlink(&token_path, &link_path).expect("create symlink");
    let link_store = TokenStore::new(link_path);
    assert!(link_store.load().is_err());
    assert!(link_store.save("token-v3").is_err());

    assert!(store.delete().expect("delete existing returns true"));
    assert_eq!(store.load().expect("load after delete"), None);

    let _ = fs::remove_dir_all(&base);
}
