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

use std::os::unix::fs::PermissionsExt;

use super::*;

#[test]
fn resolve_user_socket_path_expands_uid_and_relative_paths() {
    let runtime = Path::new("/run/user/1042");
    assert_eq!(
        resolve_user_socket_path(Path::new("/run/user/{uid}/wprs.sock"), 1042, runtime),
        PathBuf::from("/run/user/1042/wprs.sock")
    );
    assert_eq!(
        resolve_user_socket_path(Path::new("audiofwd.sock"), 1042, runtime),
        PathBuf::from("/run/user/1042/audiofwd.sock")
    );
    assert_eq!(
        resolve_user_socket_path(Path::new("/tmp/fixed.sock"), 1042, runtime),
        PathBuf::from("/tmp/fixed.sock")
    );
}

#[test]
fn should_call_setgroups_handles_rootless_userns_and_fails_closed_on_uid_change() {
    // Root dropping to another user must always call setgroups even if denied.
    assert!(should_call_setgroups(0, 0, 1000, 1000, true));
    assert!(should_call_setgroups(0, 0, 1000, 1000, false));
    // Root staying root in normal namespace calls setgroups; in userns with
    // `/proc/self/setgroups == deny`, skips setgroups cleanly.
    assert!(should_call_setgroups(0, 0, 0, 0, false));
    assert!(!should_call_setgroups(0, 0, 0, 0, true));
    // Non-root staying same uid/gid never needs setgroups.
    assert!(!should_call_setgroups(1000, 1000, 1000, 1000, false));
    assert!(!should_call_setgroups(1000, 1000, 1000, 1000, true));
}

#[test]
fn build_worker_args_forwards_configured_options_and_worker_fd() {
    let cfg = WorkerLaunchConfig {
        proxy_bin: PathBuf::from("/usr/bin/wprs-web-proxy"),
        auto_start_desktop: true,
        desktop_service: "wprs-desktop.service".to_string(),
        allow_de: vec!["sway".to_string(), "labwc".to_string()],
        allow_desktop_app: vec!["foot".to_string()],
        apps_config: Some(PathBuf::from("/etc/wprs/apps.json")),
        app_desktop_dirs: vec![PathBuf::from("/usr/share/applications")],
        wprsd_socket: Some(PathBuf::from("/run/user/{uid}/wprs.sock")),
        wprsd_control_socket: Some(PathBuf::from("wprsd-ctrl.sock")),
        audiofwd_socket: Some(PathBuf::from("/run/user/{uid}/audiofwd.sock")),
        log_level: "debug".to_string(),
        runtime_dir_override: None,
    };
    let account = UserAccount {
        username: "alice".to_string(),
        uid: 1001,
        gid: 1001,
        home: PathBuf::from("/home/alice"),
        shell: "/bin/bash".to_string(),
    };

    let args = build_worker_args(&cfg, &account, 7);
    let strs: Vec<&str> = args.iter().map(|s| s.to_str().unwrap()).collect();
    assert_eq!(
        strs,
        vec![
            "--worker-fd",
            "7",
            "--trust-proxy",
            "--desktop-service",
            "wprs-desktop.service",
            "--log-level",
            "debug",
            "--auto-start-desktop",
            "--allow-de",
            "sway",
            "--allow-de",
            "labwc",
            "--allow-desktop-app",
            "foot",
            "--apps-config",
            "/etc/wprs/apps.json",
            "--app-desktop-dirs",
            "/usr/share/applications",
            "--wprsd-socket",
            "/run/user/1001/wprs.sock",
            "--wprsd-control-socket",
            "/run/user/1001/wprsd-ctrl.sock",
            "--audiofwd-socket",
            "/run/user/1001/audiofwd.sock",
        ]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn privilege_dropping_spawner_execs_same_uid_child_with_null_stderr_and_reaps() {
    let dir = std::env::temp_dir().join(format!(
        "wprs-web-session-worker-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let probe_tmp = dir.join("fd2_target.tmp");
    let probe_out = dir.join("fd2_target.txt");
    let script_path = dir.join("probe-worker.sh");
    let script = format!(
        "#!/bin/sh\nreadlink /proc/self/fd/2 > '{}' && mv '{}' '{}'\nexec sleep 30\n",
        probe_tmp.display(),
        probe_tmp.display(),
        probe_out.display()
    );
    std::fs::write(&script_path, script).unwrap();
    std::fs::set_permissions(&script_path, std::fs::Permissions::from_mode(0o755)).unwrap();

    let uid = nix::unistd::Uid::effective().as_raw();
    let gid = nix::unistd::Gid::effective().as_raw();
    let cfg = WorkerLaunchConfig {
        proxy_bin: script_path,
        auto_start_desktop: false,
        desktop_service: "wprs-desktop.service".to_string(),
        allow_de: vec![],
        allow_desktop_app: vec![],
        apps_config: None,
        app_desktop_dirs: vec![],
        wprsd_socket: None,
        wprsd_control_socket: None,
        audiofwd_socket: None,
        log_level: "info".to_string(),
        runtime_dir_override: None,
    };
    let account = UserAccount {
        username: "tester".to_string(),
        uid,
        gid,
        home: dir.clone(),
        shell: "/bin/sh".to_string(),
    };

    let spawner = PrivilegeDroppingSpawner::new(cfg);
    let env = vec![
        ("USER".to_string(), "tester".to_string()),
        (
            "PATH".to_string(),
            crate::passwd::DEFAULT_WORKER_PATH.to_string(),
        ),
    ];
    let (_chan, mut worker) = spawner.spawn_worker(&account, &[gid], &env).unwrap();
    assert!(worker.pid() > 0);

    // Wait briefly for the spawned script to record `/proc/self/fd/2` target.
    #[cfg(target_os = "linux")]
    {
        let deadline = BootTime::now() + Duration::from_secs(3);
        while !probe_out.exists() && BootTime::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }
        let target = std::fs::read_to_string(&probe_out).unwrap_or_default();
        assert_eq!(
            target.trim(),
            "/dev/null",
            "Per-user worker fd 2 must point to /dev/null rather than inheriting root stderr."
        );
    }

    worker.terminate_and_reap(Duration::from_millis(500));
    assert!(worker.try_wait().unwrap());

    // Spawning with a different UID when unprivileged must fail hard in pre_exec.
    if uid != 0 {
        let other = UserAccount {
            username: "other".to_string(),
            uid: uid.saturating_add(1),
            gid,
            home: dir.clone(),
            shell: "/bin/sh".to_string(),
        };
        assert!(spawner.spawn_worker(&other, &[gid], &env).is_err());
    }

    let _ = std::fs::remove_dir_all(&dir);
}
