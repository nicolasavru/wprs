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

//! Integration tests for [`wprs_protocol::child_supervisor`].
//!
//! Kept in a dedicated integration-test binary so OS `fork`/`exec` calls in
//! `SupervisedChild::spawn` never run concurrently with Wayland socketpair
//! disconnect tests inside `--lib`.

use std::env;
use std::io;
use std::io::BufRead;
use std::io::BufReader;
use std::io::Read;
use std::os::fd::AsFd;
use std::os::fd::BorrowedFd;
use std::os::unix::process::ExitStatusExt;
use std::process::Command;
use std::process::ExitStatus;
use std::process::Stdio;
use std::thread;
use std::time::Duration;
use std::time::Instant;

use calloop::EventLoop;
use nix::errno::Errno;
use nix::libc;
use nix::poll;
use nix::poll::PollFd;
use nix::poll::PollFlags;
use nix::poll::PollTimeout;
use nix::sys::resource;
use nix::sys::resource::Resource;
use wprs_protocol::child_supervisor::ChildExitMonitor;
use wprs_protocol::child_supervisor::SupervisedChild;
use wprs_protocol::utils;

fn process_exists(pid: u32) -> bool {
    let pid = libc::pid_t::try_from(pid).expect("PID must fit in pid_t.");
    // SAFETY:
    // Operation: `libc::kill(pid, 0)`.
    // Contract: POSIX `kill(2)` with signal `0` performs existence and
    // permission checks without delivering a signal.
    // Evidence: `pid` is a validated positive `libc::pid_t`.
    let rc = unsafe { libc::kill(pid, 0) };
    if rc == 0 {
        true
    } else {
        io::Error::last_os_error().raw_os_error() != Some(libc::ESRCH)
    }
}

fn poll_timeout_ms(remaining: Duration) -> PollTimeout {
    if remaining.is_zero() {
        return PollTimeout::ZERO;
    }
    let millis = remaining.as_millis();
    let rounded = if !remaining.subsec_nanos().is_multiple_of(1_000_000) {
        millis.saturating_add(1)
    } else {
        millis
    };
    PollTimeout::try_from(rounded).unwrap_or(PollTimeout::MAX)
}

fn wait_for_fd_readable(fd: BorrowedFd<'_>, timeout: Duration) -> io::Result<bool> {
    let deadline = Instant::now() + timeout;
    loop {
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            return Ok(false);
        };
        let mut fds = [PollFd::new(fd, PollFlags::POLLIN)];
        match poll::poll(&mut fds, poll_timeout_ms(remaining)) {
            Ok(0) => {},
            Ok(_) => {
                if fds[0].revents().is_some_and(|flags| {
                    flags.intersects(PollFlags::POLLIN | PollFlags::POLLERR | PollFlags::POLLHUP)
                }) {
                    return Ok(true);
                }
            },
            Err(Errno::EINTR) => {},
            Err(err) => return Err(io::Error::from_raw_os_error(err as i32)),
        }
    }
}

fn read_line_with_timeout<R: AsFd + Read>(
    reader: &mut BufReader<R>,
    timeout: Duration,
) -> io::Result<String> {
    let deadline = Instant::now() + timeout;
    loop {
        if !reader.buffer().is_empty() {
            let mut line = String::new();
            reader.read_line(&mut line)?;
            return Ok(line);
        }
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "Timed out waiting for line from child pipe.",
            ));
        };
        let mut fds = [PollFd::new(reader.get_ref().as_fd(), PollFlags::POLLIN)];
        match poll::poll(&mut fds, poll_timeout_ms(remaining)) {
            Ok(0) => {},
            Ok(_) => {
                let mut line = String::new();
                reader.read_line(&mut line)?;
                return Ok(line);
            },
            Err(Errno::EINTR) => {},
            Err(err) => return Err(io::Error::from_raw_os_error(err as i32)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg_attr(miri, ignore)] // Spawns real OS processes and uses Linux pidfd/calloop epoll.
    fn already_zombie_and_early_exiting_children_wake_calloop_and_reap_cleanly() {
        // Case 1: Child exits BEFORE `ChildExitMonitor::register`, remaining a
        // zombie while `pidfd_open` succeeds and returns an immediately-readable fd.
        let (mut done_rx, done_tx) = io::pipe().expect("Failed to create synchronization pipe.");
        let mut zombie_cmd = Command::new("/bin/sh");
        zombie_cmd
            .args(["-c", "exit 42"])
            .stdin(Stdio::null())
            .stdout(Stdio::from(done_tx))
            .stderr(Stdio::null());
        let zombie_child =
            SupervisedChild::spawn(zombie_cmd).expect("Failed to spawn zombie child.");
        let zombie_pid = zombie_child.id();

        // Wait for pipe EOF, guaranteeing the child has finished executing and
        // entered the zombie state BEFORE we register it with `calloop`.
        let mut eof_buf = [0u8; 8];
        assert_eq!(
            done_rx
                .read(&mut eof_buf)
                .expect("Failed waiting for child pipe EOF."),
            0,
        );
        // Also wait until `pidfd` reports readable so the kernel exit transition is
        // complete before registration.
        assert!(
            wait_for_fd_readable(zombie_child.pidfd(), Duration::from_secs(2))
                .expect("Failed polling zombie pidfd."),
            "Zombie pidfd should be immediately readable.",
        );

        let mut event_loop: EventLoop<'static, Vec<ExitStatus>> =
            EventLoop::try_new().expect("Failed to create calloop EventLoop.");
        let zombie_monitor = ChildExitMonitor::register(
            zombie_child,
            &event_loop.handle(),
            |status, statuses: &mut Vec<ExitStatus>| {
                statuses.push(status);
            },
        )
        .expect("Failed to register zombie monitor.");

        // Case 2: Child exits shortly AFTER registration while the loop is running.
        let mut delayed_cmd = Command::new("/bin/sh");
        delayed_cmd
            .args(["-c", "sleep 0.03; exit 7"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        let delayed_child =
            SupervisedChild::spawn(delayed_cmd).expect("Failed to spawn delayed child.");
        let delayed_pid = delayed_child.id();
        let delayed_monitor = ChildExitMonitor::register(
            delayed_child,
            &event_loop.handle(),
            |status, statuses: &mut Vec<ExitStatus>| {
                statuses.push(status);
            },
        )
        .expect("Failed to register delayed monitor.");

        let mut statuses = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(5);
        while statuses.len() < 2 {
            assert!(
                Instant::now() < deadline,
                "Timed out waiting for calloop pidfd wakeups; observed: {statuses:?}",
            );
            event_loop
                .dispatch(Some(Duration::from_millis(100)), &mut statuses)
                .expect("calloop dispatch failed.");
        }

        let codes: Vec<Option<i32>> = statuses.iter().map(ExitStatus::code).collect();
        assert!(
            codes.contains(&Some(42)) && codes.contains(&Some(7)),
            "Expected exit codes 42 and 7, got {statuses:?}",
        );
        assert!(
            !process_exists(zombie_pid),
            "Zombie child {zombie_pid} must be reaped.",
        );
        assert!(
            !process_exists(delayed_pid),
            "Delayed child {delayed_pid} must be reaped.",
        );

        // Dropping the loop first and then shutting down already-reaped monitors
        // returns the cached ExitStatus immediately.
        drop(event_loop);
        assert_eq!(
            zombie_monitor
                .shutdown(Duration::from_secs(1))
                .expect("Shutdown on reaped zombie monitor failed.")
                .code(),
            Some(42),
        );
        assert_eq!(
            delayed_monitor
                .shutdown(Duration::from_secs(1))
                .expect("Shutdown on reaped delayed monitor failed.")
                .code(),
            Some(7),
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)] // Spawns real OS processes and uses Linux pidfd signals.
    fn cooperative_child_exits_cleanly_on_sigterm() {
        let (ready_rx, ready_tx) = io::pipe().expect("Failed to create ready pipe.");
        let mut cmd = Command::new("/bin/sh");
        cmd.args([
        "-c",
        concat!(
            "child=''\n",
            "on_term() { [ -n \"$child\" ] && kill \"$child\" 2>/dev/null || true; printf 'TERM\\n'; exit 0; }\n",
            "trap on_term TERM\n",
            "sleep 60 >/dev/null 2>&1 &\n",
            "child=$!\n",
            "printf 'READY\\n'\n",
            "wait \"$child\"\n",
        ),
    ])
    .stdin(Stdio::null())
    .stdout(Stdio::from(ready_tx))
    .stderr(Stdio::null());

        let child = SupervisedChild::spawn(cmd).expect("Failed to spawn cooperative child.");
        let pid = child.id();

        let mut reader = BufReader::new(ready_rx);
        let ready = read_line_with_timeout(&mut reader, Duration::from_secs(5))
            .expect("Failed waiting for cooperative child readiness.");
        assert_eq!(ready, "READY\n");

        let start = Instant::now();
        let status = child
            .shutdown(Duration::from_secs(2))
            .expect("Cooperative child shutdown failed.");
        let elapsed = start.elapsed();

        assert!(
            status.success(),
            "Expected clean exit 0 from SIGTERM handler, got {status:?}",
        );
        assert!(
            elapsed < Duration::from_secs(1),
            "Cooperative child should exit well within grace period, took {elapsed:?}",
        );
        assert!(
            !process_exists(pid),
            "Cooperative child {pid} must be reaped.",
        );

        let term_line = read_line_with_timeout(&mut reader, Duration::from_secs(2))
            .expect("Failed reading TERM confirmation.");
        assert_eq!(term_line, "TERM\n");
    }

    #[test]
    #[cfg_attr(miri, ignore)] // Spawns real OS processes and uses Linux pidfd signals.
    fn uncooperative_child_escalates_to_sigkill_after_grace_period() {
        let (ready_rx, ready_tx) = io::pipe().expect("Failed to create ready pipe.");
        let mut cmd = Command::new("/bin/sh");
        cmd.args(["-c", "trap '' TERM; printf 'ARMED\\n'; exec sleep 60"])
            .stdin(Stdio::null())
            .stdout(Stdio::from(ready_tx))
            .stderr(Stdio::null());

        let child = SupervisedChild::spawn(cmd).expect("Failed to spawn uncooperative child.");
        let pid = child.id();

        let mut reader = BufReader::new(ready_rx);
        let armed = read_line_with_timeout(&mut reader, Duration::from_secs(5))
            .expect("Failed waiting for uncooperative child to ignore SIGTERM.");
        assert_eq!(armed, "ARMED\n");

        let grace = Duration::from_millis(150);
        let start = Instant::now();
        let status = child
            .shutdown(grace)
            .expect("Uncooperative child shutdown failed.");
        let elapsed = start.elapsed();

        assert_eq!(
            status.signal(),
            Some(libc::SIGKILL),
            "Expected SIGKILL escalation after grace period, got {status:?}",
        );
        assert!(
            elapsed >= grace,
            "Expected shutdown to wait at least {grace:?} before SIGKILL, took {elapsed:?}",
        );
        assert!(
            elapsed < Duration::from_secs(2),
            "Expected prompt SIGKILL escalation after {grace:?}, took {elapsed:?}",
        );
        assert!(!process_exists(pid), "Killed child {pid} must be reaped.");
    }

    #[test]
    #[cfg_attr(miri, ignore)] // Spawns real OS processes and uses Linux pidfd signals.
    fn drop_terminates_and_reaps_running_child_and_monitor() {
        let mut cmd = Command::new("/bin/sh");
        cmd.args(["-c", "exec sleep 60"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());

        let child = SupervisedChild::spawn(cmd).expect("Failed to spawn monitored child.");
        let pid = child.id();

        let event_loop: EventLoop<'static, ()> =
            EventLoop::try_new().expect("Failed to create EventLoop.");
        let monitor = ChildExitMonitor::register(child, &event_loop.handle(), |_, _| {})
            .expect("Failed to register ChildExitMonitor.");

        // Dropping the monitor while the event loop is still alive must unregister
        // the pidfd and immediately terminate and reap the child.
        drop(monitor);
        assert!(
            !process_exists(pid),
            "Dropping ChildExitMonitor must terminate and reap child {pid}.",
        );
        drop(event_loop);
    }

    #[test]
    #[cfg_attr(miri, ignore)] // Spawns helper + grandchild OS processes to verify Linux PR_SET_PDEATHSIG.
    fn pdeathsig_terminates_grandchild_when_parent_is_sigkilled() {
        const HELPER_ENV: &str = "WPRS_TEST_PDEATHSIG_HELPER";

        if env::var_os(HELPER_ENV).is_some() {
            let mut grandchild_cmd = Command::new("/bin/sh");
            grandchild_cmd
            .args([
                "-c",
                concat!(
                    "child=''\n",
                    "on_term() { [ -n \"$child\" ] && kill \"$child\" 2>/dev/null || true; printf 'SIGTERM\\n' >&2; exit 0; }\n",
                    "trap on_term TERM\n",
                    "sleep 60 >/dev/null 2>&1 &\n",
                    "child=$!\n",
                    "printf 'READY\\n' >&2\n",
                    "wait \"$child\"\n",
                ),
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit());
            let _grandchild =
                SupervisedChild::spawn(grandchild_cmd).expect("Helper failed to spawn grandchild.");
            // Keep the helper's spawning thread alive until the outer test sends SIGKILL.
            thread::sleep(Duration::from_secs(60));
            return;
        }

        let exe = env::current_exe().expect("Failed to locate test executable.");
        let mut helper = Command::new(exe)
            .args([
                "--exact",
                "tests::pdeathsig_terminates_grandchild_when_parent_is_sigkilled",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(HELPER_ENV, "1")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .expect("Failed to spawn pdeathsig helper process.");

        let stderr = helper.stderr.take().expect("Helper stderr pipe missing.");
        let mut reader = BufReader::new(stderr);

        let ready = read_line_with_timeout(&mut reader, Duration::from_secs(5))
            .expect("Timed out waiting for grandchild READY line.");
        assert_eq!(ready, "READY\n");

        // Abruptly SIGKILL the helper; the kernel must deliver PR_SET_PDEATHSIG
        // (SIGTERM) to the grandchild so it exits cleanly and closes the pipe.
        helper.kill().expect("Failed to SIGKILL helper.");
        let helper_status = helper.wait().expect("Failed to reap SIGKILLed helper.");
        assert_eq!(helper_status.signal(), Some(libc::SIGKILL));

        let term = read_line_with_timeout(&mut reader, Duration::from_secs(5))
            .expect("Grandchild did not receive SIGTERM after helper was SIGKILLed.");
        assert_eq!(term, "SIGTERM\n");

        // Next read must return EOF (0 bytes), proving the grandchild exited and
        // closed the last write end of the pipe.
        let eof = read_line_with_timeout(&mut reader, Duration::from_secs(5))
            .expect("Timed out waiting for pipe EOF after grandchild SIGTERM.");
        assert!(
            eof.is_empty(),
            "Expected pipe EOF after grandchild exited, got {eof:?}",
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)] // Spawns a subprocess and invokes getrlimit/setrlimit syscalls.
    fn raise_nofile_soft_limit_caps_at_hard_limit_without_lowering() {
        const HELPER_ENV: &str = "WPRS_NOFILE_HELPER";
        if env::var_os(HELPER_ENV).is_some() {
            let (orig_soft, orig_hard) =
                resource::getrlimit(Resource::RLIMIT_NOFILE).expect("getrlimit failed.");
            let test_hard = orig_hard.min(4096);
            let test_soft = test_hard.min(512).min(orig_soft);
            resource::setrlimit(Resource::RLIMIT_NOFILE, test_soft, test_hard)
                .expect("Lowering RLIMIT_NOFILE in helper subprocess failed.");
            assert_eq!(
                resource::getrlimit(Resource::RLIMIT_NOFILE).unwrap(),
                (test_soft, test_hard),
            );

            // Requesting 65_536 must raise soft cleanly up to `test_hard` without
            // failing or exceeding `rlim_max`.
            let raised = utils::raise_nofile_soft_limit(utils::DEFAULT_NOFILE_SOFT_LIMIT);
            assert_eq!(raised, Some(test_hard));
            assert_eq!(
                resource::getrlimit(Resource::RLIMIT_NOFILE).unwrap(),
                (test_hard, test_hard),
            );

            // Requesting a lower target must never lower the already-higher soft limit.
            let kept = utils::raise_nofile_soft_limit(test_soft);
            assert_eq!(kept, Some(test_hard));
            assert_eq!(
                resource::getrlimit(Resource::RLIMIT_NOFILE).unwrap(),
                (test_hard, test_hard),
            );
            return;
        }

        let exe = env::current_exe().expect("Failed to locate test executable.");
        let output = Command::new(exe)
            .args([
                "--exact",
                "tests::raise_nofile_soft_limit_caps_at_hard_limit_without_lowering",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(HELPER_ENV, "1")
            .output()
            .expect("Failed to spawn RLIMIT_NOFILE helper subprocess.");
        assert!(
            output.status.success(),
            "RLIMIT_NOFILE helper failed: status={:?}\nstdout:\n{}\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }
}
