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

//! Race-free Linux child process supervision using `PR_SET_PDEATHSIG`,
//! `pidfd_open(2)`, and `pidfd_send_signal(2)`, integrated directly with
//! `calloop` without background waiter threads or `SIGCHLD` handlers.

use std::fmt;
use std::io;
use std::mem;
use std::os::fd::AsFd;
use std::os::fd::AsRawFd;
use std::os::fd::BorrowedFd;
use std::os::fd::FromRawFd;
use std::os::fd::OwnedFd;
use std::os::fd::RawFd;
use std::os::unix::process::CommandExt;
use std::process;
use std::process::Child;
use std::process::Command;
use std::process::ExitStatus;
use std::ptr;
use std::time::Duration;
use std::time::Instant;

use calloop::Dispatcher;
use calloop::EventSource;
use calloop::Interest;
use calloop::LoopHandle;
use calloop::Mode;
use calloop::Poll;
use calloop::PostAction;
use calloop::Readiness;
use calloop::RegistrationToken;
use calloop::Token;
use calloop::TokenFactory;
use calloop::generic::Generic;
use nix::errno::Errno;
use nix::libc;
use nix::poll;
use nix::poll::PollFd;
use nix::poll::PollFlags;
use nix::poll::PollTimeout;

use crate::prelude::*;

/// Converts a remaining wait duration to a [`PollTimeout`], rounding any
/// non-zero sub-millisecond remainder up to `1 ms` so `poll(2)` does not
/// busy-spin near the deadline, and clamping durations beyond `i32::MAX` ms to
/// [`PollTimeout::MAX`].
fn poll_timeout_from_remaining(remaining: Duration) -> PollTimeout {
    if remaining.is_zero() {
        return PollTimeout::ZERO;
    }
    let millis = remaining.as_millis();
    let rounded_millis = if !remaining.subsec_nanos().is_multiple_of(1_000_000) {
        millis.saturating_add(1)
    } else {
        millis
    };
    PollTimeout::try_from(rounded_millis).unwrap_or(PollTimeout::MAX)
}

fn open_pidfd(pid: u32) -> io::Result<OwnedFd> {
    let pid = libc::pid_t::try_from(pid).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("Child PID {pid} exceeds libc::pid_t range."),
        )
    })?;
    // SAFETY:
    // Operation: `libc::syscall(SYS_pidfd_open, pid, 0)`.
    // Contract: Linux `pidfd_open(2)` takes `(pid_t pid, unsigned int flags)`
    // with `flags == 0` and returns a new `O_CLOEXEC` file descriptor on
    // success or `-1` with `errno` set on error.
    // Evidence: `pid` is a valid `libc::pid_t` and `flags` is `0 as c_uint`.
    let raw_fd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0 as libc::c_uint) };
    if raw_fd < 0 {
        return Err(io::Error::last_os_error());
    }
    let raw_fd = RawFd::try_from(raw_fd).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("pidfd_open returned out-of-range descriptor {raw_fd}."),
        )
    })?;
    // SAFETY:
    // Operation: `OwnedFd::from_raw_fd(raw_fd)`.
    // Contract from `OwnedFd::from_raw_fd`: `raw_fd` must be a valid open file
    // descriptor (`!= -1`) with exclusive ownership transferred to `OwnedFd`.
    // Evidence: `SYS_pidfd_open` returned a non-negative descriptor fitting in
    // `RawFd`, freshly created by the kernel and owned exclusively here.
    // Postcondition: the returned `OwnedFd` owns `raw_fd` and closes it on
    // drop.
    Ok(unsafe { OwnedFd::from_raw_fd(raw_fd) })
}

fn pidfd_send_signal(pidfd: BorrowedFd<'_>, sig: libc::c_int) -> io::Result<()> {
    // SAFETY:
    // Operation: `libc::syscall(SYS_pidfd_send_signal, pidfd, sig, NULL, 0)`.
    // Contract: Linux `pidfd_send_signal(2)` takes `(int pidfd, int sig,
    // siginfo_t *info, unsigned int flags)`. Passing a null `info` pointer is
    // documented to send default `SI_USER` siginfo; `flags` must be `0`.
    // Evidence:
    // - `pidfd` is a `BorrowedFd<'_>`, so its raw fd is guaranteed open for
    //   the duration of the syscall.
    // - `ptr::null::<libc::siginfo_t>()` is valid per `pidfd_send_signal(2)`.
    // - `flags` is `0 as libc::c_uint`.
    let rc = unsafe {
        libc::syscall(
            libc::SYS_pidfd_send_signal,
            pidfd.as_raw_fd(),
            sig,
            ptr::null::<libc::siginfo_t>(),
            0 as libc::c_uint,
        )
    };
    if rc < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

/// Waits up to `grace_period` for `pidfd` to signal process exit (`POLLIN`),
/// handling `EINTR` against the remaining deadline without busy-waiting.
fn wait_for_pidfd_exit(pidfd: BorrowedFd<'_>, grace_period: Duration) -> io::Result<bool> {
    let deadline = Instant::now().checked_add(grace_period);
    loop {
        let timeout = match deadline {
            Some(deadline) => match deadline.checked_duration_since(Instant::now()) {
                Some(remaining) if !remaining.is_zero() => poll_timeout_from_remaining(remaining),
                _ if grace_period.is_zero() => PollTimeout::ZERO,
                _ => return Ok(false),
            },
            None => PollTimeout::MAX,
        };

        let mut poll_fds = [PollFd::new(pidfd, PollFlags::POLLIN)];
        match poll::poll(&mut poll_fds, timeout) {
            Ok(0) => {
                if grace_period.is_zero() || deadline.is_some_and(|d| Instant::now() >= d) {
                    return Ok(false);
                }
            },
            Ok(_) => {
                if poll_fds[0].revents().is_some_and(|flags| {
                    flags.intersects(PollFlags::POLLIN | PollFlags::POLLERR | PollFlags::POLLHUP)
                }) {
                    return Ok(true);
                }
                if grace_period.is_zero() || deadline.is_some_and(|d| Instant::now() >= d) {
                    return Ok(false);
                }
            },
            Err(Errno::EINTR) => {},
            Err(err) => return Err(io::Error::from_raw_os_error(err as i32)),
        }
    }
}

#[derive(Debug)]
enum ChildState {
    Running(Child),
    Exited(ExitStatus),
}

/// Supervised Linux child process monitored via a pidfd and protected against
/// orphaning on parent death via `PR_SET_PDEATHSIG(SIGTERM)`.
///
/// Implements `calloop::EventSource` yielding [`ExitStatus`] when the child
/// terminates, and shuts down and reaps the child automatically on drop if not
/// explicitly shut down via [`Self::shutdown`].
#[must_use = "dropping `SupervisedChild` terminates and reaps the child process"]
#[derive(Debug)]
pub struct SupervisedChild {
    pid: u32,
    pidfd: Generic<OwnedFd>,
    state: ChildState,
}

impl SupervisedChild {
    /// Spawns `cmd` with `PR_SET_PDEATHSIG(SIGTERM)` installed in a race-free
    /// `pre_exec` hook and opens a Linux pidfd for PID-reuse-proof monitoring
    /// and signaling.
    ///
    /// Because Linux delivers `PR_SET_PDEATHSIG` when the spawning thread
    /// exits, callers must invoke `spawn` from a thread that outlives the
    /// child (such as the main event-loop thread).
    pub fn spawn(mut cmd: Command) -> io::Result<Self> {
        let parent_pid = libc::pid_t::try_from(process::id()).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "Current PID exceeds libc::pid_t range.",
            )
        })?;

        // SAFETY:
        // Operation: `CommandExt::pre_exec` invoking `mem::zeroed`,
        // `libc::sigemptyset`, `libc::sigaction`, `libc::prctl`,
        // `libc::getppid`, `libc::raise`, and `libc::_exit`.
        // Contract from `CommandExt::pre_exec`: the closure runs in the child
        // after `fork` and before `exec` and must only execute
        // async-signal-safe operations without allocating, locking, or
        // unwinding.
        // Evidence:
        // - The closure captures only `parent_pid: libc::pid_t` (`Copy`, zero
        //   heap allocation or drop glue).
        // - `libc::sigaction` is a C POD struct for which all-zeros is a valid
        //   initial representation; `sa_mask` is initialized by `sigemptyset`.
        // - Resetting `SIGTERM` to `SIG_DFL` ensures an inherited custom
        //   parent signal handler (such as a termination self-pipe) cannot
        //   swallow a pre-`exec` parent-death `SIGTERM`.
        // - `sigemptyset`, `sigaction`, `getppid`, `raise`, and `_exit` are
        //   async-signal-safe per POSIX `signal-safety(7)`, and
        //   `prctl(PR_SET_PDEATHSIG, SIGTERM, 0, 0, 0)` is a direct Linux
        //   syscall with integer arguments.
        // - `io::Error::last_os_error()` captures `errno` inline without
        //   allocating or locking.
        // - Checking `getppid() != parent_pid` immediately after
        //   `PR_SET_PDEATHSIG` closes the window where the parent dies between
        //   `fork` and `prctl`.
        unsafe {
            cmd.pre_exec(move || {
                let mut sa: libc::sigaction = mem::zeroed();
                sa.sa_sigaction = libc::SIG_DFL;
                if libc::sigemptyset(&raw mut sa.sa_mask) != 0 {
                    return Err(io::Error::last_os_error());
                }
                if libc::sigaction(libc::SIGTERM, &raw const sa, ptr::null_mut()) != 0 {
                    return Err(io::Error::last_os_error());
                }
                if libc::prctl(
                    libc::PR_SET_PDEATHSIG,
                    libc::SIGTERM as libc::c_ulong,
                    0 as libc::c_ulong,
                    0 as libc::c_ulong,
                    0 as libc::c_ulong,
                ) != 0
                {
                    return Err(io::Error::last_os_error());
                }
                if libc::getppid() != parent_pid {
                    let _ = libc::raise(libc::SIGTERM);
                    libc::_exit(128 + libc::SIGTERM);
                }
                Ok(())
            });
        }

        let mut child = cmd.spawn()?;
        let pid = child.id();
        // While `child` has not been waited, even an immediately-exited child
        // remains a zombie owned by this process (its PID cannot be recycled),
        // so `pidfd_open` succeeds and yields an immediately-readable pidfd.
        let pidfd = match open_pidfd(pid) {
            Ok(fd) => fd,
            Err(err) => {
                // Best-effort cleanup so a `pidfd_open` failure never leaks an
                // unreaped child.
                let _ = child.kill();
                let _ = child.wait();
                return Err(err);
            },
        };

        Ok(Self {
            pid,
            pidfd: Generic::new(pidfd, Interest::READ, Mode::Level),
            state: ChildState::Running(child),
        })
    }

    /// Returns the child's process ID.
    pub const fn id(&self) -> u32 {
        self.pid
    }

    /// Borrows the underlying Linux pidfd.
    pub fn pidfd(&self) -> BorrowedFd<'_> {
        self.pidfd.get_ref().as_fd()
    }

    /// Returns whether the child process has already been reaped.
    pub const fn is_reaped(&self) -> bool {
        matches!(self.state, ChildState::Exited(_))
    }

    /// Checks whether the child has exited without blocking, reaping it if so.
    pub fn try_wait(&mut self) -> io::Result<Option<ExitStatus>> {
        match &mut self.state {
            ChildState::Exited(status) => Ok(Some(*status)),
            ChildState::Running(child) => match child.try_wait()? {
                Some(status) => {
                    self.state = ChildState::Exited(status);
                    Ok(Some(status))
                },
                None => Ok(None),
            },
        }
    }

    fn shutdown_in_place(&mut self, grace_period: Duration) -> io::Result<ExitStatus> {
        if let ChildState::Exited(status) = self.state {
            return Ok(status);
        }
        let ChildState::Running(child) = &mut self.state else {
            unreachable!("Checked ChildState::Exited above.");
        };

        if let Some(status) = child.try_wait()? {
            self.state = ChildState::Exited(status);
            return Ok(status);
        }

        match pidfd_send_signal(self.pidfd.get_ref().as_fd(), libc::SIGTERM) {
            Ok(()) => {},
            Err(err) if err.raw_os_error() == Some(libc::ESRCH) => {
                let status = child.wait()?;
                self.state = ChildState::Exited(status);
                return Ok(status);
            },
            Err(err) => return Err(err),
        }

        if wait_for_pidfd_exit(self.pidfd.get_ref().as_fd(), grace_period)? {
            let status = child.wait()?;
            self.state = ChildState::Exited(status);
            return Ok(status);
        }

        if let Some(status) = child.try_wait()? {
            self.state = ChildState::Exited(status);
            return Ok(status);
        }

        warn!(
            pid = self.pid,
            grace_period_ms = grace_period.as_millis(),
            "Supervised child did not exit within grace period after SIGTERM; escalating to SIGKILL.",
        );
        match pidfd_send_signal(self.pidfd.get_ref().as_fd(), libc::SIGKILL) {
            Ok(()) => {},
            Err(err) if err.raw_os_error() == Some(libc::ESRCH) => {},
            Err(err) => return Err(err),
        }
        let status = child.wait()?;
        self.state = ChildState::Exited(status);
        Ok(status)
    }

    /// Gracefully shuts down and reaps the child process, returning its
    /// [`ExitStatus`].
    ///
    /// If already reaped (for example by `calloop`), returns the cached status
    /// immediately. Otherwise sends `SIGTERM` via `pidfd_send_signal`, waits up
    /// to `grace_period` via `poll(2)` on the pidfd, escalates to `SIGKILL` if
    /// still alive, and reaps the child so no zombie or orphan remains.
    pub fn shutdown(mut self, grace_period: Duration) -> io::Result<ExitStatus> {
        self.shutdown_in_place(grace_period)
    }
}

impl EventSource for SupervisedChild {
    type Event = ExitStatus;
    type Metadata = ();
    type Ret = ();
    type Error = io::Error;

    fn process_events<F>(
        &mut self,
        readiness: Readiness,
        token: Token,
        mut callback: F,
    ) -> io::Result<PostAction>
    where
        F: FnMut(Self::Event, &mut Self::Metadata) -> Self::Ret,
    {
        let ChildState::Running(child) = &mut self.state else {
            return Ok(PostAction::Remove);
        };
        let mut reaped = None;
        let action =
            self.pidfd
                .process_events(readiness, token, |_, _| match child.try_wait()? {
                    Some(status) => {
                        reaped = Some(status);
                        Ok(PostAction::Remove)
                    },
                    None => Ok(PostAction::Continue),
                })?;
        if let Some(status) = reaped {
            self.state = ChildState::Exited(status);
            callback(status, &mut ());
        }
        Ok(action)
    }

    fn register(
        &mut self,
        poll: &mut Poll,
        token_factory: &mut TokenFactory,
    ) -> calloop::Result<()> {
        self.pidfd.register(poll, token_factory)
    }

    fn reregister(
        &mut self,
        poll: &mut Poll,
        token_factory: &mut TokenFactory,
    ) -> calloop::Result<()> {
        self.pidfd.reregister(poll, token_factory)
    }

    fn unregister(&mut self, poll: &mut Poll) -> calloop::Result<()> {
        self.pidfd.unregister(poll)
    }
}

const DROP_SHUTDOWN_GRACE_PERIOD: Duration = Duration::from_secs(2);

impl Drop for SupervisedChild {
    fn drop(&mut self) {
        if matches!(self.state, ChildState::Running(_))
            && let Err(err) = self.shutdown_in_place(DROP_SHUTDOWN_GRACE_PERIOD)
        {
            warn!(
                pid = self.pid,
                "Failed to shut down supervised child during drop: {err}",
            );
        }
    }
}

/// Handle to a [`SupervisedChild`] registered in a `calloop` event loop via its
/// pidfd.
///
/// Holds only a weak reference to the loop (via `LoopHandle::downgrade`) so the
/// handle never keeps the event loop alive on its own. Calling
/// [`Self::shutdown`] unregisters the source if the loop is still alive and
/// shuts down/reaps the child cleanly. Dropping the handle without calling
/// [`Self::shutdown`] (such as on an early error return) also unregisters the
/// source and shuts down/reaps the child automatically.
#[must_use = "dropping `ChildExitMonitor` unregisters the monitor and shuts down the child"]
pub struct ChildExitMonitor<'a, Data> {
    pid: u32,
    unregister: Option<Box<dyn FnOnce() + 'a>>,
    dispatcher: Option<Dispatcher<'a, SupervisedChild, Data>>,
}

impl<Data> fmt::Debug for ChildExitMonitor<'_, Data> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChildExitMonitor")
            .field("pid", &self.pid)
            .field("registered", &self.unregister.is_some())
            .finish()
    }
}

impl<'a, Data> ChildExitMonitor<'a, Data> {
    /// Registers `child`'s pidfd in `loop_handle`, invoking `on_exit` with the
    /// reaped [`ExitStatus`] if the child terminates while the loop is running.
    pub fn register<F>(
        child: SupervisedChild,
        loop_handle: &LoopHandle<'a, Data>,
        mut on_exit: F,
    ) -> calloop::Result<Self>
    where
        Data: 'a,
        F: FnMut(ExitStatus, &mut Data) + 'a,
    {
        let pid = child.id();
        let dispatcher = Dispatcher::new(child, move |status, (), data| on_exit(status, data));
        let token: RegistrationToken = loop_handle.register_dispatcher(dispatcher.clone())?;
        let weak_loop = loop_handle.downgrade();
        let unregister: Box<dyn FnOnce() + 'a> = Box::new(move || {
            if let Some(lh) = weak_loop.upgrade() {
                lh.remove(token);
            }
        });
        Ok(Self {
            pid,
            unregister: Some(unregister),
            dispatcher: Some(dispatcher),
        })
    }

    /// Returns the supervised child's process ID.
    pub const fn id(&self) -> u32 {
        self.pid
    }

    /// Unregisters the pidfd monitor (if the event loop is still alive) and
    /// gracefully shuts down and reaps the child process.
    pub fn shutdown(mut self, grace_period: Duration) -> io::Result<ExitStatus> {
        if let Some(unregister) = self.unregister.take() {
            unregister();
        }
        let dispatcher = self
            .dispatcher
            .take()
            .expect("ChildExitMonitor dispatcher must be present before shutdown");
        dispatcher.into_source_inner().shutdown(grace_period)
    }
}

impl<Data> Drop for ChildExitMonitor<'_, Data> {
    fn drop(&mut self) {
        if let Some(unregister) = self.unregister.take() {
            unregister();
        }
        drop(self.dispatcher.take());
    }
}

#[cfg(test)]
#[path = "child_supervisor_tests.rs"]
mod tests;
