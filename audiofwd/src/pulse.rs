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

//! Persistent PulseAudio/PipeWire null sink management and non-blocking
//! `parec`/`pacat` capture & playback backends with zero C `-dev` library
//! dependencies.

use std::io;
use std::io::Read;
use std::io::Write;
use std::os::fd::AsFd;
use std::os::fd::BorrowedFd;
use std::os::unix::process::CommandExt;
use std::process::Child;
use std::process::ChildStderr;
use std::process::ChildStdin;
use std::process::ChildStdout;
use std::process::Command;
use std::process::Stdio;
use std::sync::OnceLock;
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use nix::errno::Errno;
use nix::fcntl::FcntlArg;
use nix::fcntl::OFlag;
use nix::poll::PollFd;
use nix::poll::PollFlags;
use nix::poll::PollTimeout;
use nix::sys::signal::SigSet;
use nix::sys::signal::Signal;
use nix::unistd::Pid;
use tracing::debug;
use tracing::info;
use tracing::warn;

use crate::codec::pcm_i16_to_s16le_bytes;
use crate::codec::s16le_bytes_to_pcm_i16;
use crate::protocol::FrameDuration;
use crate::protocol::SAMPLE_RATE;
use crate::protocol::STEREO_CHANNELS;
use crate::protocol::sanitize_error_message;
use crate::time::BootTime;

#[cfg(test)]
#[path = "pulse_tests.rs"]
mod tests;

/// Default persistent remote virtual null sink name.
pub const DEFAULT_SINK_NAME: &str = "audiofwd_sink";

/// Default human-readable description attached to the virtual null sink.
pub const DEFAULT_SINK_DESCRIPTION: &str = "audiofwd";

const MAX_PULSE_IDENTIFIER_LEN: usize = 128;
const MAX_PULSE_DEVICE_LEN: usize = 256;
const PACTL_TIMEOUT: Duration = Duration::from_secs(5);
const CHILD_GRACEFUL_EOF_TIMEOUT: Duration = Duration::from_millis(200);
const CHILD_SIGTERM_TIMEOUT: Duration = Duration::from_millis(200);
const MAX_PLAYBACK_WRITE_TIMEOUT: Duration = Duration::from_millis(40);
const PLAYBACK_PIPE_BYTES: i32 = 8 * 1024; // ~42 ms at 48 kHz stereo s16le (down from 341 ms 64 KiB)
const PLAYBACK_RESPAWN_INITIAL_BACKOFF: Duration = Duration::from_millis(200);
const PLAYBACK_RESPAWN_MAX_BACKOFF: Duration = Duration::from_secs(5);
const PLAYBACK_HEALTHY_RESET_DURATION: Duration = Duration::from_secs(5);
const MAX_STDERR_CAPTURE_BYTES: usize = 1024;
const REAPER_QUEUE_CAPACITY: usize = 64;

/// Result of [`ensure_persistent_null_sink`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum NullSinkOutcome {
    /// Existing null sink with the requested name was found and left untouched.
    Reused,
    /// A new persistent `module-null-sink` was loaded.
    Created { module_id: Option<u32> },
}

/// Non-blocking result returned by [`AudioCapture::try_read_frame`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum CaptureRead {
    /// A complete PCM frame was written to `out`.
    Frame,
    /// Fewer than one full frame's bytes are currently available without blocking.
    WouldBlock,
    /// The capture stream reached EOF.
    Eof,
}

/// Non-blocking PCM audio capture stream yielding exact `10 ms` or `20 ms`
/// `48 kHz` `s16le` frames.
pub trait AudioCapture: Send {
    /// Pollable file descriptor that becomes readable when PCM bytes or EOF
    /// are available.
    fn poll_fd(&self) -> BorrowedFd<'_>;

    /// Reads one complete PCM frame into `out` without blocking.
    fn try_read_frame(&mut self, out: &mut [i16]) -> io::Result<CaptureRead>;
}

/// Factory opening a fresh [`AudioCapture`] when a client attaches to
/// `audiofwdd`.
pub trait AudioCaptureFactory: Send + Sync {
    /// Concrete capture handle returned on attach.
    type Capture: AudioCapture;

    /// Opens the capture stream configured for `frame_duration`.
    fn open_capture(&self, frame_duration: FrameDuration) -> Result<Self::Capture>;
}

/// PCM audio playback sink consuming `10 ms` or `20 ms` `48 kHz` `s16le`
/// frames, with explicit idle pause/drain support for DTX silence.
pub trait AudioPlayback: Send {
    /// Configures the active frame duration negotiated during handshake.
    fn configure_frame_duration(&mut self, _frame_duration: FrameDuration) {}

    /// Writes one interleaved PCM frame, lazily starting or resuming the
    /// underlying playback stream if currently paused.
    fn write_frame(&mut self, pcm: &[i16]) -> Result<()>;

    /// Drains and closes the playback stream during extended silence so local
    /// audio hardware can suspend cleanly without blocking the audio loop.
    fn pause_idle(&mut self) -> Result<()>;

    /// Returns `true` when a playback stream is currently active.
    fn is_active(&self) -> bool;
}

/// Validates a PulseAudio/PipeWire sink/source identifier (`a-zA-Z0-9._-`,
/// `1..=128` bytes, must not begin with `-`) against option injection,
/// whitespace, control characters, and module argument syntax.
pub fn validate_pulse_identifier(value: &str, label: &str) -> Result<()> {
    if value.is_empty() || value.len() > MAX_PULSE_IDENTIFIER_LEN {
        bail!("Invalid {label} {value:?}: length must be 1..={MAX_PULSE_IDENTIFIER_LEN} bytes.",);
    }
    if value.starts_with('-') {
        bail!("Invalid {label} {value:?}: must not start with '-'.");
    }
    if !value
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
    {
        bail!(
            "Invalid {label} {value:?}: only ASCII letters, digits, '_', '-', and '.' are allowed.",
        );
    }
    Ok(())
}

/// Validates a `device.description` value for `module-null-sink` strictly
/// against whitespace, control characters, quotes, `=`, and backslashes.
pub fn validate_pulse_description(value: &str) -> Result<()> {
    if value.is_empty() || value.len() > MAX_PULSE_IDENTIFIER_LEN {
        bail!(
            "Invalid sink description {value:?}: length must be 1..={MAX_PULSE_IDENTIFIER_LEN} bytes.",
        );
    }
    if !value
        .bytes()
        .all(|b| (0x21..=0x7E).contains(&b) && !matches!(b, b'=' | b'"' | b'\'' | b'\\'))
    {
        bail!(
            "Invalid sink description {value:?}: must be printable ASCII without whitespace, control chars, quotes, '=', or '\\'.",
        );
    }
    Ok(())
}

/// Validates an optional local PulseAudio/PipeWire `--device` sink name against
/// whitespace and control characters.
pub fn validate_pulse_device(value: &str) -> Result<()> {
    if value.is_empty() || value.len() > MAX_PULSE_DEVICE_LEN {
        bail!(
            "Invalid PulseAudio device {value:?}: length must be 1..={MAX_PULSE_DEVICE_LEN} bytes.",
        );
    }
    if !value.bytes().all(|b| (0x21..=0x7E).contains(&b)) {
        bail!(
            "Invalid PulseAudio device {value:?}: must be non-empty printable ASCII without whitespace or control chars.",
        );
    }
    Ok(())
}

/// Parses sink names from `pactl list short sinks` output.
pub fn parse_short_sinks(stdout: &str) -> Vec<&str> {
    stdout
        .lines()
        .filter_map(|line| {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                return None;
            }
            trimmed.split('\t').nth(1).filter(|name| !name.is_empty())
        })
        .collect()
}

fn configure_child_process(cmd: &mut Command) {
    // Scrub systemd socket-activation / sd_notify environment variables so
    // PulseAudio helper subprocesses never inherit or spoof daemon state.
    cmd.env_remove("LISTEN_PID")
        .env_remove("LISTEN_FDS")
        .env_remove("LISTEN_FDNAMES")
        .env_remove("NOTIFY_SOCKET");

    #[cfg(target_os = "linux")]
    let parent_pid = nix::unistd::getpid();

    // SAFETY:
    // Operation: `CommandExt::pre_exec`.
    // Contract from `std::os::unix::process::CommandExt::pre_exec`: the closure
    // runs in the child process between `fork` and `exec` and must only execute
    // async-signal-safe operations (no heap allocations, no locks, no Rust std
    // I/O that may acquire locks).
    // Evidence:
    // - By `nix` dependency contracts, `SigSet::empty()` wraps `sigemptyset(3)`
    //   and `SigSet::thread_set_mask()` wraps `pthread_sigmask(3)` (POSIX
    //   `signal-safety(7)` lists `sigprocmask(2)`; Linux glibc/musl implements
    //   `pthread_sigmask` directly via the `rt_sigprocmask` syscall with zero
    //   locking or allocation), unblocking `SIGINT`/`SIGTERM` inherited from
    //   parent `signalfd` so teardown and parent-death signals are delivered.
    // - On Linux, `parent_pid` is a `Copy` `Pid` captured by value prior to
    //   `fork`, `nix::sys::prctl::set_pdeathsig` wraps `prctl(2)` directly, and
    //   `nix::unistd::getppid` wraps `getppid(2)` directly (raw syscalls with
    //   zero heap allocation or locking).
    // - `io::Error::from_raw_os_error` stores only an `i32` with zero heap
    //   allocation.
    // Therefore all operations inside the closure are async-signal-safe.
    unsafe {
        cmd.pre_exec(move || {
            SigSet::empty()
                .thread_set_mask()
                .map_err(|err| io::Error::from_raw_os_error(err as i32))?;
            #[cfg(target_os = "linux")]
            {
                nix::sys::prctl::set_pdeathsig(Signal::SIGTERM)
                    .map_err(|err| io::Error::from_raw_os_error(err as i32))?;
                if nix::unistd::getppid() != parent_pid {
                    return Err(io::Error::from_raw_os_error(Errno::ESRCH as i32));
                }
            }
            Ok(())
        });
    }
}

fn set_nonblocking_fd(fd: BorrowedFd<'_>) -> io::Result<()> {
    let raw_flags = nix::fcntl::fcntl(fd, FcntlArg::F_GETFL).map_err(io::Error::from)?;
    let flags = OFlag::from_bits_truncate(raw_flags) | OFlag::O_NONBLOCK;
    nix::fcntl::fcntl(fd, FcntlArg::F_SETFL(flags)).map_err(io::Error::from)?;
    Ok(())
}

fn try_shrink_pipe_capacity(fd: BorrowedFd<'_>, target_bytes: i32) {
    #[cfg(target_os = "linux")]
    {
        if let Err(err) = nix::fcntl::fcntl(fd, FcntlArg::F_SETPIPE_SZ(target_bytes)) {
            debug!(
                target_bytes,
                "Could not shrink playback pipe capacity via F_SETPIPE_SZ: {err}",
            );
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (fd, target_bytes);
    }
}

fn wait_for_exit(child: &mut Child, timeout: Duration) -> bool {
    let deadline = BootTime::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return true,
            Ok(None) => {
                if BootTime::now() >= deadline {
                    return false;
                }
                thread::sleep(Duration::from_millis(5));
            },
            Err(err) => {
                debug!("try_wait on PulseAudio child returned error: {err}");
                return true;
            },
        }
    }
}

fn send_sigterm(child: &Child) {
    if let Ok(pid) = i32::try_from(child.id())
        && let Err(err) = nix::sys::signal::kill(Pid::from_raw(pid), Signal::SIGTERM)
        && err != Errno::ESRCH
    {
        debug!(pid, "SIGTERM to PulseAudio helper failed: {err}");
    }
}

fn terminate_and_reap_blocking(child: &mut Child, term_timeout: Duration) {
    if let Ok(Some(_)) = child.try_wait() {
        return;
    }
    send_sigterm(child);
    if wait_for_exit(child, term_timeout) {
        return;
    }
    if let Err(err) = child.kill()
        && err.kind() != io::ErrorKind::InvalidInput
    {
        debug!(
            pid = child.id(),
            "SIGKILL to PulseAudio helper failed: {err}"
        );
    }
    if let Err(err) = child.wait() {
        debug!(pid = child.id(), "wait on PulseAudio helper failed: {err}");
    }
}

struct ReapTask {
    child: Child,
    graceful_eof_timeout: Duration,
}

fn async_reaper_tx() -> &'static mpsc::SyncSender<ReapTask> {
    static REAPER: OnceLock<mpsc::SyncSender<ReapTask>> = OnceLock::new();
    REAPER.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel::<ReapTask>(REAPER_QUEUE_CAPACITY);
        let _ = thread::Builder::new()
            .name("audiofwd-reaper".to_string())
            .spawn(move || {
                while let Ok(mut task) = rx.recv() {
                    if !task.graceful_eof_timeout.is_zero()
                        && wait_for_exit(&mut task.child, task.graceful_eof_timeout)
                    {
                        continue;
                    }
                    terminate_and_reap_blocking(&mut task.child, CHILD_SIGTERM_TIMEOUT);
                }
            });
        tx
    })
}

fn reap_child_nonblocking(mut child: Child, graceful_eof_timeout: Duration) {
    if let Ok(Some(_)) = child.try_wait() {
        return;
    }
    if graceful_eof_timeout.is_zero() {
        // Signal termination immediately so suspended helpers start exiting
        // right away even while reaping completes off-thread.
        send_sigterm(&child);
        if let Ok(Some(_)) = child.try_wait() {
            return;
        }
    }
    match async_reaper_tx().try_send(ReapTask {
        child,
        graceful_eof_timeout,
    }) {
        Ok(()) => {},
        Err(mpsc::TrySendError::Full(mut task) | mpsc::TrySendError::Disconnected(mut task)) => {
            warn!("Background child reaper queue saturated; reaping helper inline.");
            terminate_and_reap_blocking(&mut task.child, CHILD_SIGTERM_TIMEOUT);
        },
    }
}

fn drain_stderr_tail(stderr: &mut Option<ChildStderr>) -> String {
    let Some(pipe) = stderr.as_mut() else {
        return String::new();
    };
    let mut collected = Vec::new();
    let mut scratch = [0u8; 256];
    loop {
        match pipe.read(&mut scratch) {
            Ok(0) => break,
            Ok(n) => {
                collected.extend_from_slice(&scratch[..n]);
                if collected.len() > MAX_STDERR_CAPTURE_BYTES {
                    let drop_len = collected.len() - MAX_STDERR_CAPTURE_BYTES;
                    collected.drain(..drop_len);
                }
            },
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    let raw = String::from_utf8_lossy(&collected);
    sanitize_error_message(&raw)
}

fn pipewire_latency_env(frame_duration: FrameDuration) -> String {
    format!("{}/{SAMPLE_RATE}", frame_duration.samples_per_ch())
}

fn run_pactl_command(args: &[&str]) -> Result<String> {
    let mut cmd = Command::new("pactl");
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    configure_child_process(&mut cmd);

    let mut child = cmd
        .spawn()
        .with_context(|| format!("Failed to spawn `pactl {}`.", args.join(" ")))?;
    let mut stdout_pipe = child.stdout.take().expect("stdout piped");
    let mut stderr_pipe = child.stderr.take().expect("stderr piped");
    set_nonblocking_fd(stdout_pipe.as_fd()).context("Failed to set pactl stdout non-blocking.")?;
    set_nonblocking_fd(stderr_pipe.as_fd()).context("Failed to set pactl stderr non-blocking.")?;

    let deadline = BootTime::now() + PACTL_TIMEOUT;
    let mut stdout_bytes = Vec::new();
    let mut stderr_bytes = Vec::new();
    let mut stdout_eof = false;
    let mut stderr_eof = false;
    let mut scratch = [0u8; 4096];

    loop {
        if !stdout_eof {
            loop {
                match stdout_pipe.read(&mut scratch) {
                    Ok(0) => {
                        stdout_eof = true;
                        break;
                    },
                    Ok(n) => stdout_bytes.extend_from_slice(&scratch[..n]),
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                    Err(err) => {
                        terminate_and_reap_blocking(&mut child, CHILD_SIGTERM_TIMEOUT);
                        return Err(err).context("Failed reading pactl stdout.");
                    },
                }
            }
        }
        if !stderr_eof {
            loop {
                match stderr_pipe.read(&mut scratch) {
                    Ok(0) => {
                        stderr_eof = true;
                        break;
                    },
                    Ok(n) => stderr_bytes.extend_from_slice(&scratch[..n]),
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                    Err(err) => {
                        terminate_and_reap_blocking(&mut child, CHILD_SIGTERM_TIMEOUT);
                        return Err(err).context("Failed reading pactl stderr.");
                    },
                }
            }
        }

        if stdout_eof && stderr_eof {
            break;
        }
        let Some(remaining) = deadline.checked_duration_since(BootTime::now()) else {
            terminate_and_reap_blocking(&mut child, CHILD_SIGTERM_TIMEOUT);
            bail!(
                "`pactl {}` timed out after {} ms.",
                args.join(" "),
                PACTL_TIMEOUT.as_millis(),
            );
        };
        let poll_ms = remaining.as_millis().clamp(1, 200) as u16;
        let mut fds = Vec::with_capacity(2);
        if !stdout_eof {
            fds.push(PollFd::new(stdout_pipe.as_fd(), PollFlags::POLLIN));
        }
        if !stderr_eof {
            fds.push(PollFd::new(stderr_pipe.as_fd(), PollFlags::POLLIN));
        }
        if let Err(err) = nix::poll::poll(&mut fds, PollTimeout::from(poll_ms))
            && err != Errno::EINTR
        {
            terminate_and_reap_blocking(&mut child, CHILD_SIGTERM_TIMEOUT);
            return Err(io::Error::from(err)).context("poll on pactl pipes failed.");
        }
    }

    let remaining = deadline.saturating_duration_since(BootTime::now());
    if !wait_for_exit(&mut child, remaining) {
        terminate_and_reap_blocking(&mut child, CHILD_SIGTERM_TIMEOUT);
        bail!(
            "`pactl {}` timed out waiting for process exit.",
            args.join(" "),
        );
    }
    let status = child
        .wait()
        .with_context(|| format!("Failed to wait on `pactl {}`.", args.join(" ")))?;
    let stdout = String::from_utf8_lossy(&stdout_bytes).into_owned();
    if !status.success() {
        let stderr = String::from_utf8_lossy(&stderr_bytes);
        bail!(
            "`pactl {}` exited with {status}: {}",
            args.join(" "),
            stderr.trim(),
        );
    }
    Ok(stdout)
}

fn ensure_persistent_null_sink_with<F>(
    sink_name: &str,
    description: &str,
    set_default: bool,
    mut run_pactl: F,
) -> Result<NullSinkOutcome>
where
    F: FnMut(&[&str]) -> Result<String>,
{
    validate_pulse_identifier(sink_name, "sink_name")?;
    validate_pulse_description(description)?;

    let list_stdout = run_pactl(&["list", "short", "sinks"])?;
    if parse_short_sinks(&list_stdout).contains(&sink_name) {
        info!(sink = sink_name, "Reusing existing persistent null sink.");
        return Ok(NullSinkOutcome::Reused);
    }

    let sink_arg = format!("sink_name={sink_name}");
    // Set WirePlumber `priority.session=0` so automatic policy scoring never
    // silently hijacks default routing; explicit `set-default-sink` below still
    // sets the configured default when `set_default` is requested.
    let prop_arg = format!("sink_properties=device.description={description} priority.session=0");
    let load_stdout = run_pactl(&[
        "load-module",
        "module-null-sink",
        &sink_arg,
        &prop_arg,
        "rate=48000",
        "channels=2",
        "format=s16le",
    ])?;
    let module_id = load_stdout.trim().parse::<u32>().ok();
    info!(
        sink = sink_name,
        description,
        module_id = ?module_id,
        "Created persistent PulseAudio/PipeWire null sink.",
    );

    if set_default {
        run_pactl(&["set-default-sink", "--", sink_name])?;
        info!(
            sink = sink_name,
            "Set persistent null sink as default sink."
        );
    }
    Ok(NullSinkOutcome::Created { module_id })
}

/// Ensures that a persistent `48 kHz` stereo `s16le` PulseAudio/PipeWire null
/// sink named `sink_name` exists.
///
/// If a sink with `sink_name` already exists, it is reused untouched so running
/// remote applications are never interrupted across client detach/reattach or
/// `audiofwdd` restarts. Otherwise loads `module-null-sink` via `pactl` (with
/// WirePlumber `priority.session=0`) and, when `set_default` is `true`, marks
/// it as the default sink.
pub fn ensure_persistent_null_sink(
    sink_name: &str,
    description: &str,
    set_default: bool,
) -> Result<NullSinkOutcome> {
    ensure_persistent_null_sink_with(sink_name, description, set_default, run_pactl_command)
}

/// Non-blocking `parec` capture stream reading from `<sink_name>.monitor`.
///
/// Must be created on the thread that owns and drives it (so Linux
/// `PR_SET_PDEATHSIG` tracks the owning thread's lifetime).
#[derive(Debug)]
pub struct PulseCliCapture {
    child: Option<Child>,
    stdout: Option<ChildStdout>,
    stderr: Option<ChildStderr>,
    buf: Vec<u8>,
    filled: usize,
}

impl PulseCliCapture {
    fn spawn_command(mut cmd: Command, frame_pcm_bytes: usize) -> Result<Self> {
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        configure_child_process(&mut cmd);

        let mut child = cmd
            .spawn()
            .context("Failed to spawn audio capture process.")?;
        let stdout = child
            .stdout
            .take()
            .expect("capture child stdout configured as piped");
        let stderr = child.stderr.take();
        if let Err(err) = set_nonblocking_fd(stdout.as_fd()) {
            drop(stdout);
            drop(stderr);
            reap_child_nonblocking(child, Duration::ZERO);
            return Err(err).context("Failed to mark capture stdout pipe non-blocking.");
        }
        if let Some(stderr_pipe) = &stderr {
            let _ = set_nonblocking_fd(stderr_pipe.as_fd());
        }
        Ok(Self {
            child: Some(child),
            stdout: Some(stdout),
            stderr,
            buf: vec![0u8; frame_pcm_bytes],
            filled: 0,
        })
    }

    /// Spawns `parec` capturing `frame_duration` `48 kHz` stereo `s16le` frames
    /// from `<sink_name>.monitor`.
    pub fn spawn(sink_name: &str, frame_duration: FrameDuration) -> Result<Self> {
        validate_pulse_identifier(sink_name, "sink_name")?;
        let monitor_device = format!("{sink_name}.monitor");
        let ms = frame_duration.duration_ms();
        let mut cmd = Command::new("parec");
        cmd.env("PIPEWIRE_LATENCY", pipewire_latency_env(frame_duration))
            .args([
                "--raw",
                "--rate=48000",
                "--channels=2",
                "--format=s16le",
                &format!("--latency-msec={ms}"),
                &format!("--process-time-msec={ms}"),
                "--client-name=audiofwd",
                "--stream-name=audiofwd-capture",
            ])
            .arg(format!("--device={monitor_device}"));
        Self::spawn_command(cmd, frame_duration.stereo_pcm_bytes())
            .with_context(|| format!("Failed to spawn `parec` for monitor {monitor_device:?}."))
    }
}

impl AudioCapture for PulseCliCapture {
    fn poll_fd(&self) -> BorrowedFd<'_> {
        self.stdout
            .as_ref()
            .expect("capture stdout stays present until Drop")
            .as_fd()
    }

    fn try_read_frame(&mut self, out: &mut [i16]) -> io::Result<CaptureRead> {
        let expected_samples = self.buf.len() / 2;
        if out.len() != expected_samples {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "Capture buffer length {} does not match expected {expected_samples} samples.",
                    out.len(),
                ),
            ));
        }
        let stdout = self
            .stdout
            .as_mut()
            .expect("capture stdout stays present until Drop");
        loop {
            match stdout.read(&mut self.buf[self.filled..]) {
                Ok(0) => {
                    let stderr_tail = drain_stderr_tail(&mut self.stderr);
                    if !stderr_tail.is_empty() {
                        warn!(stderr = %stderr_tail, "Audio capture helper exited.");
                    }
                    return Ok(CaptureRead::Eof);
                },
                Ok(n) => {
                    self.filled += n;
                    if self.filled == self.buf.len() {
                        s16le_bytes_to_pcm_i16(&self.buf, out);
                        self.filled = 0;
                        return Ok(CaptureRead::Frame);
                    }
                },
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                    return Ok(CaptureRead::WouldBlock);
                },
                Err(err) => return Err(err),
            }
        }
    }
}

impl Drop for PulseCliCapture {
    fn drop(&mut self) {
        // Close pipes first so parec receives EPIPE, then hand reaping to the
        // background reaper so the event loop never stalls for 200-400 ms.
        self.stdout.take();
        self.stderr.take();
        if let Some(child) = self.child.take() {
            reap_child_nonblocking(child, Duration::ZERO);
        }
    }
}

/// [`AudioCaptureFactory`] spawning [`PulseCliCapture`] for a configured sink
/// and optionally re-ensuring the persistent null sink on every client attach
/// so remote PipeWire/PulseAudio restarts recover automatically.
#[derive(Debug, Clone)]
pub struct PulseCliCaptureFactory {
    sink_name: String,
    sink_description: String,
    set_default_sink: bool,
    ensure_sink_on_open: bool,
}

impl PulseCliCaptureFactory {
    /// Creates a factory capturing from `<sink_name>.monitor` without
    /// managing sink creation (`--no-create-sink` mode).
    pub fn try_new(sink_name: impl Into<String>) -> Result<Self> {
        let sink_name = sink_name.into();
        validate_pulse_identifier(&sink_name, "sink_name")?;
        Ok(Self {
            sink_name,
            sink_description: DEFAULT_SINK_DESCRIPTION.to_string(),
            set_default_sink: false,
            ensure_sink_on_open: false,
        })
    }

    /// Creates a factory that re-verifies / recreates the persistent null sink
    /// on each client attach before spawning `parec`, preventing permanent
    /// capture failure after a remote PipeWire/PulseAudio restart.
    pub fn with_ensure_sink(
        sink_name: impl Into<String>,
        sink_description: impl Into<String>,
        set_default_sink: bool,
    ) -> Result<Self> {
        let sink_name = sink_name.into();
        let sink_description = sink_description.into();
        validate_pulse_identifier(&sink_name, "sink_name")?;
        validate_pulse_description(&sink_description)?;
        Ok(Self {
            sink_name,
            sink_description,
            set_default_sink,
            ensure_sink_on_open: true,
        })
    }
}

impl AudioCaptureFactory for PulseCliCaptureFactory {
    type Capture = PulseCliCapture;

    fn open_capture(&self, frame_duration: FrameDuration) -> Result<Self::Capture> {
        if self.ensure_sink_on_open {
            ensure_persistent_null_sink(
                &self.sink_name,
                &self.sink_description,
                self.set_default_sink,
            )?;
        }
        PulseCliCapture::spawn(&self.sink_name, frame_duration)
    }
}

#[derive(Debug)]
struct ActivePlaybackChild {
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    stderr: Option<ChildStderr>,
    started_at: BootTime,
}

impl ActivePlaybackChild {
    fn drain_and_close_nonblocking(mut self) {
        // Closing stdin sends EOF so pacat drains cleanly before exiting;
        // background reaping prevents 200-400 ms event-loop stalls.
        self.stdin.take();
        self.stderr.take();
        if let Some(child) = self.child.take() {
            reap_child_nonblocking(child, CHILD_GRACEFUL_EOF_TIMEOUT);
        }
    }

    fn take_stderr_tail(&mut self) -> String {
        drain_stderr_tail(&mut self.stderr)
    }
}

impl Drop for ActivePlaybackChild {
    fn drop(&mut self) {
        self.stdin.take();
        self.stderr.take();
        if let Some(child) = self.child.take() {
            reap_child_nonblocking(child, Duration::ZERO);
        }
    }
}

/// Non-blocking `pacat` playback backend with lazy start, non-blocking idle
/// drain on extended DTX silence, shrunk OS pipe queue ceiling, exponential
/// respawn backoff, and bounded stderr diagnostics.
///
/// Must be driven on the thread that spawns it (so Linux `PR_SET_PDEATHSIG`
/// tracks the owning thread's lifetime).
#[derive(Debug)]
pub struct PulseCliPlayback {
    program: String,
    device: Option<String>,
    custom_args: Option<Vec<String>>,
    frame_duration: FrameDuration,
    active: Option<ActivePlaybackChild>,
    write_buf: Vec<u8>,
    respawn_backoff: Duration,
    next_spawn_allowed_at: Option<BootTime>,
    consecutive_write_timeouts: u32,
}

impl PulseCliPlayback {
    #[cfg(test)]
    fn from_command_spec(program: String, args: Vec<String>) -> Self {
        let frame_duration = FrameDuration::Ms20;
        Self {
            program,
            device: None,
            custom_args: Some(args),
            frame_duration,
            active: None,
            write_buf: vec![0u8; frame_duration.stereo_pcm_bytes()],
            respawn_backoff: PLAYBACK_RESPAWN_INITIAL_BACKOFF,
            next_spawn_allowed_at: None,
            consecutive_write_timeouts: 0,
        }
    }

    /// Creates a lazy `pacat` playback sink targeting `device` (or the default
    /// local output sink when `None`).
    pub fn try_new(device: Option<String>) -> Result<Self> {
        if let Some(dev) = &device {
            validate_pulse_device(dev)?;
        }
        let frame_duration = FrameDuration::Ms20;
        Ok(Self {
            program: "pacat".to_string(),
            device,
            custom_args: None,
            frame_duration,
            active: None,
            write_buf: vec![0u8; frame_duration.stereo_pcm_bytes()],
            respawn_backoff: PLAYBACK_RESPAWN_INITIAL_BACKOFF,
            next_spawn_allowed_at: None,
            consecutive_write_timeouts: 0,
        })
    }

    fn build_args(&self) -> Vec<String> {
        if let Some(custom) = &self.custom_args {
            return custom.clone();
        }
        let ms = self.frame_duration.duration_ms();
        let mut args = vec![
            "--playback".to_string(),
            "--raw".to_string(),
            format!("--rate={SAMPLE_RATE}"),
            format!("--channels={STEREO_CHANNELS}"),
            "--format=s16le".to_string(),
            format!("--latency-msec={ms}"),
            format!("--process-time-msec={ms}"),
            "--client-name=audiofwd".to_string(),
            "--stream-name=audiofwd-playback".to_string(),
        ];
        if let Some(dev) = &self.device {
            args.push(format!("--device={dev}"));
        }
        args
    }

    fn record_failure_backoff(&mut self, reason: &str, stderr_tail: &str) {
        let now = BootTime::now();
        if let Some(active) = self.active.as_ref()
            && now.saturating_duration_since(active.started_at) >= PLAYBACK_HEALTHY_RESET_DURATION
        {
            self.respawn_backoff = PLAYBACK_RESPAWN_INITIAL_BACKOFF;
        }
        let delay = self.respawn_backoff;
        self.next_spawn_allowed_at = Some(now + delay);
        self.respawn_backoff = self
            .respawn_backoff
            .saturating_mul(2)
            .min(PLAYBACK_RESPAWN_MAX_BACKOFF);
        self.consecutive_write_timeouts = 0;
        if stderr_tail.is_empty() {
            warn!(
                program = %self.program,
                retry_ms = delay.as_millis(),
                "Local playback helper failed ({reason}); backing off before respawn.",
            );
        } else {
            warn!(
                program = %self.program,
                retry_ms = delay.as_millis(),
                stderr = %stderr_tail,
                "Local playback helper failed ({reason}); backing off before respawn.",
            );
        }
    }

    fn ensure_spawned(&mut self) -> Result<bool> {
        if self.active.is_some() {
            return Ok(true);
        }
        let now = BootTime::now();
        if let Some(allowed_at) = self.next_spawn_allowed_at
            && now < allowed_at
        {
            return Ok(false);
        }
        let mut cmd = Command::new(&self.program);
        cmd.env(
            "PIPEWIRE_LATENCY",
            pipewire_latency_env(self.frame_duration),
        )
        .args(self.build_args())
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
        configure_child_process(&mut cmd);

        let mut child = match cmd.spawn() {
            Ok(child) => child,
            Err(err) => {
                self.record_failure_backoff(&format!("spawn error: {err}"), "");
                return Err(err).with_context(|| {
                    format!("Failed to spawn playback helper {:?}.", self.program)
                });
            },
        };
        let stdin = child
            .stdin
            .take()
            .expect("playback child stdin configured as piped");
        let stderr = child.stderr.take();
        if let Err(err) = set_nonblocking_fd(stdin.as_fd()) {
            drop(stdin);
            drop(stderr);
            reap_child_nonblocking(child, Duration::ZERO);
            self.record_failure_backoff(&format!("fcntl O_NONBLOCK error: {err}"), "");
            return Err(err).context("Failed to mark playback stdin pipe non-blocking.");
        }
        if let Some(stderr_pipe) = &stderr {
            let _ = set_nonblocking_fd(stderr_pipe.as_fd());
        }
        // Cap kernel pipe queue near Moonlight's 30-50 ms ceiling so host sleep
        // or DAC stalls never accumulate 341 ms of hidden pipe lag.
        try_shrink_pipe_capacity(stdin.as_fd(), PLAYBACK_PIPE_BYTES);

        self.active = Some(ActivePlaybackChild {
            child: Some(child),
            stdin: Some(stdin),
            stderr,
            started_at: now,
        });
        self.next_spawn_allowed_at = None;
        self.consecutive_write_timeouts = 0;
        debug!(
            program = %self.program,
            frame_ms = self.frame_duration.duration_ms(),
            "Started local audio playback helper.",
        );
        Ok(true)
    }

    fn write_all_bounded(&mut self) -> io::Result<()> {
        let write_timeout = Duration::from_millis(u64::from(self.frame_duration.duration_ms()) * 2)
            .min(MAX_PLAYBACK_WRITE_TIMEOUT);
        let active = self.active.as_mut().expect("active spawned before write");
        let stdin = active
            .stdin
            .as_mut()
            .expect("playback stdin stays present while active");
        let deadline = BootTime::now() + write_timeout;
        let mut offset = 0usize;

        while offset < self.write_buf.len() {
            match stdin.write(&self.write_buf[offset..]) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::WriteZero,
                        "Playback pipe returned zero bytes written.",
                    ));
                },
                Ok(n) => offset += n,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                    let Some(remaining) = deadline.checked_duration_since(BootTime::now()) else {
                        return Err(io::Error::new(
                            io::ErrorKind::TimedOut,
                            "Timed out writing PCM frame to playback helper.",
                        ));
                    };
                    let ms = remaining.as_millis().clamp(1, u128::from(u16::MAX)) as u16;
                    let mut fds = [PollFd::new(stdin.as_fd(), PollFlags::POLLOUT)];
                    match nix::poll::poll(&mut fds, PollTimeout::from(ms)) {
                        Ok(_) => {},
                        Err(Errno::EINTR) => continue,
                        Err(poll_err) => return Err(io::Error::from(poll_err)),
                    }
                    if fds[0]
                        .revents()
                        .is_some_and(|f| f.intersects(PollFlags::POLLERR | PollFlags::POLLHUP))
                    {
                        return Err(io::Error::new(
                            io::ErrorKind::BrokenPipe,
                            "Playback helper closed stdin pipe.",
                        ));
                    }
                },
                Err(err) => return Err(err),
            }
        }
        Ok(())
    }
}

impl AudioPlayback for PulseCliPlayback {
    fn configure_frame_duration(&mut self, frame_duration: FrameDuration) {
        if self.frame_duration == frame_duration {
            return;
        }
        if let Some(active) = self.active.take() {
            active.drain_and_close_nonblocking();
        }
        self.frame_duration = frame_duration;
        self.write_buf.resize(frame_duration.stereo_pcm_bytes(), 0);
    }

    fn write_frame(&mut self, pcm: &[i16]) -> Result<()> {
        let expected_samples = self.frame_duration.stereo_samples();
        if pcm.len() != expected_samples {
            bail!(
                "Playback PCM length {} does not match expected {expected_samples} samples.",
                pcm.len(),
            );
        }
        pcm_i16_to_s16le_bytes(pcm, &mut self.write_buf);
        if !self.ensure_spawned()? {
            return Ok(());
        }

        match self.write_all_bounded() {
            Ok(()) => {
                self.consecutive_write_timeouts = 0;
                if let Some(active) = self.active.as_ref()
                    && BootTime::now().saturating_duration_since(active.started_at)
                        >= PLAYBACK_HEALTHY_RESET_DURATION
                {
                    self.respawn_backoff = PLAYBACK_RESPAWN_INITIAL_BACKOFF;
                }
                Ok(())
            },
            Err(err) if err.kind() == io::ErrorKind::TimedOut => {
                self.consecutive_write_timeouts = self.consecutive_write_timeouts.saturating_add(1);
                // Drop stalled frames at the OS-queue ceiling; restart only
                // after sustained stall so transient DAC jitter doesn't thrash.
                if self.consecutive_write_timeouts >= 3 {
                    let stderr_tail = self
                        .active
                        .as_mut()
                        .map_or_else(String::new, ActivePlaybackChild::take_stderr_tail);
                    self.record_failure_backoff(&err.to_string(), &stderr_tail);
                    self.active.take();
                    return Err(err)
                        .context("Playback helper remained stalled past queue ceiling.");
                }
                debug!("Local playback OS pipe at ceiling; dropping frame to cap latency.");
                Ok(())
            },
            Err(err) => {
                let stderr_tail = self
                    .active
                    .as_mut()
                    .map_or_else(String::new, ActivePlaybackChild::take_stderr_tail);
                self.record_failure_backoff(&err.to_string(), &stderr_tail);
                self.active.take();
                Err(err).context("Failed writing PCM frame to local playback helper.")
            },
        }
    }

    fn pause_idle(&mut self) -> Result<()> {
        if let Some(active) = self.active.take() {
            debug!(program = %self.program, "Pausing local playback helper on extended silence.");
            active.drain_and_close_nonblocking();
        }
        self.next_spawn_allowed_at = None;
        self.consecutive_write_timeouts = 0;
        Ok(())
    }

    fn is_active(&self) -> bool {
        self.active.is_some()
    }
}
