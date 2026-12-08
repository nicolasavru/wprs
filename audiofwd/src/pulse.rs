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
use std::process::ChildStdin;
use std::process::ChildStdout;
use std::process::Command;
use std::process::Stdio;
use std::thread;
use std::time::Duration;
use std::time::Instant;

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

use crate::codec::ChannelLayout;
use crate::codec::pcm_i16_to_s16le_bytes;
use crate::codec::s16le_bytes_to_pcm_i16;

#[cfg(test)]
#[path = "pulse_tests.rs"]
mod tests;

/// Default persistent remote virtual null sink name.
pub const DEFAULT_SINK_NAME: &str = "audiofwd_sink";

/// Default human-readable description attached to the virtual null sink.
pub const DEFAULT_SINK_DESCRIPTION: &str = "audiofwd";

/// Default persistent remote virtual microphone source name.
pub const DEFAULT_MIC_SOURCE_NAME: &str = "audiofwd_mic";

/// Default human-readable description attached to the virtual microphone source.
pub const DEFAULT_MIC_SOURCE_DESCRIPTION: &str = "audiofwd_mic";

const MAX_PULSE_IDENTIFIER_LEN: usize = 128;
const MAX_PULSE_DEVICE_LEN: usize = 256;
const PACTL_TIMEOUT: Duration = Duration::from_secs(5);
const CHILD_GRACEFUL_EOF_TIMEOUT: Duration = Duration::from_millis(200);
const CHILD_SIGTERM_TIMEOUT: Duration = Duration::from_millis(200);
const PLAYBACK_WRITE_TIMEOUT: Duration = Duration::from_millis(60);

/// Result of [`ensure_persistent_null_sink`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum NullSinkOutcome {
    /// Existing null sink with the requested name was found and left untouched.
    Reused,
    /// A new persistent `module-null-sink` was loaded.
    Created { module_id: Option<u32> },
}

/// Result of [`ensure_persistent_virtual_mic`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum VirtualMicOutcome {
    /// Both virtual microphone source and its backing null sink already existed.
    Reused,
    /// Loaded the backing null sink and/or remap source modules.
    Created {
        sink_module_id: Option<u32>,
        source_module_id: Option<u32>,
    },
}

/// Non-blocking result returned by [`AudioCapture::try_read_frame`].
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum CaptureRead {
    /// A complete 20 ms `i16` PCM frame was written to `out`.
    Frame,
    /// Fewer than one full frame of bytes are currently available without blocking.
    WouldBlock,
    /// The capture stream reached EOF.
    Eof,
}

/// Non-blocking PCM audio capture stream yielding exact 20 ms `48 kHz` `s16le`
/// frames in a fixed [`ChannelLayout`].
pub trait AudioCapture: Send {
    /// Returns the channel layout yielded by [`Self::try_read_frame`].
    fn layout(&self) -> ChannelLayout;

    /// Pollable file descriptor that becomes readable when PCM bytes or EOF
    /// are available.
    fn poll_fd(&self) -> BorrowedFd<'_>;

    /// Reads one complete 20 ms PCM frame into `out`
    /// (`out.len() == self.layout().frame_samples()`) without blocking.
    fn try_read_frame(&mut self, out: &mut [i16]) -> io::Result<CaptureRead>;
}

/// Factory opening a fresh [`AudioCapture`] when a session starts capturing.
pub trait AudioCaptureFactory: Send + Sync {
    /// Concrete capture handle returned on attach.
    type Capture: AudioCapture;

    /// Opens the capture stream.
    fn open_capture(&self) -> Result<Self::Capture>;
}

/// PCM audio playback sink consuming 20 ms `48 kHz` `s16le` frames, with
/// explicit idle pause/drain support for DTX silence.
pub trait AudioPlayback: Send {
    /// Returns the channel layout expected by [`Self::write_frame`].
    fn layout(&self) -> ChannelLayout;

    /// Writes one 20 ms PCM frame (`pcm.len() == self.layout().frame_samples()`),
    /// lazily starting or resuming the underlying playback stream if paused.
    fn write_frame(&mut self, pcm: &[i16]) -> Result<()>;

    /// Drains and closes the playback stream during extended silence so audio
    /// devices can suspend cleanly.
    fn pause_idle(&mut self) -> Result<()>;

    /// Returns `true` when a playback stream is currently active.
    fn is_active(&self) -> bool;
}

impl<P: AudioPlayback> AudioPlayback for &mut P {
    fn layout(&self) -> ChannelLayout {
        (**self).layout()
    }

    fn write_frame(&mut self, pcm: &[i16]) -> Result<()> {
        (**self).write_frame(pcm)
    }

    fn pause_idle(&mut self) -> Result<()> {
        (**self).pause_idle()
    }

    fn is_active(&self) -> bool {
        (**self).is_active()
    }
}

/// Returns the backing null-sink name (`<source_name>_sink`) for a virtual
/// microphone source, validating that both identifiers fit within `1..=128`
/// ASCII identifier bytes.
pub fn mic_backing_sink_name(source_name: &str) -> Result<String> {
    validate_pulse_identifier(source_name, "mic_source_name")?;
    let backing = format!("{source_name}_sink");
    validate_pulse_identifier(&backing, "mic_backing_sink_name")?;
    Ok(backing)
}

/// Validates a PulseAudio/PipeWire sink identifier (`a-zA-Z0-9._-`, `1..=128`
/// bytes) against whitespace, control characters, and module argument syntax.
pub fn validate_pulse_identifier(value: &str, label: &str) -> Result<()> {
    if value.is_empty() || value.len() > MAX_PULSE_IDENTIFIER_LEN {
        bail!("Invalid {label} {value:?}: length must be 1..={MAX_PULSE_IDENTIFIER_LEN} bytes.",);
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

/// Parses sink or source names from `pactl list short {sinks,sources}` output.
pub fn parse_short_devices(stdout: &str) -> Vec<&str> {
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
    #[cfg(target_os = "linux")]
    let parent_pid = nix::unistd::getpid();

    // SAFETY:
    // Operation: `CommandExt::pre_exec`.
    // Contract from `std::os::unix::process::CommandExt::pre_exec`: the closure
    // runs in the child process between `fork` and `exec` and must only execute
    // async-signal-safe operations (no heap allocations, no locks, no Rust std
    // I/O that may acquire locks).
    // Evidence:
    // - By `nix` dependency contracts, `SigSet::empty()` wraps `sigemptyset(3)`,
    //   `SigSet::thread_set_mask()` wraps `pthread_sigmask(3)` (both POSIX
    //   async-signal-safe), unblocking `SIGINT`/`SIGTERM` inherited from parent
    //   `signalfd` so teardown and parent-death signals are delivered normally.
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

fn wait_for_exit(child: &mut Child, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return true,
            Ok(None) => {
                if Instant::now() >= deadline {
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

fn terminate_and_reap(child: &mut Child, term_timeout: Duration) {
    if let Ok(Some(_)) = child.try_wait() {
        return;
    }
    if let Ok(pid) = i32::try_from(child.id())
        && let Err(err) = nix::sys::signal::kill(Pid::from_raw(pid), Signal::SIGTERM)
        && err != Errno::ESRCH
    {
        debug!(pid, "SIGTERM to PulseAudio helper failed: {err}");
    }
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

    let deadline = Instant::now() + PACTL_TIMEOUT;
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
                        terminate_and_reap(&mut child, CHILD_SIGTERM_TIMEOUT);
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
                        terminate_and_reap(&mut child, CHILD_SIGTERM_TIMEOUT);
                        return Err(err).context("Failed reading pactl stderr.");
                    },
                }
            }
        }

        if stdout_eof && stderr_eof {
            break;
        }
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            terminate_and_reap(&mut child, CHILD_SIGTERM_TIMEOUT);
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
            terminate_and_reap(&mut child, CHILD_SIGTERM_TIMEOUT);
            return Err(io::Error::from(err)).context("poll on pactl pipes failed.");
        }
    }

    let remaining = deadline.saturating_duration_since(Instant::now());
    if !wait_for_exit(&mut child, remaining) {
        terminate_and_reap(&mut child, CHILD_SIGTERM_TIMEOUT);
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
    if parse_short_devices(&list_stdout).contains(&sink_name) {
        info!(sink = sink_name, "Reusing existing persistent null sink.");
        return Ok(NullSinkOutcome::Reused);
    }

    let sink_arg = format!("sink_name={sink_name}");
    let prop_arg = format!("sink_properties=device.description={description}");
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
        run_pactl(&["set-default-sink", sink_name])?;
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
/// `audiofwdd` restarts. Otherwise loads `module-null-sink` via `pactl` and,
/// when `set_default` is `true`, marks it as the default sink.
pub fn ensure_persistent_null_sink(
    sink_name: &str,
    description: &str,
    set_default: bool,
) -> Result<NullSinkOutcome> {
    ensure_persistent_null_sink_with(sink_name, description, set_default, run_pactl_command)
}

fn ensure_persistent_virtual_mic_with<F>(
    source_name: &str,
    description: &str,
    backing_sink_name: &str,
    set_default_source: bool,
    preferred_default_sink: Option<&str>,
    mut run_pactl: F,
) -> Result<VirtualMicOutcome>
where
    F: FnMut(&[&str]) -> Result<String>,
{
    validate_pulse_identifier(source_name, "mic_source_name")?;
    validate_pulse_description(description)?;
    validate_pulse_identifier(backing_sink_name, "mic_backing_sink_name")?;
    if backing_sink_name == source_name {
        bail!(
            "Invalid virtual mic config: backing sink {backing_sink_name:?} must differ from source {source_name:?}.",
        );
    }
    if let Some(pref) = preferred_default_sink {
        validate_pulse_identifier(pref, "preferred_default_sink")?;
    }

    let sources_stdout = run_pactl(&["list", "short", "sources"])?;
    let sinks_stdout = run_pactl(&["list", "short", "sinks"])?;
    let source_exists = parse_short_devices(&sources_stdout).contains(&source_name);
    let sink_exists = parse_short_devices(&sinks_stdout).contains(&backing_sink_name);
    if source_exists && sink_exists {
        info!(
            source = source_name,
            backing_sink = backing_sink_name,
            "Reusing existing persistent virtual microphone source.",
        );
        return Ok(VirtualMicOutcome::Reused);
    }

    let mut sink_module_id = None;
    if !sink_exists {
        let prev_default_sink = match run_pactl(&["get-default-sink"]) {
            Ok(out) => {
                let trimmed = out.trim();
                (!trimmed.is_empty() && !trimmed.starts_with('@') && trimmed != backing_sink_name)
                    .then(|| trimmed.to_string())
            },
            Err(err) => {
                debug!("Failed to query default sink before loading virtual mic sink: {err:#}");
                None
            },
        };

        let sink_arg = format!("sink_name={backing_sink_name}");
        let sink_prop_arg = format!("sink_properties=device.description={backing_sink_name}");
        let load_sink_stdout = run_pactl(&[
            "load-module",
            "module-null-sink",
            &sink_arg,
            "rate=48000",
            "channels=1",
            "channel_map=mono",
            &sink_prop_arg,
        ])?;
        sink_module_id = load_sink_stdout.trim().parse::<u32>().ok();
        info!(
            backing_sink = backing_sink_name,
            module_id = ?sink_module_id,
            "Created persistent virtual microphone backing null sink.",
        );

        // PipeWire/WirePlumber switches `default-sink` to a newly loaded
        // `module-null-sink`; immediately restore the prior/preferred sink so
        // desktop playback routing is never hijacked.
        let preferred_valid = preferred_default_sink.filter(|&s| s != backing_sink_name);
        let restore_sink = prev_default_sink.as_deref().or(preferred_valid);
        if let Some(sink) = restore_sink {
            if let Err(err) = run_pactl(&["set-default-sink", sink]) {
                if let Some(fallback) = preferred_valid
                    && fallback != sink
                {
                    if let Err(fb_err) = run_pactl(&["set-default-sink", fallback]) {
                        warn!(
                            sink,
                            fallback,
                            "Failed to restore default sink after creating virtual mic sink ({err:#}); fallback failed: {fb_err:#}",
                        );
                    } else {
                        debug!(
                            sink = fallback,
                            "Restored preferred default sink after creating virtual mic sink.",
                        );
                    }
                } else {
                    warn!(
                        sink,
                        "Failed to restore default sink after creating virtual mic sink: {err:#}",
                    );
                }
            } else {
                debug!(
                    sink,
                    "Restored default sink after creating virtual mic sink."
                );
            }
        }
    }

    let mut source_module_id = None;
    if !source_exists {
        let master_arg = format!("master={backing_sink_name}.monitor");
        let source_arg = format!("source_name={source_name}");
        let source_prop_arg = format!("source_properties=device.description={description}");
        let load_source_stdout = match run_pactl(&[
            "load-module",
            "module-remap-source",
            &master_arg,
            &source_arg,
            "rate=48000",
            "channels=1",
            "channel_map=mono",
            &source_prop_arg,
        ]) {
            Ok(out) => out,
            Err(err) => {
                if let Some(id) = sink_module_id {
                    let id_str = id.to_string();
                    if let Err(unload_err) = run_pactl(&["unload-module", &id_str]) {
                        debug!(
                            module_id = id,
                            "Failed rolling back virtual mic backing sink module: {unload_err:#}",
                        );
                    }
                }
                return Err(err);
            },
        };
        source_module_id = load_source_stdout.trim().parse::<u32>().ok();
        info!(
            source = source_name,
            description,
            backing_sink = backing_sink_name,
            module_id = ?source_module_id,
            "Created persistent virtual microphone remap source.",
        );
    }

    if set_default_source {
        run_pactl(&["set-default-source", source_name])?;
        info!(
            source = source_name,
            "Set persistent virtual microphone as default source.",
        );
    }

    Ok(VirtualMicOutcome::Created {
        sink_module_id,
        source_module_id,
    })
}

/// Ensures that a persistent `48 kHz` mono PulseAudio/PipeWire virtual
/// microphone source (`source_name`) backed by a mono `module-null-sink`
/// (`backing_sink_name`) exists without hijacking the default playback sink.
///
/// If both `source_name` and `backing_sink_name` already exist, reuses them
/// untouched so remote conferencing/recording apps stay attached across
/// reconnects and daemon restarts.
pub fn ensure_persistent_virtual_mic(
    source_name: &str,
    description: &str,
    backing_sink_name: &str,
    set_default_source: bool,
    preferred_default_sink: Option<&str>,
) -> Result<VirtualMicOutcome> {
    ensure_persistent_virtual_mic_with(
        source_name,
        description,
        backing_sink_name,
        set_default_source,
        preferred_default_sink,
        run_pactl_command,
    )
}

/// Non-blocking `parec` capture stream reading 20 ms `48 kHz` `s16le` frames
/// in either stereo or mono layout.
///
/// Must be created on the thread that owns and drives it (so Linux
/// `PR_SET_PDEATHSIG` tracks the owning thread's lifetime).
#[derive(Debug)]
pub struct PulseCliCapture {
    layout: ChannelLayout,
    child: Child,
    stdout: Option<ChildStdout>,
    buf: Vec<u8>,
    filled: usize,
}

impl PulseCliCapture {
    fn spawn_command(mut cmd: Command, layout: ChannelLayout) -> Result<Self> {
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        configure_child_process(&mut cmd);

        let mut child = cmd
            .spawn()
            .context("Failed to spawn audio capture process.")?;
        let stdout = child
            .stdout
            .take()
            .expect("capture child stdout configured as piped");
        if let Err(err) = set_nonblocking_fd(stdout.as_fd()) {
            drop(stdout);
            terminate_and_reap(&mut child, CHILD_SIGTERM_TIMEOUT);
            return Err(err).context("Failed to mark capture stdout pipe non-blocking.");
        }
        Ok(Self {
            layout,
            child,
            stdout: Some(stdout),
            buf: vec![0u8; layout.frame_pcm_bytes()],
            filled: 0,
        })
    }

    /// Spawns `parec` capturing 20 ms `48 kHz` `s16le` frames in `layout` from
    /// `device` (or the default PulseAudio/PipeWire capture source when `None`).
    pub fn spawn(device: Option<&str>, layout: ChannelLayout, stream_name: &str) -> Result<Self> {
        if let Some(dev) = device {
            validate_pulse_device(dev)?;
        }
        let mut cmd = Command::new("parec");
        cmd.args([
            "--raw",
            "--rate=48000",
            "--format=s16le",
            "--latency-msec=20",
            "--process-time-msec=20",
            "--client-name=audiofwd",
        ])
        .arg(format!("--channels={}", layout.channels()))
        .arg(format!("--stream-name={stream_name}"));
        if let Some(dev) = device {
            cmd.arg(format!("--device={dev}"));
        }
        Self::spawn_command(cmd, layout).with_context(|| match device {
            Some(dev) => format!("Failed to spawn `parec` ({layout:?}) for device {dev:?}."),
            None => format!("Failed to spawn `parec` ({layout:?}) for default capture source."),
        })
    }

    /// Spawns `parec` capturing 20 ms `48 kHz` stereo `s16le` frames from
    /// `<sink_name>.monitor`.
    pub fn spawn_monitor(sink_name: &str) -> Result<Self> {
        validate_pulse_identifier(sink_name, "sink_name")?;
        let monitor_device = format!("{sink_name}.monitor");
        Self::spawn(
            Some(&monitor_device),
            ChannelLayout::Stereo,
            "audiofwd-capture",
        )
    }
}

impl AudioCapture for PulseCliCapture {
    fn layout(&self) -> ChannelLayout {
        self.layout
    }

    fn poll_fd(&self) -> BorrowedFd<'_> {
        self.stdout
            .as_ref()
            .expect("capture stdout stays present until Drop")
            .as_fd()
    }

    fn try_read_frame(&mut self, out: &mut [i16]) -> io::Result<CaptureRead> {
        let expected_samples = self.layout.frame_samples();
        if out.len() != expected_samples {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "Invalid capture output length {} for {:?} (expected {expected_samples}).",
                    out.len(),
                    self.layout,
                ),
            ));
        }
        let stdout = self
            .stdout
            .as_mut()
            .expect("capture stdout stays present until Drop");
        let frame_bytes = self.buf.len();
        loop {
            match stdout.read(&mut self.buf[self.filled..]) {
                Ok(0) => return Ok(CaptureRead::Eof),
                Ok(n) => {
                    self.filled += n;
                    if self.filled == frame_bytes {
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
        // Close the read end first so parec receives EPIPE if active, then
        // enforce bounded SIGTERM -> SIGKILL reaping even on suspended sinks.
        self.stdout.take();
        terminate_and_reap(&mut self.child, CHILD_SIGTERM_TIMEOUT);
    }
}

/// [`AudioCaptureFactory`] spawning [`PulseCliCapture`] for a configured
/// sink monitor or local capture source.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct PulseCliCaptureFactory {
    device: Option<String>,
    layout: ChannelLayout,
    stream_name: &'static str,
}

impl PulseCliCaptureFactory {
    /// Creates a stereo capture factory reading from `<sink_name>.monitor`.
    pub fn try_new_monitor(sink_name: impl Into<String>) -> Result<Self> {
        let sink_name = sink_name.into();
        validate_pulse_identifier(&sink_name, "sink_name")?;
        Ok(Self {
            device: Some(format!("{sink_name}.monitor")),
            layout: ChannelLayout::Stereo,
            stream_name: "audiofwd-capture",
        })
    }

    /// Creates a capture factory for `layout` targeting `device` (or the
    /// default PulseAudio/PipeWire capture source when `None`).
    pub fn try_new_source(device: Option<String>, layout: ChannelLayout) -> Result<Self> {
        if let Some(dev) = &device {
            validate_pulse_device(dev)?;
        }
        let stream_name = match layout {
            ChannelLayout::Stereo => "audiofwd-capture",
            ChannelLayout::Mono => "audiofwd-mic-capture",
        };
        Ok(Self {
            device,
            layout,
            stream_name,
        })
    }

    /// Returns the configured [`ChannelLayout`].
    pub const fn layout(&self) -> ChannelLayout {
        self.layout
    }

    /// Returns the configured PulseAudio/PipeWire capture device, if any.
    pub fn device(&self) -> Option<&str> {
        self.device.as_deref()
    }
}

impl AudioCaptureFactory for PulseCliCaptureFactory {
    type Capture = PulseCliCapture;

    fn open_capture(&self) -> Result<Self::Capture> {
        PulseCliCapture::spawn(self.device.as_deref(), self.layout, self.stream_name)
    }
}

#[derive(Debug)]
struct ActivePlaybackChild {
    child: Child,
    stdin: Option<ChildStdin>,
}

impl ActivePlaybackChild {
    fn drain_and_close(mut self) {
        // Closing stdin sends EOF so pacat drains cleanly before exiting.
        self.stdin.take();
        if !wait_for_exit(&mut self.child, CHILD_GRACEFUL_EOF_TIMEOUT) {
            terminate_and_reap(&mut self.child, CHILD_SIGTERM_TIMEOUT);
        }
    }
}

impl Drop for ActivePlaybackChild {
    fn drop(&mut self) {
        self.stdin.take();
        terminate_and_reap(&mut self.child, CHILD_SIGTERM_TIMEOUT);
    }
}

/// Non-blocking `pacat` playback backend with lazy start and clean idle drain
/// on extended DTX silence for either stereo or mono layouts.
///
/// Must be driven on the thread that spawns it (so Linux `PR_SET_PDEATHSIG`
/// tracks the owning thread's lifetime).
#[derive(Debug)]
pub struct PulseCliPlayback {
    layout: ChannelLayout,
    program: String,
    args: Vec<String>,
    active: Option<ActivePlaybackChild>,
    write_buf: Vec<u8>,
}

impl PulseCliPlayback {
    fn from_command_spec(program: String, args: Vec<String>, layout: ChannelLayout) -> Self {
        Self {
            layout,
            program,
            args,
            active: None,
            write_buf: vec![0u8; layout.frame_pcm_bytes()],
        }
    }

    /// Creates a lazy `pacat` playback sink for `layout` targeting `device`
    /// (or the default output sink when `None`).
    pub fn try_new(device: Option<String>, layout: ChannelLayout) -> Result<Self> {
        let stream_name = match layout {
            ChannelLayout::Stereo => "audiofwd-playback",
            ChannelLayout::Mono => "audiofwd-mic-playback",
        };
        let mut args = vec![
            "--playback".to_string(),
            "--raw".to_string(),
            "--rate=48000".to_string(),
            format!("--channels={}", layout.channels()),
            "--format=s16le".to_string(),
            "--latency-msec=20".to_string(),
            "--process-time-msec=20".to_string(),
            "--client-name=audiofwd".to_string(),
            format!("--stream-name={stream_name}"),
        ];
        if let Some(dev) = device {
            validate_pulse_device(&dev)?;
            args.push(format!("--device={dev}"));
        }
        Ok(Self::from_command_spec("pacat".to_string(), args, layout))
    }

    fn ensure_spawned(&mut self) -> Result<&mut ActivePlaybackChild> {
        if self.active.is_none() {
            let mut cmd = Command::new(&self.program);
            cmd.args(&self.args)
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .stderr(Stdio::null());
            configure_child_process(&mut cmd);

            let mut child = cmd
                .spawn()
                .with_context(|| format!("Failed to spawn playback helper {:?}.", self.program))?;
            let stdin = child
                .stdin
                .take()
                .expect("playback child stdin configured as piped");
            if let Err(err) = set_nonblocking_fd(stdin.as_fd()) {
                drop(stdin);
                terminate_and_reap(&mut child, CHILD_SIGTERM_TIMEOUT);
                return Err(err).context("Failed to mark playback stdin pipe non-blocking.");
            }
            self.active = Some(ActivePlaybackChild {
                child,
                stdin: Some(stdin),
            });
            debug!(
                program = %self.program,
                layout = ?self.layout,
                "Started audio playback helper.",
            );
        }
        Ok(self.active.as_mut().expect("active verified Some"))
    }

    fn write_all_bounded(&mut self) -> io::Result<()> {
        let active = self.active.as_mut().expect("active spawned before write");
        let stdin = active
            .stdin
            .as_mut()
            .expect("playback stdin stays present while active");
        let deadline = Instant::now() + PLAYBACK_WRITE_TIMEOUT;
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
                    let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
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
    fn layout(&self) -> ChannelLayout {
        self.layout
    }

    fn write_frame(&mut self, pcm: &[i16]) -> Result<()> {
        let expected_samples = self.layout.frame_samples();
        if pcm.len() != expected_samples {
            bail!(
                "Invalid playback PCM length {} for {:?} (expected {expected_samples}).",
                pcm.len(),
                self.layout,
            );
        }
        pcm_i16_to_s16le_bytes(pcm, &mut self.write_buf);
        self.ensure_spawned()?;

        match self.write_all_bounded() {
            Ok(()) => Ok(()),
            Err(err)
                if matches!(
                    err.kind(),
                    io::ErrorKind::BrokenPipe | io::ErrorKind::WriteZero
                ) =>
            {
                warn!("Playback helper exited ({err}); restarting stream.");
                self.active.take();
                self.ensure_spawned()?;
                self.write_all_bounded().map_err(|retry_err| {
                    self.active.take();
                    anyhow::Error::from(retry_err)
                        .context("Failed writing PCM frame after restarting playback helper.")
                })
            },
            Err(err) => {
                // Drop stalled playback child so subsequent frames recover cleanly.
                self.active.take();
                Err(err).context("Failed writing PCM frame to playback helper.")
            },
        }
    }

    fn pause_idle(&mut self) -> Result<()> {
        if let Some(active) = self.active.take() {
            debug!(
                program = %self.program,
                layout = ?self.layout,
                "Pausing audio playback helper on extended silence.",
            );
            active.drain_and_close();
        }
        Ok(())
    }

    fn is_active(&self) -> bool {
        self.active.is_some()
    }
}
