// Copyright 2024 Google LLC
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
use std::env;
use std::fs;
use std::fs::DirBuilder;
use std::io;
use std::os::unix::fs::DirBuilderExt;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::Mutex;
use std::time::Duration;

use smithay::backend::input::Axis;
use smithay::backend::input::InputTime;
use smithay::input::Seat;
use smithay::input::SeatHandler;
use smithay::input::keyboard::KeyboardHandle;
use smithay::input::keyboard::KeyboardTarget;
use smithay::input::keyboard::XkbConfig;
use smithay::input::keyboard::XkbContext;
use smithay::input::keyboard::xkb;
use smithay::input::pointer::AxisFrame;
use smithay::output::Mode;
use smithay::output::Output;
use smithay::output::Scale;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::protocol::wl_buffer::WlBuffer;
use smithay::reexports::wayland_server::protocol::wl_shm;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::utils::Buffer as BufferCoords;
use smithay::utils::Logical;
use smithay::utils::Physical;
use smithay::utils::Point;
use smithay::utils::Rectangle;
use smithay::utils::Size;
use smithay::utils::Transform;
use smithay::utils::user_data::UserDataMap;
use smithay::wayland::compositor::Damage;
use smithay::wayland::compositor::SurfaceAttributes;
use smithay::wayland::shm;
use smithay::wayland::shm::BufferAccessError;
use smithay::wayland::shm::BufferData;
use speshka::buffer_pointer::BufferPointer;
use speshka::filtering::TranslationHint;
use wprs_protocol::constants;
use wprs_protocol::prelude::*;
use wprs_protocol::serialization::geometry::Rectangle as SerRectangle;
use wprs_protocol::serialization::wayland::AxisScroll;
use wprs_protocol::serialization::wayland::AxisSource;
use wprs_protocol::serialization::wayland::OutputInfo;
use wprs_protocol::serialization::wayland::RawModifiers;
use wprs_protocol::serialization::wayland::ViewportState;

use crate::proto_conv::FromSmithay;
use crate::proto_conv::IntoSmithay;

#[cfg(all(unix, not(miri)))]
mod sigbus_guard {
    use std::mem;
    use std::ptr;
    use std::sync::OnceLock;
    use std::sync::atomic::AtomicU64;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;
    use std::sync::atomic::fence;

    const MAX_ACTIVE_POOLS: usize = 64;
    // Sentinel written to `state` while a slot is claimed for initialization
    // or teardown. Real `mmap` bases are page-aligned (`base & 1 == 0`) and
    // non-zero, so `base | 1` is always distinct from both `0` and `CLAIMING`.
    const CLAIMING: usize = 1;

    #[repr(align(64))]
    struct PoolGuardSlot {
        // Encodes slot lifecycle and fault status in one atomic word:
        // - `0`: free
        // - `CLAIMING` (`1`): exclusively claimed during enter/release
        // - `base` (non-zero, even): active guard for `[base, base + len)`
        // - `base | 1` (non-zero, odd): active guard that caught a `SIGBUS`
        state: AtomicUsize,
        len: AtomicUsize,
        // Even when `len` is stable; incremented to odd before mutating `len`
        // and back to even after, plus bumped on release, so `sigbus_handler`
        // never pairs a recycled slot's `base` and `len`.
        seq: AtomicU64,
    }

    impl PoolGuardSlot {
        const fn new() -> Self {
            Self {
                state: AtomicUsize::new(0),
                len: AtomicUsize::new(0),
                seq: AtomicU64::new(0),
            }
        }
    }

    static ACTIVE_POOLS: [PoolGuardSlot; MAX_ACTIVE_POOLS] =
        [const { PoolGuardSlot::new() }; MAX_ACTIVE_POOLS];
    static PREV_SIGBUS_ACTION: OnceLock<nix::libc::sigaction> = OnceLock::new();

    /// Installs our process-wide `SIGBUS` handler once, chaining to the
    /// previously installed handler (Smithay's `place_sigbus_handler`, which
    /// already ran before `shm::with_buffer_contents` invoked our closure).
    fn ensure_handler_installed() {
        let _ = PREV_SIGBUS_ACTION.get_or_init(|| {
            // SAFETY: `libc::sigaction` is a C POD struct where all-zero bytes
            // validly initialize all fields (including private padding/restorer
            // fields), `sigemptyset` initializes `sa_mask`, and
            // `sigbus_handler` matches the `SA_SIGINFO` C ABI.
            unsafe {
                let mut action: nix::libc::sigaction = mem::zeroed();
                if nix::libc::sigemptyset(&mut action.sa_mask) == -1 {
                    panic!("sigemptyset failed: {}", std::io::Error::last_os_error());
                }
                action.sa_sigaction = sigbus_handler as *const () as nix::libc::sighandler_t;
                action.sa_flags = nix::libc::SA_SIGINFO | nix::libc::SA_NODEFER;

                let mut old_action: nix::libc::sigaction = mem::zeroed();
                if nix::libc::sigaction(nix::libc::SIGBUS, &action, &mut old_action) == -1 {
                    panic!(
                        "sigaction(SIGBUS) failed: {}",
                        std::io::Error::last_os_error()
                    );
                }
                old_action
            }
        });
    }

    /// Restores the default `SIGBUS` disposition and re-raises `SIGBUS`.
    ///
    /// # Safety
    /// Must only be invoked from our `SA_NODEFER` `SIGBUS` handler when the
    /// fault cannot be recovered and the process should terminate with
    /// `SIG_DFL`.
    unsafe fn reraise_default_sigbus() {
        // SAFETY: Both `sigaction` and `raise` are async-signal-safe POSIX
        // calls, `libc::sigaction` accepts all-zero initialization, and
        // `SA_NODEFER` leaves `SIGBUS` unblocked so `raise` terminates the
        // process immediately with `SIG_DFL`.
        unsafe {
            let mut dfl: nix::libc::sigaction = mem::zeroed();
            dfl.sa_sigaction = nix::libc::SIG_DFL;
            nix::libc::sigaction(nix::libc::SIGBUS, &dfl, ptr::null_mut());
            nix::libc::raise(nix::libc::SIGBUS);
        }
    }

    /// Chains a non-matching `SIGBUS` signal to the handler that was installed
    /// before [`ensure_handler_installed`].
    ///
    /// # Safety
    /// Must only be invoked from [`sigbus_handler`] with the `signum`, `info`,
    /// and `context` pointers supplied by the kernel.
    unsafe fn chain_prev_action(
        signum: nix::libc::c_int,
        info: *mut nix::libc::siginfo_t,
        context: *mut nix::libc::c_void,
    ) {
        let Some(prev) = PREV_SIGBUS_ACTION.get() else {
            // SAFETY: Called from `sigbus_handler` before `PREV_SIGBUS_ACTION`
            // was recorded; fall back to default `SIGBUS`.
            unsafe { reraise_default_sigbus() };
            return;
        };

        let handler = prev.sa_sigaction;
        if (prev.sa_flags & nix::libc::SA_SIGINFO) != 0 {
            if handler != 0 && handler != nix::libc::SIG_DFL && handler != nix::libc::SIG_IGN {
                // SAFETY: `prev` was returned by `sigaction(SIGBUS, ...)` with
                // `SA_SIGINFO`, and `handler` is neither null nor a sentinel,
                // so `sa_sigaction` is a valid 3-arg C signal handler; `signum`,
                // `info`, and `context` are the kernel-supplied parameters from
                // our `# Safety` precondition.
                unsafe {
                    let f: unsafe extern "C" fn(
                        nix::libc::c_int,
                        *mut nix::libc::siginfo_t,
                        *mut nix::libc::c_void,
                    ) = mem::transmute(handler);
                    f(signum, info, context);
                }
                return;
            }
        } else if handler == nix::libc::SIG_IGN {
            return;
        } else if handler != 0 && handler != nix::libc::SIG_DFL {
            // SAFETY: `prev` was returned by `sigaction(SIGBUS, ...)` without
            // `SA_SIGINFO`, and `handler` is neither null nor a sentinel, so
            // `sa_sigaction` is a valid 1-arg C signal handler, and `signum`
            // is the kernel-supplied signal number.
            unsafe {
                let f: unsafe extern "C" fn(nix::libc::c_int) = mem::transmute(handler);
                f(signum);
            }
            return;
        }

        // SAFETY: `prev` is a valid `sigaction` returned by the kernel; both
        // `sigaction` and `raise` are async-signal-safe POSIX calls.
        unsafe {
            nix::libc::sigaction(nix::libc::SIGBUS, prev, ptr::null_mut());
            nix::libc::raise(nix::libc::SIGBUS);
        }
    }

    /// Async-signal-safe `SA_SIGINFO` `SIGBUS` handler registered by
    /// [`ensure_handler_installed`].
    ///
    /// # Safety
    /// Must only be invoked by the OS kernel as an `SA_SIGINFO` `SIGBUS`
    /// signal handler, passing an `info` pointer that is either null or points
    /// to a readable, kernel-initialized `siginfo_t`, along with the kernel's
    /// `context` pointer.
    unsafe extern "C" fn sigbus_handler(
        signum: nix::libc::c_int,
        info: *mut nix::libc::siginfo_t,
        context: *mut nix::libc::c_void,
    ) {
        let addr = if info.is_null() {
            0
        } else {
            // SAFETY: `info` is non-null and kernel-populated for `SA_SIGINFO`.
            unsafe { (*info).si_addr() }.addr()
        };

        if addr != 0 {
            let mut matched: Option<(usize, usize)> = None;
            let mut already_nullified = false;
            for slot in &ACTIVE_POOLS {
                let seq1 = slot.seq.load(Ordering::Acquire);
                if (seq1 & 1) != 0 {
                    continue;
                }
                let s1 = slot.state.load(Ordering::Acquire);
                let base = s1 & !1usize;
                if base == 0 {
                    continue;
                }
                let len = slot.len.load(Ordering::Relaxed);
                fence(Ordering::Acquire);
                let seq2 = slot.seq.load(Ordering::Relaxed);
                if seq1 == seq2 && addr >= base && addr - base < len {
                    matched = Some((base, len));
                    if (s1 & 1) != 0 {
                        already_nullified = true;
                    }
                }
            }

            if let Some((base, len)) = matched {
                if !already_nullified {
                    // SAFETY: `base..base + len` is a live page-aligned Smithay
                    // `wl_shm_pool` mapping pinned by Smithay's `RwLockReadGuard`
                    // for the lifetime of the active `PoolGuard`. `MAP_PRIVATE |
                    // MAP_FIXED | MAP_ANONYMOUS` atomically replaces it with
                    // readable zero pages (matching Smithay's `MemMap::nullify`).
                    // Although `mmap` is omitted from POSIX `signal-safety(7)`,
                    // it is a direct Linux syscall (`SYS_mmap`) with no userspace
                    // locks.
                    let mapped = unsafe {
                        nix::libc::mmap(
                            ptr::without_provenance_mut(base),
                            len,
                            nix::libc::PROT_READ | nix::libc::PROT_WRITE,
                            nix::libc::MAP_PRIVATE
                                | nix::libc::MAP_FIXED
                                | nix::libc::MAP_ANONYMOUS,
                            -1,
                            0,
                        )
                    };
                    if mapped == nix::libc::MAP_FAILED {
                        // SAFETY: Kernel failed to nullify the truncated map;
                        // re-raise default `SIGBUS` from our signal handler.
                        unsafe { reraise_default_sigbus() };
                        return;
                    }
                }

                // Mark every active slot guarding this pool mapping using CAS
                // on exact `base` so concurrent readers of the same pool also
                // observe `BadMap` while recycled slots are never touched.
                for slot in &ACTIVE_POOLS {
                    let _ = slot.state.compare_exchange(
                        base,
                        base | 1,
                        Ordering::AcqRel,
                        Ordering::Relaxed,
                    );
                }
                return;
            }
        }

        // SAFETY: Fault address is not in any active guarded pool; chain to
        // Smithay's or the prior `SIGBUS` handler using the kernel-supplied
        // signal parameters.
        unsafe { chain_prev_action(signum, info, context) };
    }

    pub(super) struct PoolGuard {
        slot: Option<usize>,
    }

    impl PoolGuard {
        /// Registers `[base, base + len)` in `ACTIVE_POOLS` until this guard is
        /// dropped or consumed via [`Self::finish`].
        ///
        /// # Safety
        /// The caller must ensure that:
        /// - `[base, base + len)` is a live, page-aligned memory mapping that
        ///   remains mapped (never unmapped, moved, or reallocated) for the
        ///   entire lifetime of the returned `PoolGuard`, and may safely be
        ///   atomically replaced with readable zero pages via
        ///   `mmap(MAP_PRIVATE | MAP_FIXED | MAP_ANONYMOUS)` if a `SIGBUS`
        ///   occurs within that range.
        /// - The returned `PoolGuard` is dropped or consumed by `finish`
        ///   before the mapping is released (never leaked via `mem::forget`).
        pub(super) unsafe fn enter(base: usize, len: usize) -> Self {
            assert!(
                base != 0 && (base & 1) == 0,
                "shm pool mapping base {base:#x} must be non-zero and page-aligned"
            );
            ensure_handler_installed();

            let idx = 'claim: loop {
                for (i, slot) in ACTIVE_POOLS.iter().enumerate() {
                    if slot
                        .state
                        .compare_exchange(0, CLAIMING, Ordering::Acquire, Ordering::Relaxed)
                        .is_ok()
                    {
                        let seq = slot.seq.load(Ordering::Relaxed);
                        slot.seq.store(seq.wrapping_add(1), Ordering::Relaxed);
                        fence(Ordering::Release);
                        slot.len.store(len, Ordering::Release);
                        slot.seq.store(seq.wrapping_add(2), Ordering::Release);
                        // Full barrier: publishes `len`/`seq` (Release) and
                        // prevents subsequent shm loads from hoisting above
                        // guard publication (Acquire).
                        slot.state.swap(base, Ordering::SeqCst);
                        break 'claim i;
                    }
                }
                std::thread::yield_now();
            };

            Self { slot: Some(idx) }
        }

        pub(super) fn finish(mut self) -> bool {
            self.release()
        }

        fn release(&mut self) -> bool {
            let Some(idx) = self.slot.take() else {
                return false;
            };
            let slot = &ACTIVE_POOLS[idx];
            // Full barrier: prevents prior shm reads from sinking past
            // unregistration while atomically capturing the fault bit.
            let prev = slot.state.swap(CLAIMING, Ordering::SeqCst);
            let seq = slot.seq.load(Ordering::Relaxed);
            slot.seq.store(seq.wrapping_add(2), Ordering::Release);
            slot.state.store(0, Ordering::Release);
            (prev & 1) != 0
        }
    }

    impl Drop for PoolGuard {
        fn drop(&mut self) {
            let _ = self.release();
        }
    }
}

#[cfg(not(all(unix, not(miri))))]
mod sigbus_guard {
    pub(super) struct PoolGuard;

    impl PoolGuard {
        /// No-op stub for platforms without the `SIGBUS` guard.
        ///
        /// # Safety
        /// Same contract as the Unix `PoolGuard::enter`: `[base, base + len)`
        /// must remain a live, page-aligned mapping until the guard is dropped
        /// or consumed via [`Self::finish`] (never leaked via `mem::forget`).
        pub(super) unsafe fn enter(_base: usize, _len: usize) -> Self {
            Self
        }

        pub(super) fn finish(self) -> bool {
            false
        }
    }
}

/// Runs `f` with a [`BufferPointer`] view over `buffer`'s `wl_shm` pixel range.
///
/// Installs a process-wide async-signal-safe `SIGBUS` guard covering both the
/// calling thread and any scoped worker threads reading the mapping during `f`.
/// If the client truncates the backing shm file, the pool mapping is atomically
/// replaced with anonymous zero pages, `wl_shm::Error::InvalidFd` is posted on
/// `buffer`, and `Err(BufferAccessError::BadMap)` is returned.
pub fn with_buffer_contents<F, T>(buffer: &WlBuffer, f: F) -> Result<T, BufferAccessError>
where
    F: FnOnce(BufferPointer<u8>, BufferData) -> T,
{
    enum GuardedOutcome<T> {
        Ok(T),
        NullMap,
        Faulted,
    }

    let outcome = shm::with_buffer_contents(buffer, |ptr, len, spec| {
        // A failed `wl_shm_pool.resize` (`mremap`) leaves Smithay's pool map
        // null after posting `InvalidFd` to the client.
        if ptr.is_null() {
            return GuardedOutcome::NullMap;
        }
        // Smithay's `wl_shm_pool.create_buffer` handler already validates
        // `offset >= 0`, `width > 0`, `height > 0`, `stride >= width * bpp`,
        // and `offset + height * stride <= pool.size` (`<= len`), and refuses
        // to shrink pools.
        let start = usize::try_from(spec.offset).expect("validated by Smithay create_buffer");
        let height = usize::try_from(spec.height).expect("validated by Smithay create_buffer");
        let stride = usize::try_from(spec.stride).expect("validated by Smithay create_buffer");
        let buffer_len = height
            .checked_mul(stride)
            .expect("validated by Smithay create_buffer");
        let end = start
            .checked_add(buffer_len)
            .expect("validated by Smithay create_buffer");
        assert!(end <= len, "shm buffer range {start}..{end} exceeds {len}");

        // SAFETY: `ptr..ptr + len` is a live, page-aligned Smithay
        // `wl_shm_pool` mapping pinned by `shm::with_buffer_contents`'s
        // `RwLockReadGuard` until this closure returns, and `guard` is either
        // consumed by `guard.finish()` or dropped on unwind (never forgotten).
        let guard = unsafe { sigbus_guard::PoolGuard::enter(ptr.addr(), len) };
        let buf_ptr;
        // SAFETY: `ptr` is non-null and `start..end` lies within the `len`-byte
        // mapping pinned by Smithay's `shm::with_buffer_contents` for the
        // duration of `f`.
        let buf = unsafe {
            buf_ptr = ptr.add(start);
            BufferPointer::new(&buf_ptr, buffer_len)
        };
        let value = f(buf, spec);
        if guard.finish() {
            GuardedOutcome::Faulted
        } else {
            GuardedOutcome::Ok(value)
        }
    })?;

    match outcome {
        GuardedOutcome::Ok(value) => Ok(value),
        GuardedOutcome::NullMap => Err(BufferAccessError::BadMap),
        GuardedOutcome::Faulted => {
            buffer.post_error(wl_shm::Error::InvalidFd, "Bad pool size.");
            Err(BufferAccessError::BadMap)
        },
    }
}

// Based on https://github.com/Smithay/smithay/blob/b1c682742ac7b9fa08736476df3e651489709ac2/src/desktop/wayland/utils.rs.
#[derive(Debug, Default)]
pub(crate) struct SurfaceFrameThrottlingState(Mutex<Option<Duration>>);

impl SurfaceFrameThrottlingState {
    pub fn update(&self, time: Duration, throttle: Duration) -> bool {
        let mut guard = self.0.lock().unwrap();
        let send_throttled_frame = guard
            .map(|last| time.saturating_sub(last) > throttle)
            .unwrap_or(true);
        if send_throttled_frame {
            *guard = Some(time);
        }
        send_throttled_frame
    }
}

pub fn send_frames(
    surface: &WlSurface,
    data_map: &UserDataMap,
    surface_attributes: &mut SurfaceAttributes,
    time: Duration,
    throttle: Duration,
) -> Result<()> {
    data_map.insert_if_missing_threadsafe(SurfaceFrameThrottlingState::default);
    let surface_frame_throttling_state = data_map
        .get::<SurfaceFrameThrottlingState>()
        .location(loc!())?;
    let frame_overdue = surface_frame_throttling_state.update(time, throttle);

    if frame_overdue {
        for callback in surface_attributes.frame_callbacks.drain(..) {
            debug!(
                "Sending callback for surface {:?}: {:?}",
                surface.id(),
                callback.id()
            );
            callback.done(time.as_millis() as u32);
        }
    }
    Ok(())
}

fn output_scale(
    output: &OutputInfo,
    mode_size: Size<i32, Physical>,
    transform: Transform,
) -> Scale {
    let advertised_integer = output.scale_factor.max(1);
    let Some(logical_size) = output.logical_size else {
        return Scale::Integer(advertised_integer);
    };
    if logical_size.w <= 0 || logical_size.h <= 0 || mode_size.w <= 0 || mode_size.h <= 0 {
        return Scale::Integer(advertised_integer);
    }

    let integer_logical = transform.transform_size(
        mode_size
            .to_f64()
            .to_logical(f64::from(advertised_integer))
            .to_i32_round(),
    );
    if integer_logical == logical_size.into_smithay() {
        return Scale::Integer(advertised_integer);
    }

    let oriented = transform.transform_size(mode_size);
    let ow = f64::from(oriented.w);
    let oh = f64::from(oriented.h);
    let lw = f64::from(logical_size.w);
    let lh = f64::from(logical_size.h);
    // Smithay derives `zxdg_output_v1.logical_size` via `(mode_size / scale).round()`.
    // Pick an isotropic scale inside both axes' rounding intervals when they
    // overlap so clients receive the exact host `logical_size`.
    let low = (ow / (lw + 0.5)).max(oh / (lh + 0.5));
    let high = (ow / (lw - 0.5)).min(oh / (lh - 0.5));
    let mean = 0.5 * (ow / lw + oh / lh);
    let fractional = if mean > low && mean < high {
        mean
    } else if low < high {
        0.5 * (low + high)
    } else {
        mean
    };
    Scale::Custom {
        advertised_integer,
        fractional,
    }
}

pub fn update_output(local_output: &mut Output, output: OutputInfo) {
    let received_mode = Mode {
        size: output.mode.dimensions.into_smithay(),
        refresh: output.mode.refresh_rate,
    };
    if let Some(current_mode) = local_output.current_mode()
        && current_mode != received_mode
    {
        local_output.delete_mode(current_mode);
    }
    if output.mode.preferred {
        local_output.set_preferred(received_mode);
    }

    let transform: Transform = output.transform.into_smithay();
    let scale = output_scale(&output, received_mode.size, transform);
    let location = output.logical_position.unwrap_or(output.location);

    local_output.change_current_state(
        Some(received_mode),
        Some(transform),
        Some(scale),
        Some(location.into_smithay()),
    );
}

pub fn update_surface_outputs<'a, F>(
    surface: &WlSurface,
    new_ids: &HashSet<u32>,
    old_ids: &HashSet<u32>,
    output_accessor: F,
) where
    F: Fn(&u32) -> Option<&'a Output>,
{
    let entered_ids = new_ids.difference(old_ids);
    let left_ids = old_ids.difference(new_ids);

    // careful, a surface can be on multiple outputs, and the surface scale is the largest scale among them
    for id in entered_ids {
        let output = output_accessor(id);
        if let Some(output) = output {
            output.enter(surface);
        }
    }

    for id in left_ids {
        let output = output_accessor(id);
        if let Some(output) = output {
            output.leave(surface);
        }
    }
}

/// Convert a damage rectangle from surface coordinates to buffer coordinates.
///
/// The viewport is part of this mapping, not just buffer_scale: chromium leaves
/// buffer_scale at 1 and scales entirely through the viewport, so using
/// buffer_scale alone makes this the identity and the damage then covers only
/// the top-left corner of the buffer.
fn surface_damage_to_buffer(
    rect: Rectangle<i32, Logical>,
    buffer_scale: i32,
    transform: Transform,
    viewport_state: Option<&ViewportState>,
    buffer_size: Option<(i32, i32)>,
) -> Rectangle<i32, BufferCoords> {
    let src = viewport_state.and_then(|viewport_state| viewport_state.src);
    let dst = viewport_state.and_then(|viewport_state| viewport_state.dst);
    let scale = f64::from(buffer_scale);

    // Whole buffer in surface-oriented buffer pixels (axes transposed for
    // rotating transforms, without dividing by `buffer_scale` and multiplying
    // back).
    let oriented_size: Size<i32, BufferCoords> = match (src, buffer_size) {
        (_, Some((width, height))) => transform.transform_size(Size::from((width, height))),
        (Some(src), None) => Size::from((
            ((src.loc.x + src.size.w).max(0.0) * scale).ceil() as i32,
            ((src.loc.y + src.size.h).max(0.0) * scale).ceil() as i32,
        )),
        // Nothing to scale against: clamp non-positive dimensions and negative
        // origins in `i64` so `transform_rect_in` cannot overflow (Smithay's
        // integer `upscale` saturates at `i32::MAX`).
        (None, None) => {
            let x0 = i64::from(rect.loc.x).max(0);
            let y0 = i64::from(rect.loc.y).max(0);
            let x1 = (i64::from(rect.loc.x) + i64::from(rect.size.w)).clamp(0, i64::from(i32::MAX));
            let y1 = (i64::from(rect.loc.y) + i64::from(rect.size.h)).clamp(0, i64::from(i32::MAX));
            if x1 <= x0 || y1 <= y0 {
                return Rectangle::default();
            }
            let clamped = Rectangle::new(
                Point::from((x0 as i32, y0 as i32)),
                Size::from(((x1 - x0) as i32, (y1 - y0) as i32)),
            );
            let area = Size::from((x1 as i32, y1 as i32));
            return clamped.to_buffer(buffer_scale, transform.invert(), &area);
        },
    };
    let area_w = f64::from(oriented_size.w);
    let area_h = f64::from(oriented_size.h);

    let (src_px_w, src_px_h, off_px_x, off_px_y) = match src {
        Some(src) => (
            src.size.w * scale,
            src.size.h * scale,
            src.loc.x * scale,
            src.loc.y * scale,
        ),
        None => (area_w, area_h, 0.0, 0.0),
    };
    let (scale_w, scale_h) = match dst {
        Some(dst) if dst.w > 0 && dst.h > 0 => {
            (src_px_w / f64::from(dst.w), src_px_h / f64::from(dst.h))
        },
        _ => (scale, scale),
    };

    let rect = rect.to_f64();
    let px0 = (rect.loc.x * scale_w + off_px_x).clamp(0.0, area_w);
    let py0 = (rect.loc.y * scale_h + off_px_y).clamp(0.0, area_h);
    let px1 = ((rect.loc.x + rect.size.w) * scale_w + off_px_x).clamp(0.0, area_w);
    let py1 = ((rect.loc.y + rect.size.h) * scale_h + off_px_y).clamp(0.0, area_h);
    if px1 <= px0 || py1 <= py0 {
        return Rectangle::default();
    }

    // Round outwards at buffer-pixel resolution: too much damage costs a
    // repaint, too little leaves stale pixels. `buffer_transform` is what the
    // client already applied to the buffer, so inverting it maps back to raw
    // buffer coordinates.
    transform.invert().transform_rect_in(
        Rectangle::<i32, BufferCoords>::from_extremities(
            (px0.floor() as i32, py0.floor() as i32),
            (px1.ceil() as i32, py1.ceil() as i32),
        ),
        &oriented_size,
    )
}

/// Bounds retained `SurfaceAttributes::damage` at `SENT_DAMAGE_LIMIT` by
/// collapsing it to a single full-buffer rect so damage queued across failed
/// or bufferless commits cannot grow without bound or be clipped by an offset
/// `wp_viewport` source crop.
pub fn cap_surface_damage(damage: &mut Vec<Damage>) {
    if damage.len() >= constants::SENT_DAMAGE_LIMIT {
        damage.clear();
        damage.push(Damage::Buffer(Rectangle::new(
            (0, 0).into(),
            (i32::MAX, i32::MAX).into(),
        )));
    }
}

/// Converts committed damage to buffer-pixel rects. Callers must pass
/// Smithay-validated `buffer_scale >= 1` and `Some` positive `buffer_size`
/// (when present).
pub fn damage_to_buffer_rects(
    raw_damage: &[Damage],
    buffer_scale: i32,
    transform: Transform,
    viewport_state: Option<&ViewportState>,
    buffer_size: Option<(i32, i32)>,
) -> Vec<SerRectangle<i32>> {
    raw_damage
        .iter()
        .map(|damage| match damage {
            Damage::Buffer(rect) => *rect,
            Damage::Surface(rect) => surface_damage_to_buffer(
                *rect,
                buffer_scale,
                transform,
                viewport_state,
                buffer_size,
            ),
        })
        .map(SerRectangle::from_smithay)
        .collect()
}

struct SurfaceToBufferTransform {
    scale_w: f64,
    scale_h: f64,
    off_px_x: f64,
    off_px_y: f64,
    area_w: f64,
    area_h: f64,
    inv: Transform,
    oriented_f64: Size<f64, BufferCoords>,
    buffer_size: (i32, i32),
}

impl SurfaceToBufferTransform {
    fn new(
        buffer_scale: i32,
        transform: Transform,
        viewport_state: Option<&ViewportState>,
        buffer_size: (i32, i32),
    ) -> Option<Self> {
        if buffer_size.0 <= 0 || buffer_size.1 <= 0 {
            return None;
        }
        let src = viewport_state.and_then(|vp| vp.src);
        let dst = viewport_state.and_then(|vp| vp.dst);
        let scale = f64::from(buffer_scale.max(1));
        let oriented_size: Size<i32, BufferCoords> =
            transform.transform_size(Size::from(buffer_size));
        let area_w = f64::from(oriented_size.w);
        let area_h = f64::from(oriented_size.h);
        let (src_px_w, src_px_h, off_px_x, off_px_y) = match src {
            Some(src) => (
                src.size.w * scale,
                src.size.h * scale,
                src.loc.x * scale,
                src.loc.y * scale,
            ),
            None => (area_w, area_h, 0.0, 0.0),
        };
        let (scale_w, scale_h) = match dst {
            Some(dst) if dst.w > 0 && dst.h > 0 => {
                (src_px_w / f64::from(dst.w), src_px_h / f64::from(dst.h))
            },
            _ => (scale, scale),
        };
        Some(Self {
            scale_w,
            scale_h,
            off_px_x,
            off_px_y,
            area_w,
            area_h,
            inv: transform.invert(),
            oriented_f64: oriented_size.to_f64(),
            buffer_size,
        })
    }

    // Map points via `transform_rect_in` (zero-size rect) so `Flipped90` and
    // `Flipped270` stay consistent with `surface_damage_to_buffer`.
    fn map_oriented_pt(&self, x: f64, y: f64) -> Point<f64, BufferCoords> {
        self.inv
            .transform_rect_in(
                Rectangle::<f64, BufferCoords>::new((x, y).into(), (0.0, 0.0).into()),
                &self.oriented_f64,
            )
            .loc
    }

    fn map_logical_point(&self, lx: f64, ly: f64) -> Option<(u32, u32)> {
        if !lx.is_finite() || !ly.is_finite() {
            return None;
        }
        let px = (lx * self.scale_w + self.off_px_x).clamp(0.0, (self.area_w - 1.0).max(0.0));
        let py = (ly * self.scale_h + self.off_px_y).clamp(0.0, (self.area_h - 1.0).max(0.0));
        let raw = self.map_oriented_pt(px, py);
        let fx = raw.x.round().clamp(0.0, f64::from(self.buffer_size.0 - 1)) as u32;
        let fy = raw.y.round().clamp(0.0, f64::from(self.buffer_size.1 - 1)) as u32;
        Some((fx, fy))
    }
}

/// Converts a surface-local logical point into clamped buffer-pixel coordinates
/// using `buffer_scale`, `buffer_transform`, and optional `wp_viewport`.
pub fn surface_point_to_buffer(
    point_logical: (f64, f64),
    buffer_scale: i32,
    transform: Transform,
    viewport_state: Option<&ViewportState>,
    buffer_size: (i32, i32),
) -> Option<(u32, u32)> {
    SurfaceToBufferTransform::new(buffer_scale, transform, viewport_state, buffer_size)?
        .map_logical_point(point_logical.0, point_logical.1)
}

/// Converts a surface-local logical pointer focus and suggested content
/// translation delta (`dst = src + delta`) into buffer-pixel coordinates using
/// `buffer_scale`, `buffer_transform`, and optional `wp_viewport`.
pub fn surface_translation_hint_to_buffer(
    focus_logical: Option<(f64, f64)>,
    delta_logical: (f64, f64),
    buffer_scale: i32,
    transform: Transform,
    viewport_state: Option<&ViewportState>,
    buffer_size: (i32, i32),
) -> Option<TranslationHint> {
    if !delta_logical.0.is_finite() || !delta_logical.1.is_finite() {
        return None;
    }
    let mapping =
        SurfaceToBufferTransform::new(buffer_scale, transform, viewport_state, buffer_size)?;
    let origin = mapping.map_oriented_pt(0.0, 0.0);
    let shifted = mapping.map_oriented_pt(
        delta_logical.0 * mapping.scale_w,
        delta_logical.1 * mapping.scale_h,
    );
    let dx = (shifted.x - origin.x)
        .round()
        .clamp(f64::from(-buffer_size.0), f64::from(buffer_size.0)) as i32;
    let dy = (shifted.y - origin.y)
        .round()
        .clamp(f64::from(-buffer_size.1), f64::from(buffer_size.1)) as i32;
    if dx == 0 && dy == 0 {
        return None;
    }

    let focus_px = focus_logical.and_then(|(lx, ly)| mapping.map_logical_point(lx, ly));

    Some(TranslationHint {
        focus_px,
        delta_px: Some((dx, dy)),
    })
}

/// Builds a Smithay [`AxisFrame`] from normalized horizontal and vertical
/// scroll payloads, omitting `v120` for continuous (non-wheel) scrolls so
/// Smithay leaves `AxisFrame::v120` as `None`.
pub fn build_axis_frame(
    time: InputTime,
    horizontal: AxisScroll,
    vertical: AxisScroll,
    source: Option<AxisSource>,
) -> AxisFrame {
    let mut axis_frame = AxisFrame::new(time);
    if let Some(source) = source {
        axis_frame = axis_frame.source(source.into_smithay());
    }
    for (axis, scroll) in [(Axis::Horizontal, horizontal), (Axis::Vertical, vertical)] {
        axis_frame = axis_frame.relative_direction(axis, scroll.relative_direction.into_smithay());
        if scroll.absolute != 0.0 {
            axis_frame = axis_frame.value(axis, scroll.absolute);
        }
        if scroll.v120 != 0 {
            axis_frame = axis_frame.v120(axis, scroll.v120);
        }
        if scroll.stop {
            axis_frame = axis_frame.stop(axis);
        }
    }
    axis_frame
}

/// Default initial keyboard repeat delay in milliseconds (matching X11/Wayland
/// defaults) before a host compositor advertises `wl_keyboard.repeat_info`.
pub const DEFAULT_KEYBOARD_REPEAT_DELAY_MS: i32 = 600;

/// Default keyboard repeat rate in keys per second (matching X11/Wayland
/// defaults) before a host compositor advertises `wl_keyboard.repeat_info`.
pub const DEFAULT_KEYBOARD_REPEAT_RATE_HZ: i32 = 25;

/// Evdev keycodes for standard modifier keys (see `linux/input-event-codes.h`).
const MODIFIER_KEYCODES: [u32; 8] = [
    /* KEY_LEFTCTRL */ 29, /* KEY_RIGHTCTRL */ 97, /* KEY_LEFTALT */ 56,
    /* KEY_RIGHTALT */ 100, /* KEY_LEFTMETA */ 125, /* KEY_RIGHTMETA */ 126,
    /* KEY_LEFTSHIFT */ 42, /* KEY_RIGHTSHIFT */ 54,
];

/// Returns whether an evdev keycode is a standard modifier key that should be
/// applied before non-modifier held keys during `wl_keyboard.enter`.
pub fn is_modifier_keycode(keycode: u32) -> bool {
    MODIFIER_KEYCODES.contains(&keycode)
}

const MINIMAL_XKB_FILES: [(&str, &str); 5] = [
    (
        "rules/evdev",
        "! model = keycodes\n  * = min\n! layout = symbols\n  * = min\n! model = types\n  * = min\n! model = compat\n  * = min\n",
    ),
    (
        "keycodes/min",
        "default xkb_keycodes \"min\" { minimum = 8; maximum = 255; };\n",
    ),
    (
        "types/min",
        "default xkb_types \"min\" { virtual_modifiers NumLock; type \"ONE_LEVEL\" { modifiers = none; map[none] = Level1; level_name[Level1] = \"Any\"; }; };\n",
    ),
    (
        "compat/min",
        "default xkb_compatibility \"min\" { interpret Any+AnyOf(all) { action = SetMods(modifiers=modMapMods); }; };\n",
    ),
    (
        "symbols/min",
        "default xkb_symbols \"min\" { name[Group1] = \"Minimal\"; };\n",
    ),
];

/// Materializes a tiny self-contained XKB RMLVO ruleset under `root_dir` so
/// headless hosts and minimal containers without `xkeyboard-config` can still
/// initialize a placeholder seat keyboard until a client attaches and sends
/// the real host keymap string.
pub fn write_minimal_xkb_config_root(root_dir: &Path) -> io::Result<()> {
    DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(root_dir)?;
    fs::set_permissions(root_dir, fs::Permissions::from_mode(0o700))?;
    for (rel_path, contents) in MINIMAL_XKB_FILES {
        let full_path = root_dir.join(rel_path);
        if let Some(parent) = full_path.parent() {
            DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(parent)?;
            fs::set_permissions(parent, fs::Permissions::from_mode(0o700))?;
        }
        fs::write(&full_path, contents)?;
        fs::set_permissions(&full_path, fs::Permissions::from_mode(0o600))?;
    }
    Ok(())
}

/// Checks whether `libxkbcommon` can compile a baseline `evdev/pc105/us`
/// keymap from the current environment; if not (for example on headless
/// containers without `xkeyboard-config` or with a broken `XKB_CONFIG_ROOT`),
/// materializes a minimal self-contained XKB ruleset under
/// `<runtime_dir>/xkb-fallback` and sets `XKB_CONFIG_ROOT` to it.
///
/// Returns `Ok(true)` if the fallback ruleset was activated, `Ok(false)` if
/// system XKB data was already usable.
///
/// # Safety
///
/// The caller must ensure no other threads exist in the current process (or
/// that no other thread concurrently reads or mutates the process environment)
/// for the duration of this call, as required by [`std::env::set_var`].
pub unsafe fn prepare_fallback_xkb_config_root_if_needed(runtime_dir: &Path) -> io::Result<bool> {
    let ctx = xkb::Context::new(xkb::CONTEXT_NO_FLAGS);
    if xkb::Keymap::new_from_names(
        &ctx,
        "evdev",
        "pc105",
        "us",
        "",
        None,
        xkb::KEYMAP_COMPILE_NO_FLAGS,
    )
    .is_some()
    {
        return Ok(false);
    }

    let fallback_root = runtime_dir.join("xkb-fallback");
    write_minimal_xkb_config_root(&fallback_root)?;
    // SAFETY:
    // Operation: `std::env::set_var("XKB_CONFIG_ROOT", &fallback_root)`.
    // Contract from `std::env::set_var`: no other thread may concurrently read
    // or mutate the process environment.
    // Evidence:
    // - By this function's `# Safety` precondition, the caller guarantees
    //   single-threaded execution for the duration of this call.
    // - No threads are spawned inside this function.
    unsafe {
        env::set_var("XKB_CONFIG_ROOT", &fallback_root);
    }
    Ok(true)
}

/// Attaches the initial seat keyboard, falling back from `XkbConfig::default()`
/// to explicit `evdev/pc105/us` when host `XKB_DEFAULT_*` environment variables
/// specify an unavailable layout/rules/model.
pub fn add_default_seat_keyboard<D>(
    seat: &mut Seat<D>,
    repeat_delay: i32,
    repeat_rate: i32,
) -> Result<KeyboardHandle<D>>
where
    D: SeatHandler + 'static,
    D::KeyboardFocus: KeyboardTarget<D> + Clone,
{
    match seat.add_keyboard(XkbConfig::default(), repeat_delay, repeat_rate) {
        Ok(keyboard) => Ok(keyboard),
        Err(default_err) => {
            warn!(
                "Failed to initialize default XKB keymap ({default_err}); falling back to evdev/pc105/us.",
            );
            seat.add_keyboard(
                XkbConfig {
                    rules: "evdev",
                    model: "pc105",
                    layout: "us",
                    variant: "",
                    options: None,
                },
                repeat_delay,
                repeat_rate,
            )
            .location(loc!())
        },
    }
}

/// Synchronizes Smithay's keyboard modifier and layout state from host
/// `wl_keyboard.modifiers` raw bitmasks without injecting synthetic
/// `KEY_CAPSLOCK`/`KEY_NUMLOCK` keypresses.
pub fn sync_keyboard_modifiers<D>(
    seat: &Seat<D>,
    data: &mut D,
    raw: RawModifiers,
    layout_index: u32,
) where
    D: SeatHandler + 'static,
    D::KeyboardFocus: KeyboardTarget<D> + Clone,
{
    let Some(keyboard) = seat.get_keyboard() else {
        return;
    };

    keyboard.with_xkb_state(data, |mut ctx: XkbContext<'_>| {
        ctx.set_modifier_mask(raw.depressed, raw.latched, raw.locked, layout_index);
    });
}

/// Returns whether `(w, h)` satisfies the Wayland `wl_surface.set_buffer_scale`
/// divisibility requirement (`wl_surface::Error::InvalidSize` when `false`):
/// without a `wp_viewport` source rectangle or destination size overriding the
/// surface size, both buffer dimensions must be exact multiples of
/// `buffer_scale` when `buffer_scale > 1` (invariant across all 8 transforms).
#[inline]
pub fn is_buffer_size_valid_for_scale(
    buffer_size: (i32, i32),
    buffer_scale: i32,
    has_viewport_override: bool,
) -> bool {
    if has_viewport_override || buffer_scale <= 1 {
        return true;
    }
    buffer_size.0 % buffer_scale == 0 && buffer_size.1 % buffer_scale == 0
}

#[cfg(kani)]
#[path = "compositor_utils_kani.rs"]
mod kani_proofs;

#[cfg(test)]
#[path = "compositor_utils_tests.rs"]
mod tests;
