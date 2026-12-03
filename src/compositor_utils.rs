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
use std::sync::Mutex;
use std::time::Duration;

use smithay::backend::input::Axis;
use smithay::input::Seat;
use smithay::input::SeatHandler;
use smithay::input::keyboard::KeyboardTarget;
use smithay::input::keyboard::Layout;
use smithay::input::keyboard::ModifiersState;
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
use smithay::utils::Serial;
use smithay::utils::Size;
use smithay::utils::Transform;
use smithay::utils::user_data::UserDataMap;
use smithay::wayland::compositor::Damage;
use smithay::wayland::compositor::SurfaceAttributes;
use smithay::wayland::shm;
use smithay::wayland::shm::BufferAccessError;
use smithay::wayland::shm::BufferData;

use crate::buffer_pointer::BufferPointer;
use crate::constants;
use crate::filtering::TranslationHint;
use crate::prelude::*;
use crate::serialization::geometry::Rectangle as SerRectangle;
use crate::serialization::wayland::AxisScroll;
use crate::serialization::wayland::AxisSource;
use crate::serialization::wayland::OutputInfo;
use crate::serialization::wayland::RawModifiers;
use crate::serialization::wayland::ViewportState;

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
            // SAFETY: Zeroing initializes all fields (including private
            // padding/restorer fields) of `libc::sigaction`, and
            // `sigbus_handler` matches the `SA_SIGINFO` C ABI.
            unsafe {
                let mut action: nix::libc::sigaction = mem::zeroed();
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

    unsafe fn reraise_default_sigbus() {
        // SAFETY: Both `sigaction` and `raise` are async-signal-safe POSIX
        // calls, and `SA_NODEFER` leaves `SIGBUS` unblocked so `raise`
        // terminates the process immediately with `SIG_DFL`.
        unsafe {
            let mut dfl: nix::libc::sigaction = mem::zeroed();
            dfl.sa_sigaction = nix::libc::SIG_DFL;
            nix::libc::sigaction(nix::libc::SIGBUS, &dfl, ptr::null_mut());
            nix::libc::raise(nix::libc::SIGBUS);
        }
    }

    unsafe fn chain_prev_action(
        signum: nix::libc::c_int,
        info: *mut nix::libc::siginfo_t,
        context: *mut nix::libc::c_void,
    ) {
        let Some(prev) = PREV_SIGBUS_ACTION.get() else {
            // SAFETY: Handler not yet recorded; fall back to default `SIGBUS`.
            unsafe { reraise_default_sigbus() };
            return;
        };

        let handler = prev.sa_sigaction;
        if (prev.sa_flags & nix::libc::SA_SIGINFO) != 0 {
            if handler != 0 && handler != nix::libc::SIG_DFL && handler != nix::libc::SIG_IGN {
                // SAFETY: `prev` was returned by `sigaction(SIGBUS, ...)` with
                // `SA_SIGINFO`, so `sa_sigaction` is a valid 3-arg C handler.
                let f: extern "C" fn(
                    nix::libc::c_int,
                    *mut nix::libc::siginfo_t,
                    *mut nix::libc::c_void,
                ) = unsafe { mem::transmute(handler) };
                f(signum, info, context);
                return;
            }
        } else if handler == nix::libc::SIG_IGN {
            return;
        } else if handler != 0 && handler != nix::libc::SIG_DFL {
            // SAFETY: `prev` was returned by `sigaction(SIGBUS, ...)` without
            // `SA_SIGINFO`, so `sa_sigaction` is a valid 1-arg C handler.
            let f: extern "C" fn(nix::libc::c_int) = unsafe { mem::transmute(handler) };
            f(signum);
            return;
        }

        // SAFETY: Restore previous default disposition and re-raise `SIGBUS`.
        unsafe {
            nix::libc::sigaction(nix::libc::SIGBUS, prev, ptr::null_mut());
            nix::libc::raise(nix::libc::SIGBUS);
        }
    }

    extern "C" fn sigbus_handler(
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
                    // for the lifetime of the active `PoolGuard`. `MAP_FIXED |
                    // MAP_ANONYMOUS` atomically replaces it with readable zero
                    // pages (matching Smithay's `MemMap::nullify`) and is
                    // async-signal-safe.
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
                        // SAFETY: Kernel failed to nullify the truncated map.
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
        // Smithay's or the prior `SIGBUS` handler.
        unsafe { chain_prev_action(signum, info, context) };
    }

    pub(super) struct PoolGuard {
        slot: Option<usize>,
    }

    impl PoolGuard {
        pub(super) fn enter(base: usize, len: usize) -> Self {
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
        pub(super) fn enter(_base: usize, _len: usize) -> Self {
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

        let guard = sigbus_guard::PoolGuard::enter(ptr.addr(), len);
        // SAFETY: `ptr` is non-null and `start..end` lies within the `len`-byte
        // mapping provided by Smithay's `shm::with_buffer_contents`.
        let value = unsafe {
            let ptr = ptr.add(start);
            let buf = BufferPointer::new(&ptr, buffer_len);
            f(buf, spec)
        };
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
    if integer_logical == Size::from(logical_size) {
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
        size: output.mode.dimensions.into(),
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

    let transform: Transform = output.transform.into();
    let scale = output_scale(&output, received_mode.size, transform);
    let location = output.logical_position.unwrap_or(output.location);

    local_output.change_current_state(
        Some(received_mode),
        Some(transform),
        Some(scale),
        Some(location.into()),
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
    buffer_size: (i32, i32),
) -> Rectangle<i32, BufferCoords> {
    let src = viewport_state.and_then(|viewport_state| viewport_state.src);
    let dst = viewport_state.and_then(|viewport_state| viewport_state.dst);
    let scale = f64::from(buffer_scale);

    // Whole buffer in surface-oriented buffer pixels (axes transposed for
    // rotating transforms, without dividing by `buffer_scale` and multiplying
    // back).
    let oriented_size: Size<i32, BufferCoords> = transform.transform_size(Size::from(buffer_size));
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
/// Smithay-validated `buffer_scale >= 1` and positive `buffer_size`.
pub fn damage_to_buffer_rects(
    raw_damage: &[Damage],
    buffer_scale: i32,
    transform: Transform,
    viewport_state: Option<&ViewportState>,
    buffer_size: (i32, i32),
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
        .map(Into::into)
        .collect()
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
    if buffer_size.0 <= 0
        || buffer_size.1 <= 0
        || !delta_logical.0.is_finite()
        || !delta_logical.1.is_finite()
    {
        return None;
    }
    let src = viewport_state.and_then(|vp| vp.src);
    let dst = viewport_state.and_then(|vp| vp.dst);
    let scale = f64::from(buffer_scale.max(1));

    let oriented_size: Size<i32, BufferCoords> = transform.transform_size(Size::from(buffer_size));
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

    let inv = transform.invert();
    let oriented_f64 = oriented_size.to_f64();
    // Map points via `transform_rect_in` (zero-size rect) so `Flipped90` and
    // `Flipped270` stay consistent with `surface_damage_to_buffer`.
    let map_pt = |x: f64, y: f64| -> Point<f64, BufferCoords> {
        inv.transform_rect_in(
            Rectangle::<f64, BufferCoords>::new((x, y).into(), (0.0, 0.0).into()),
            &oriented_f64,
        )
        .loc
    };
    let origin = map_pt(0.0, 0.0);
    let shifted = map_pt(delta_logical.0 * scale_w, delta_logical.1 * scale_h);
    let dx = (shifted.x - origin.x)
        .round()
        .clamp(f64::from(-buffer_size.0), f64::from(buffer_size.0)) as i32;
    let dy = (shifted.y - origin.y)
        .round()
        .clamp(f64::from(-buffer_size.1), f64::from(buffer_size.1)) as i32;
    if dx == 0 && dy == 0 {
        return None;
    }

    let focus_px = focus_logical.and_then(|(lx, ly)| {
        if !lx.is_finite() || !ly.is_finite() {
            return None;
        }
        let px = (lx * scale_w + off_px_x).clamp(0.0, (area_w - 1.0).max(0.0));
        let py = (ly * scale_h + off_px_y).clamp(0.0, (area_h - 1.0).max(0.0));
        let raw = map_pt(px, py);
        let fx = raw.x.round().clamp(0.0, f64::from(buffer_size.0 - 1)) as u32;
        let fy = raw.y.round().clamp(0.0, f64::from(buffer_size.1 - 1)) as u32;
        Some((fx, fy))
    });

    Some(TranslationHint {
        focus_px,
        delta_px: Some((dx, dy)),
    })
}

/// Builds a Smithay [`AxisFrame`] from normalized horizontal and vertical
/// scroll payloads, omitting `v120` for continuous (non-wheel) scrolls so
/// Smithay leaves `AxisFrame::v120` as `None`.
pub fn build_axis_frame(
    time: u32,
    horizontal: AxisScroll,
    vertical: AxisScroll,
    source: Option<AxisSource>,
) -> AxisFrame {
    let mut axis_frame = AxisFrame::new(time);
    if let Some(source) = source {
        axis_frame = axis_frame.source(source.into());
    }
    for (axis, scroll) in [(Axis::Horizontal, horizontal), (Axis::Vertical, vertical)] {
        axis_frame = axis_frame.relative_direction(axis, scroll.relative_direction.into());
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

fn mod_active_in_mask(keymap: &xkb::Keymap, mask: u32, name: &str) -> bool {
    let index = keymap.mod_get_index(name);
    index != xkb::MOD_INVALID && index < u32::BITS && (mask & (1u32 << index)) != 0
}

/// Synchronizes Smithay's keyboard modifier and layout state from host
/// `wl_keyboard.modifiers` raw bitmasks without injecting synthetic
/// `KEY_CAPSLOCK`/`KEY_NUMLOCK` keypresses.
pub fn sync_keyboard_modifiers<D>(
    seat: &Seat<D>,
    data: &mut D,
    raw: RawModifiers,
    layout_index: u32,
    serial: Serial,
) where
    D: SeatHandler + 'static,
    D::KeyboardFocus: KeyboardTarget<D> + Clone,
{
    let Some(keyboard) = seat.get_keyboard() else {
        return;
    };

    let effective = raw.depressed | raw.latched | raw.locked;
    let (desired, num_layouts) = keyboard.with_xkb_state(data, |ctx: XkbContext<'_>| {
        let xkb = ctx.xkb().lock().unwrap();
        // SAFETY: `keymap` is borrowed only inside this lock guard and never cloned.
        let keymap = unsafe { xkb.keymap() };
        let desired = ModifiersState {
            ctrl: mod_active_in_mask(keymap, effective, xkb::MOD_NAME_CTRL),
            alt: mod_active_in_mask(keymap, effective, xkb::MOD_NAME_ALT),
            shift: mod_active_in_mask(keymap, effective, xkb::MOD_NAME_SHIFT),
            caps_lock: mod_active_in_mask(keymap, effective, xkb::MOD_NAME_CAPS),
            logo: mod_active_in_mask(keymap, effective, xkb::MOD_NAME_LOGO),
            num_lock: mod_active_in_mask(keymap, effective, xkb::MOD_NAME_NUM),
            iso_level3_shift: mod_active_in_mask(keymap, effective, xkb::MOD_NAME_ISO_LEVEL3_SHIFT),
            iso_level5_shift: mod_active_in_mask(keymap, effective, xkb::MOD_NAME_MOD3),
            serialized: Default::default(),
        };
        (desired, keymap.num_layouts())
    });

    let current = keyboard.modifier_state();
    let mods_differ = desired.ctrl != current.ctrl
        || desired.alt != current.alt
        || desired.shift != current.shift
        || desired.caps_lock != current.caps_lock
        || desired.logo != current.logo
        || desired.num_lock != current.num_lock
        || desired.iso_level3_shift != current.iso_level3_shift
        || desired.iso_level5_shift != current.iso_level5_shift
        || (current.serialized.latched != 0 && raw.latched == 0);

    let mods_changed = if mods_differ {
        keyboard.set_modifier_state(desired) != 0
    } else {
        false
    };

    // `KeyboardHandle::set_modifier_state` in Smithay 0.7 masks layout indices
    // with `STATE_LAYOUT_*` flags, zeroing `xkb.state`'s layout while leaving
    // `mods_state.serialized.layout_effective` stale when coming from a non-zero
    // layout. Always restore `layout_index` via `XkbContext::set_layout`, and on
    // multi-layout keymaps bounce `0 -> 1 -> 0` inside one `with_xkb_state` call
    // when targeting layout 0 after `set_modifier_state` so `mods_state.serialized`
    // refreshes cleanly and emits a single `wl_keyboard.modifiers` event.
    let layout_broadcast = keyboard.with_xkb_state(data, |mut ctx: XkbContext<'_>| {
        if mods_changed
            && layout_index == 0
            && num_layouts > 1
            && ctx.xkb().lock().unwrap().active_layout() == Layout(0)
        {
            ctx.set_layout(Layout(1));
        }
        let prev_layout = ctx.xkb().lock().unwrap().active_layout();
        ctx.set_layout(Layout(layout_index));
        let new_layout = ctx.xkb().lock().unwrap().active_layout();
        new_layout != prev_layout
    });

    // `set_modifier_state` does not notify the focused client; emit
    // `wl_keyboard.modifiers` directly if `set_layout` did not already do so.
    if mods_changed
        && !layout_broadcast
        && let Some(focus) = keyboard.current_focus()
    {
        focus.modifiers(seat, data, keyboard.modifier_state(), serial);
    }
}

#[cfg(test)]
#[path = "compositor_utils_tests.rs"]
mod tests;
