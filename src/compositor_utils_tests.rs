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

use smithay::backend::input::AxisRelativeDirection as SmithayAxisRelativeDirection;
use smithay::backend::input::AxisSource as SmithayAxisSource;
use smithay::utils::Point;
use smithay_client_toolkit::reexports::client::protocol::wl_pointer::AxisRelativeDirection as SctkAxisRelativeDirection;
use smithay_client_toolkit::seat::pointer::AxisScroll as SctkAxisScroll;

use super::*;
use crate::serialization::geometry;
use crate::serialization::wayland::AxisRelativeDirection;

fn viewport(src: Option<geometry::Rectangle<f64>>, dst: Option<(i32, i32)>) -> ViewportState {
    ViewportState {
        src,
        dst: dst.map(|(w, h)| geometry::Size { w, h }),
    }
}

fn damage(x: i32, y: i32, w: i32, h: i32) -> Rectangle<i32, Logical> {
    Rectangle::new(Point::from((x, y)), Size::from((w, h)))
}

fn buffer_rect(x: i32, y: i32, w: i32, h: i32) -> Rectangle<i32, BufferCoords> {
    Rectangle::new(Point::from((x, y)), Size::from((w, h)))
}

/// A surface with no viewport and a buffer matching its size needs no
/// conversion at all.
#[test]
fn identity() {
    assert_eq!(
        surface_damage_to_buffer(
            damage(10, 20, 30, 40),
            1,
            Transform::Normal,
            None,
            (100, 100),
        ),
        buffer_rect(10, 20, 30, 40),
    );
}

#[test]
fn buffer_scale_without_viewport() {
    assert_eq!(
        surface_damage_to_buffer(
            damage(10, 20, 30, 40),
            2,
            Transform::Normal,
            None,
            (200, 200),
        ),
        buffer_rect(20, 40, 60, 80),
    );
}

/// Regression test for damage covering only the top-left corner of the
/// buffer. Chromium leaves buffer_scale at 1 and scales through the
/// viewport instead, so the destination ratio is the only thing that
/// relates surface coordinates to the 2x buffer.
#[test]
fn viewport_destination_scales_damage() {
    let vp = viewport(None, Some((1733, 729)));
    let buffer = (3466, 1458);

    // Full-surface damage has to reach the whole buffer.
    assert_eq!(
        surface_damage_to_buffer(
            damage(0, 0, 1733, 729),
            1,
            Transform::Normal,
            Some(&vp),
            buffer,
        ),
        buffer_rect(0, 0, 3466, 1458),
    );

    // And a partial rect keeps its position relative to the buffer.
    assert_eq!(
        surface_damage_to_buffer(
            damage(16, 153, 1701, 403),
            1,
            Transform::Normal,
            Some(&vp),
            buffer,
        ),
        buffer_rect(32, 306, 3402, 806),
    );

    // Rotating transform transposes the buffer size before dividing by `dst`.
    let rotated_vp = viewport(None, Some((729, 1733)));
    assert_eq!(
        surface_damage_to_buffer(
            damage(0, 0, 729, 1733),
            1,
            Transform::_90,
            Some(&rotated_vp),
            buffer,
        ),
        buffer_rect(0, 0, 3466, 1458),
    );
}

/// The viewport source rectangle is defined in surface-local coordinates,
/// so it both sets the pre-destination size and offsets the result.
#[test]
fn viewport_source_crops_and_offsets() {
    let viewport = viewport(
        Some(geometry::Rectangle::new(10.0, 10.0, 100.0, 50.0)),
        Some((200, 100)),
    );
    assert_eq!(
        surface_damage_to_buffer(
            damage(0, 0, 200, 100),
            1,
            Transform::Normal,
            Some(&viewport),
            (400, 200),
        ),
        buffer_rect(10, 10, 100, 50),
    );

    // `wp_viewport` `src` is in surface-local coordinates, so `buffer_scale = 2`
    // scales both `src.loc` and `src.size` into buffer pixels.
    assert_eq!(
        surface_damage_to_buffer(
            damage(0, 0, 200, 100),
            2,
            Transform::Normal,
            Some(&viewport),
            (400, 200),
        ),
        buffer_rect(20, 20, 200, 100),
    );
}

/// A rotating transform mirrors the rect within the whole buffer, not
/// within the viewport source rectangle.
#[test]
fn viewport_source_with_transform() {
    let viewport = viewport(
        Some(geometry::Rectangle::new(10.0, 10.0, 100.0, 50.0)),
        Some((200, 100)),
    );
    assert_eq!(
        surface_damage_to_buffer(
            damage(0, 0, 200, 100),
            1,
            Transform::_180,
            Some(&viewport),
            (400, 200),
        ),
        buffer_rect(290, 140, 100, 50),
    );
}

/// Damage must never come out too small: a rect that lands on fractional
/// coordinates has to grow to cover them at buffer-pixel resolution.
#[test]
fn rounds_outward() {
    let viewport_1x = viewport(None, Some((100, 100)));
    // 3/2 scaling: x 1 -> 1.5 floors to 1, right edge 2 -> 3.0 stays 3.
    assert_eq!(
        surface_damage_to_buffer(
            damage(1, 1, 1, 1),
            1,
            Transform::Normal,
            Some(&viewport_1x),
            (150, 150),
        ),
        buffer_rect(1, 1, 2, 2),
    );

    // Fractional `wp_viewport` + `buffer_scale = 2` rounds at buffer-pixel
    // resolution (`[1.5, 3.0)` -> `[1, 3)`), not coarse logical resolution (`[0, 4)`).
    let viewport_2x = viewport(None, Some((200, 200)));
    assert_eq!(
        surface_damage_to_buffer(
            damage(1, 1, 1, 1),
            2,
            Transform::Normal,
            Some(&viewport_2x),
            (300, 300),
        ),
        buffer_rect(1, 1, 2, 2),
    );

    // Odd-dimension rotated/mirrored HiDPI buffers must map exact edge rows/cols
    // without logical `area.ceil()` shifting by `buffer_scale` or overshooting.
    for (transform, buffer, expected) in [
        (Transform::_180, (100, 101), buffer_rect(80, 81, 20, 20)),
        (
            Transform::Flipped180,
            (100, 101),
            buffer_rect(0, 81, 20, 20),
        ),
        (Transform::_90, (100, 101), buffer_rect(0, 81, 20, 20)),
        (Transform::Flipped, (101, 100), buffer_rect(81, 0, 20, 20)),
        (Transform::_270, (101, 100), buffer_rect(81, 0, 20, 20)),
    ] {
        assert_eq!(
            surface_damage_to_buffer(damage(0, 0, 10, 10), 2, transform, None, buffer),
            expected,
            "{transform:?} {buffer:?}"
        );
    }

    // Non-power-of-two scale (`7`) stays within exact buffer bounds without
    // 1-ULP `(w / scale) * scale` overshoot (`29`).
    assert_eq!(
        surface_damage_to_buffer(damage(0, 0, 5, 5), 7, Transform::Normal, None, (29, 29)),
        buffer_rect(0, 0, 29, 29),
    );
}

/// Every transform, against the region the compositor actually samples.
///
/// Confirmed against mutter: with any of these wrong the window stops
/// repainting entirely.
#[test]
fn every_transform_maps_to_the_displayed_region() {
    // A 1200x800 buffer shown through a viewport that crops to 560x360 and
    // scales it down to a 600x400 surface.
    let viewport = viewport(
        Some(geometry::Rectangle::new(20.0, 20.0, 560.0, 360.0)),
        Some((600, 400)),
    );
    let buffer = (1200, 800);

    let cases = [
        (Transform::Normal, buffer_rect(20, 20, 560, 360)),
        (Transform::_90, buffer_rect(20, 220, 360, 560)),
        (Transform::_180, buffer_rect(620, 420, 560, 360)),
        (Transform::_270, buffer_rect(820, 20, 360, 560)),
        (Transform::Flipped, buffer_rect(620, 20, 560, 360)),
        (Transform::Flipped90, buffer_rect(20, 20, 360, 560)),
        (Transform::Flipped180, buffer_rect(20, 420, 560, 360)),
        (Transform::Flipped270, buffer_rect(820, 220, 360, 560)),
    ];

    for (transform, expected) in cases {
        let damage = surface_damage_to_buffer(
            damage(0, 0, 600, 400),
            1,
            transform,
            Some(&viewport),
            buffer,
        );
        assert_eq!(damage, expected, "{transform:?}");

        // Whatever the transform, the damage has to land inside the buffer.
        assert!(
            damage.loc.x >= 0 && damage.loc.y >= 0,
            "{transform:?} damage starts outside the buffer: {damage:?}"
        );
        assert!(
            damage.loc.x + damage.size.w <= 1200 && damage.loc.y + damage.size.h <= 800,
            "{transform:?} damage runs past the buffer: {damage:?}"
        );
    }
}

#[test]
fn full_surface_max_and_negative_damage_clamps_under_transforms() {
    let transforms = [
        Transform::Normal,
        Transform::_90,
        Transform::_180,
        Transform::_270,
        Transform::Flipped,
        Transform::Flipped90,
        Transform::Flipped180,
        Transform::Flipped270,
    ];
    for transform in transforms {
        let full = surface_damage_to_buffer(
            damage(0, 0, i32::MAX, i32::MAX),
            2,
            transform,
            None,
            (3840, 2160),
        );
        assert_eq!(full, buffer_rect(0, 0, 3840, 2160), "{transform:?}");
        assert_eq!(
            crate::filtering::compute_partial_row_bands(&[full.into()], 3840, 2160),
            None,
            "{transform:?}"
        );

        let neg = surface_damage_to_buffer(
            damage(i32::MIN / 2, -50, i32::MAX, i32::MAX),
            2,
            transform,
            None,
            (3840, 2160),
        );
        assert_eq!(neg, buffer_rect(0, 0, 3840, 2160), "{transform:?}");

        // Completely off-screen, edge-touching, and non-positive rects
        // clamp to empty `Rectangle::default()` (`Size::new`
        // `debug_assert`s non-negative dimensions, while release builds
        // accept negative `wl_surface.damage` sizes into `pub w`/`pub h`).
        let (logical_w, logical_h) = match transform {
            Transform::Normal | Transform::_180 | Transform::Flipped | Transform::Flipped180 => {
                (1920, 1080)
            },
            Transform::_90 | Transform::_270 | Transform::Flipped90 | Transform::Flipped270 => {
                (1080, 1920)
            },
        };
        let mut neg_w = damage(10, 10, 0, 20);
        neg_w.size.w = -5;
        let mut neg_h = damage(10, 10, 20, 0);
        neg_h.size.h = -5;
        for empty_rect in [
            damage(-20, 10, 20, 20),
            damage(logical_w, 10, 20, 20),
            damage(10, -20, 20, 20),
            damage(10, logical_h, 20, 20),
            damage(10, 10, 0, 20),
            damage(10, 10, 20, 0),
            neg_w,
            neg_h,
        ] {
            assert_eq!(
                surface_damage_to_buffer(empty_rect, 2, transform, None, (3840, 2160)),
                Rectangle::default(),
                "{transform:?} {empty_rect:?}"
            );
        }
    }
}

#[test]
fn cap_surface_damage_and_damage_to_buffer_rects() {
    let mut raw_damage: Vec<Damage> = (0..constants::SENT_DAMAGE_LIMIT - 1)
        .map(|i| {
            if i == 0 {
                Damage::Buffer(buffer_rect(5, 6, 7, 8))
            } else {
                Damage::Surface(damage(10, 20, 30, 40))
            }
        })
        .collect();
    cap_surface_damage(&mut raw_damage);
    assert_eq!(raw_damage.len(), constants::SENT_DAMAGE_LIMIT - 1);

    let converted = damage_to_buffer_rects(&raw_damage, 2, Transform::Normal, None, (3840, 2160));
    assert_eq!(converted.len(), constants::SENT_DAMAGE_LIMIT - 1);
    assert_eq!(converted[0], SerRectangle::new(5, 6, 7, 8));
    assert_eq!(converted[1], SerRectangle::new(20, 40, 60, 80));

    // At `SENT_DAMAGE_LIMIT`, `cap_surface_damage` collapses to a single
    // `Damage::Buffer` rect that forces a full-buffer sync (`None`) even
    // under an offset `wp_viewport` source crop covering `< 75%` of height.
    raw_damage.push(Damage::Surface(damage(1, 1, 2, 2)));
    cap_surface_damage(&mut raw_damage);
    assert_eq!(
        raw_damage,
        vec![Damage::Buffer(buffer_rect(0, 0, i32::MAX, i32::MAX))]
    );

    let cropped_vp = viewport(
        Some(geometry::Rectangle::new(0.0, 400.0, 1920.0, 680.0)),
        Some((1920, 680)),
    );
    for transform in [
        Transform::Normal,
        Transform::_90,
        Transform::_180,
        Transform::_270,
        Transform::Flipped,
        Transform::Flipped90,
        Transform::Flipped180,
        Transform::Flipped270,
    ] {
        let capped_rects =
            damage_to_buffer_rects(&raw_damage, 2, transform, Some(&cropped_vp), (1920, 1080));
        assert_eq!(
            capped_rects,
            vec![SerRectangle::new(0, 0, i32::MAX, i32::MAX)]
        );
        assert_eq!(
            crate::filtering::compute_partial_row_bands(&capped_rects, 1920, 1080),
            None,
            "{transform:?}"
        );
    }
}

#[cfg(all(unix, not(miri)))]
mod sigbus_tests {
    use std::ffi::CString;
    use std::io::Write;
    use std::num::NonZeroUsize;
    use std::os::fd::AsFd;
    use std::os::fd::AsRawFd;
    use std::os::fd::FromRawFd;
    use std::os::fd::OwnedFd;
    use std::os::unix::net::UnixStream;
    use std::sync::Arc;
    use std::sync::Barrier;

    use smithay::reexports::wayland_server::Client;
    use smithay::reexports::wayland_server::Display;
    use smithay::reexports::wayland_server::backend::ClientData;
    use smithay::reexports::wayland_server::backend::ClientId as ServerClientId;
    use smithay::reexports::wayland_server::backend::DisconnectReason;
    use smithay::reexports::wayland_server::protocol::wl_buffer::WlBuffer as ServerWlBuffer;
    use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface as ServerWlSurface;
    use smithay::wayland::buffer::BufferHandler;
    use smithay::wayland::compositor;
    use smithay::wayland::compositor::BufferAssignment;
    use smithay::wayland::compositor::CompositorClientState;
    use smithay::wayland::compositor::CompositorHandler;
    use smithay::wayland::compositor::CompositorState;
    use smithay::wayland::compositor::SurfaceAttributes;
    use smithay::wayland::shm::ShmHandler;
    use smithay::wayland::shm::ShmState;
    use smithay_client_toolkit::reexports::client::Connection;
    use smithay_client_toolkit::reexports::client::Dispatch;
    use smithay_client_toolkit::reexports::client::EventQueue;
    use smithay_client_toolkit::reexports::client::QueueHandle;
    use smithay_client_toolkit::reexports::client::protocol::wl_buffer::WlBuffer as ClientWlBuffer;
    use smithay_client_toolkit::reexports::client::protocol::wl_compositor::WlCompositor as ClientWlCompositor;
    use smithay_client_toolkit::reexports::client::protocol::wl_registry;
    use smithay_client_toolkit::reexports::client::protocol::wl_shm as client_wl_shm;
    use smithay_client_toolkit::reexports::client::protocol::wl_shm::WlShm as ClientWlShm;
    use smithay_client_toolkit::reexports::client::protocol::wl_shm_pool::WlShmPool as ClientWlShmPool;
    use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface as ClientWlSurface;

    use super::*;
    use crate::filtering;
    use crate::serialization::ClientId;
    use crate::serialization::framing::CompressionMode;
    use crate::serialization::wayland::BufferFormat;
    use crate::serialization::wayland::BufferMetadata;
    use crate::serialization::wayland::WlSurfaceId;
    use crate::sharding_compression::ShardingCompressor;

    struct TestClientData {
        compositor_state: CompositorClientState,
    }

    impl ClientData for TestClientData {
        fn initialized(&self, _: ServerClientId) {}
        fn disconnected(&self, _: ServerClientId, _: DisconnectReason) {}
    }

    struct ShmTestServer {
        compositor_state: CompositorState,
        shm_state: ShmState,
        last_buffer: Option<ServerWlBuffer>,
    }

    impl BufferHandler for ShmTestServer {
        fn buffer_destroyed(&mut self, _: &ServerWlBuffer) {}
    }

    impl ShmHandler for ShmTestServer {
        fn shm_state(&self) -> &ShmState {
            &self.shm_state
        }
    }

    impl CompositorHandler for ShmTestServer {
        fn compositor_state(&mut self) -> &mut CompositorState {
            &mut self.compositor_state
        }

        fn client_compositor_state<'a>(&self, client: &'a Client) -> &'a CompositorClientState {
            &client
                .get_data::<TestClientData>()
                .unwrap()
                .compositor_state
        }

        fn commit(&mut self, surface: &ServerWlSurface) {
            compositor::with_states(surface, |states| {
                let mut attrs = states.cached_state.get::<SurfaceAttributes>();
                if let Some(BufferAssignment::NewBuffer(buf)) = &attrs.current().buffer {
                    self.last_buffer = Some(buf.clone());
                }
            });
        }
    }

    smithay::delegate_dispatch2!(ShmTestServer);

    #[derive(Default)]
    struct ShmTestClient {
        compositor: Option<ClientWlCompositor>,
        shm: Option<ClientWlShm>,
    }

    impl Dispatch<wl_registry::WlRegistry, ()> for ShmTestClient {
        fn event(
            state: &mut Self,
            registry: &wl_registry::WlRegistry,
            event: wl_registry::Event,
            _: &(),
            _: &Connection,
            qh: &QueueHandle<Self>,
        ) {
            if let wl_registry::Event::Global {
                name,
                interface,
                version,
            } = event
            {
                match interface.as_str() {
                    "wl_compositor" => {
                        state.compositor = Some(registry.bind(name, version.min(6), qh, ()));
                    },
                    "wl_shm" => {
                        state.shm = Some(registry.bind(name, version.min(1), qh, ()));
                    },
                    _ => {},
                }
            }
        }
    }

    macro_rules! noop_dispatch {
        ($ty:ty) => {
            impl Dispatch<$ty, ()> for ShmTestClient {
                fn event(
                    _: &mut Self,
                    _: &$ty,
                    _: <$ty as smithay_client_toolkit::reexports::client::Proxy>::Event,
                    _: &(),
                    _: &Connection,
                    _: &QueueHandle<Self>,
                ) {
                }
            }
        };
    }

    noop_dispatch!(ClientWlCompositor);
    noop_dispatch!(ClientWlShm);
    noop_dispatch!(ClientWlShmPool);
    noop_dispatch!(ClientWlBuffer);
    noop_dispatch!(ClientWlSurface);

    struct ShmTestHarness {
        display: Display<ShmTestServer>,
        server: ShmTestServer,
        conn: Connection,
        queue: EventQueue<ShmTestClient>,
        qh: QueueHandle<ShmTestClient>,
        client: ShmTestClient,
        surface: Option<ClientWlSurface>,
    }

    struct TestShmBuffer {
        fd: OwnedFd,
        _pool: ClientWlShmPool,
        _client_buf: ClientWlBuffer,
        server_buf: ServerWlBuffer,
    }

    fn create_memfd(bytes: &[u8]) -> OwnedFd {
        let name = CString::new("wprs_sigbus_test").unwrap();
        // SAFETY: Valid NUL-terminated C string and `MFD_CLOEXEC`.
        let raw_fd = unsafe { nix::libc::memfd_create(name.as_ptr(), nix::libc::MFD_CLOEXEC) };
        assert!(raw_fd >= 0, "memfd_create failed");
        // SAFETY: `raw_fd` is a newly created owned fd.
        let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
        let mut file = std::fs::File::from(fd);
        file.write_all(bytes).unwrap();
        OwnedFd::from(file)
    }

    fn truncate_fd(fd: &OwnedFd, new_len: i64) {
        // SAFETY: `fd` is a valid writable `memfd` descriptor.
        let rc = unsafe { nix::libc::ftruncate(fd.as_raw_fd(), new_len) };
        assert_eq!(
            rc,
            0,
            "ftruncate failed: {}",
            std::io::Error::last_os_error()
        );
    }

    impl ShmTestHarness {
        fn new() -> Self {
            let display = Display::<ShmTestServer>::new().unwrap();
            let dh = display.handle();
            let server = ShmTestServer {
                compositor_state: CompositorState::new::<ShmTestServer>(&dh),
                shm_state: ShmState::new::<ShmTestServer>(&dh, Vec::new()),
                last_buffer: None,
            };
            let (s_sock, c_sock) = UnixStream::pair().unwrap();
            display
                .handle()
                .insert_client(
                    s_sock,
                    Arc::new(TestClientData {
                        compositor_state: CompositorClientState::default(),
                    }),
                )
                .unwrap();
            let conn = Connection::from_socket(c_sock).unwrap();
            let queue = conn.new_event_queue::<ShmTestClient>();
            let qh = queue.handle();
            let _reg = conn.display().get_registry(&qh, ());
            let mut h = Self {
                display,
                server,
                conn,
                queue,
                qh,
                client: ShmTestClient::default(),
                surface: None,
            };
            h.pump();
            h.surface = Some(
                h.client
                    .compositor
                    .as_ref()
                    .unwrap()
                    .create_surface(&h.qh, ()),
            );
            h.pump();
            h
        }

        fn pump(&mut self) {
            for _ in 0..4 {
                let _ = self.conn.flush();
                let _ = self.display.dispatch_clients(&mut self.server);
                let _ = self.display.flush_clients();
                if let Some(guard) = self.conn.prepare_read() {
                    let _ = guard.read();
                }
                let _ = self.queue.dispatch_pending(&mut self.client);
            }
        }

        fn make_buffer(&mut self, width: i32, height: i32, bytes: &[u8]) -> TestShmBuffer {
            let fd = create_memfd(bytes);
            let shm = self.client.shm.as_ref().unwrap();
            let pool = shm.create_pool(fd.as_fd(), bytes.len() as i32, &self.qh, ());
            let cbuf = pool.create_buffer(
                0,
                width,
                height,
                width * 4,
                client_wl_shm::Format::Xrgb8888,
                &self.qh,
                (),
            );
            self.server.last_buffer = None;
            let surf = self.surface.as_ref().unwrap();
            surf.attach(Some(&cbuf), 0, 0);
            surf.commit();
            self.pump();
            let sbuf = self.server.last_buffer.take().expect("server WlBuffer");
            TestShmBuffer {
                fd,
                _pool: pool,
                _client_buf: cbuf,
                server_buf: sbuf,
            }
        }

        fn make_two_buffers_in_shared_pool(
            &mut self,
            width: i32,
            height: i32,
            bytes: &[u8],
        ) -> (OwnedFd, ClientWlShmPool, ServerWlBuffer, ServerWlBuffer) {
            let fd = create_memfd(bytes);
            let shm = self.client.shm.as_ref().unwrap();
            let pool = shm.create_pool(fd.as_fd(), bytes.len() as i32, &self.qh, ());
            let half = (bytes.len() / 2) as i32;
            let cbuf1 = pool.create_buffer(
                0,
                width,
                height,
                width * 4,
                client_wl_shm::Format::Xrgb8888,
                &self.qh,
                (),
            );
            let cbuf2 = pool.create_buffer(
                half,
                width,
                height,
                width * 4,
                client_wl_shm::Format::Xrgb8888,
                &self.qh,
                (),
            );
            self.server.last_buffer = None;
            {
                let surf = self.surface.as_ref().unwrap();
                surf.attach(Some(&cbuf1), 0, 0);
                surf.commit();
            }
            self.pump();
            let sbuf1 = self.server.last_buffer.take().expect("server WlBuffer 1");
            self.server.last_buffer = None;
            {
                let surf = self.surface.as_ref().unwrap();
                surf.attach(Some(&cbuf2), 0, 0);
                surf.commit();
            }
            self.pump();
            let sbuf2 = self.server.last_buffer.take().expect("server WlBuffer 2");
            (fd, pool, sbuf1, sbuf2)
        }

        fn protocol_error_code(&mut self) -> Option<u32> {
            self.pump();
            self.conn.protocol_error().map(|e| e.code)
        }
    }

    #[test]
    fn test_with_buffer_contents_sigbus_main_thread_posts_invalid_fd() {
        let mut h = ShmTestHarness::new();
        let buf = h.make_buffer(128, 128, &vec![0x5Au8; 128 * 128 * 4]);
        truncate_fd(&buf.fd, 4096);

        let res = with_buffer_contents(&buf.server_buf, |data, _| {
            let mut sum = 0u64;
            let base = data.ptr();
            for off in (0..data.len()).step_by(4096) {
                // SAFETY: `off < data.len()` within guarded pool mapping.
                sum += u64::from(unsafe { std::ptr::read_volatile(base.add(off)) });
            }
            sum
        });
        assert!(matches!(res, Err(BufferAccessError::BadMap)));
        assert_eq!(
            h.protocol_error_code(),
            Some(wl_shm::Error::InvalidFd as u32)
        );
    }

    #[test]
    fn test_with_buffer_contents_sigbus_worker_pool_full_and_incremental() {
        let width = 1024usize;
        let height = 1024usize;
        let byte_len = width * height * 4;
        let meta = BufferMetadata {
            width: width as i32,
            height: height as i32,
            stride: (width * 4) as i32,
            format: BufferFormat::Xrgb8888,
        };
        let pixels: Vec<u8> = (0..byte_len).map(|i| ((i * 31) ^ (i >> 7)) as u8).collect();
        let mut comp = ShardingCompressor::new(NonZeroUsize::new(16).unwrap(), 1).unwrap();

        // 1. Full streaming encode across 16 workers on a truncated pool.
        {
            let mut h = ShmTestHarness::new();
            let buf = h.make_buffer(width as i32, height as i32, &pixels);
            truncate_fd(&buf.fd, 4096);

            let mut shadow = filtering::ShadowBuffer::new();
            let res = with_buffer_contents(&buf.server_buf, |data, _| {
                let mut stream = None;
                filtering::filter_and_compress_full_streaming(
                    data,
                    ClientId(1),
                    WlSurfaceId(1),
                    meta,
                    CompressionMode::Lossless,
                    Some(&mut shadow),
                    None,
                    &mut comp,
                    |s| stream = Some(s),
                );
                stream.is_some()
            });
            assert!(matches!(res, Err(BufferAccessError::BadMap)));
            assert_eq!(
                h.protocol_error_code(),
                Some(wl_shm::Error::InvalidFd as u32)
            );
        }

        // 2. Incremental streaming encode across 16 workers on a pool
        //    truncated after seeding `ShadowBuffer`.
        {
            let mut h = ShmTestHarness::new();
            let buf = h.make_buffer(width as i32, height as i32, &pixels);
            let mut shadow = filtering::ShadowBuffer::new();
            with_buffer_contents(&buf.server_buf, |data, _| {
                filtering::filter_and_compress_full_streaming(
                    data,
                    ClientId(1),
                    WlSurfaceId(2),
                    meta,
                    CompressionMode::Lossless,
                    Some(&mut shadow),
                    None,
                    &mut comp,
                    drop,
                );
            })
            .unwrap();

            truncate_fd(&buf.fd, 4096);
            let res = with_buffer_contents(&buf.server_buf, |data, _| {
                filtering::filter_and_compress_incremental_streaming_with_hints(
                    data,
                    ClientId(1),
                    WlSurfaceId(2),
                    meta,
                    CompressionMode::Lossless,
                    None,
                    &mut shadow,
                    None,
                    &mut comp,
                    filtering::FrameHints::default(),
                    drop,
                )
            });
            assert!(matches!(res, Err(BufferAccessError::BadMap)));
            assert_eq!(
                h.protocol_error_code(),
                Some(wl_shm::Error::InvalidFd as u32)
            );
        }

        // 3. Synchronized 8-thread simultaneous fault burst on one pool.
        {
            let mut h = ShmTestHarness::new();
            let buf = h.make_buffer(width as i32, height as i32, &pixels);
            truncate_fd(&buf.fd, 4096);
            let res = with_buffer_contents(&buf.server_buf, |data, _| {
                let barrier = Barrier::new(8);
                std::thread::scope(|s| {
                    for t in 0..8usize {
                        let barrier = &barrier;
                        s.spawn(move || {
                            barrier.wait();
                            let base = data.ptr();
                            let mut acc = 0u64;
                            for page in 1..64usize {
                                let off = (t * 64 + page) * 4096;
                                // SAFETY: `off < data.len()` inside guarded pool.
                                acc += u64::from(unsafe { std::ptr::read_volatile(base.add(off)) });
                            }
                            acc
                        });
                    }
                });
            });
            assert!(matches!(res, Err(BufferAccessError::BadMap)));
            assert_eq!(
                h.protocol_error_code(),
                Some(wl_shm::Error::InvalidFd as u32)
            );
        }
    }

    #[test]
    fn test_with_buffer_contents_sigbus_concurrent_isolated_and_shared_pools() {
        // 1. Isolated pools: 2 valid threads + 2 truncated threads overlap
        //    in `ACTIVE_POOLS` with zero cross-talk.
        let mut h1 = ShmTestHarness::new();
        let mut h2 = ShmTestHarness::new();
        let mut h3 = ShmTestHarness::new();
        let mut h4 = ShmTestHarness::new();

        let valid_a: Vec<u8> = (0..65536).map(|i| ((i * 13) & 0xFF) as u8).collect();
        let valid_b: Vec<u8> = (0..65536).map(|i| ((i * 29 + 7) & 0xFF) as u8).collect();
        let exp_a: u64 = valid_a.iter().map(|&b| u64::from(b)).sum();
        let exp_b: u64 = valid_b.iter().map(|&b| u64::from(b)).sum();

        let b1 = h1.make_buffer(128, 128, &valid_a);
        let b2 = h2.make_buffer(128, 128, &valid_b);
        let b3 = h3.make_buffer(128, 128, &vec![0xCCu8; 65536]);
        let b4 = h4.make_buffer(128, 128, &vec![0xDDu8; 65536]);
        truncate_fd(&b3.fd, 4096);
        truncate_fd(&b4.fd, 4096);

        let enter_barrier = Barrier::new(4);
        let done_barrier = Barrier::new(4);
        let run = |sbuf: &ServerWlBuffer| {
            with_buffer_contents(sbuf, |data, _| {
                enter_barrier.wait();
                let mut sum = 0u64;
                let base = data.ptr();
                for i in 0..data.len() {
                    // SAFETY: `i < data.len()` inside guarded pool.
                    sum += u64::from(unsafe { std::ptr::read_volatile(base.add(i)) });
                }
                done_barrier.wait();
                sum
            })
        };
        let (r1, r2, r3, r4) = std::thread::scope(|s| {
            let t1 = s.spawn(|| run(&b1.server_buf));
            let t2 = s.spawn(|| run(&b2.server_buf));
            let t3 = s.spawn(|| run(&b3.server_buf));
            let t4 = s.spawn(|| run(&b4.server_buf));
            (
                t1.join().unwrap(),
                t2.join().unwrap(),
                t3.join().unwrap(),
                t4.join().unwrap(),
            )
        });

        assert_eq!(r1.unwrap(), exp_a);
        assert_eq!(r2.unwrap(), exp_b);
        assert!(matches!(r3, Err(BufferAccessError::BadMap)));
        assert!(matches!(r4, Err(BufferAccessError::BadMap)));
        assert_eq!(h1.protocol_error_code(), None);
        assert_eq!(h2.protocol_error_code(), None);
        assert_eq!(
            h3.protocol_error_code(),
            Some(wl_shm::Error::InvalidFd as u32)
        );
        assert_eq!(
            h4.protocol_error_code(),
            Some(wl_shm::Error::InvalidFd as u32)
        );

        // 2. Shared pool: two concurrent readers on two buffers from the
        //    SAME `wl_shm_pool`. Thread 1 faults and nullifies the VMA;
        //    Thread 2 must ALSO receive `BadMap` instead of silent zeros.
        let mut hs = ShmTestHarness::new();
        let (fd, _pool, sbuf1, sbuf2) =
            hs.make_two_buffers_in_shared_pool(128, 128, &vec![0x77u8; 65536 * 2]);
        truncate_fd(&fd, 4096);

        let both_entered = Barrier::new(2);
        let after_fault = Barrier::new(2);
        let (rs1, rs2) = std::thread::scope(|s| {
            let t1 = s.spawn(|| {
                with_buffer_contents(&sbuf1, |data, _| {
                    both_entered.wait();
                    // Trigger SIGBUS past EOF (4096..65536).
                    // SAFETY: `8192 < data.len()` inside guarded pool.
                    let b = unsafe { std::ptr::read_volatile(data.ptr().add(8192)) };
                    after_fault.wait();
                    b
                })
            });
            let t2 = s.spawn(|| {
                with_buffer_contents(&sbuf2, |data, _| {
                    both_entered.wait();
                    // Wait until thread 1 already nullified the shared VMA
                    // so thread 2 reads zeros without faulting itself.
                    after_fault.wait();
                    // SAFETY: `0 < data.len()` inside guarded pool.
                    unsafe { std::ptr::read_volatile(data.ptr()) }
                })
            });
            (t1.join().unwrap(), t2.join().unwrap())
        });
        assert!(matches!(rs1, Err(BufferAccessError::BadMap)));
        assert!(matches!(rs2, Err(BufferAccessError::BadMap)));
    }

    #[test]
    fn test_with_buffer_contents_chains_to_smithay_direct_sigbus() {
        let mut h = ShmTestHarness::new();
        // Ensure our handler is installed over Smithay's first.
        let valid = h.make_buffer(64, 64, &vec![0x11u8; 64 * 64 * 4]);
        assert_eq!(
            with_buffer_contents(&valid.server_buf, |d, _| d.len()).unwrap(),
            64 * 64 * 4
        );

        // Now call Smithay's `shm::with_buffer_contents` directly (no slot
        // in `ACTIVE_POOLS`) on a truncated buffer and confirm our handler
        // chains cleanly to Smithay's handler.
        let trunc = h.make_buffer(128, 128, &vec![0x22u8; 128 * 128 * 4]);
        truncate_fd(&trunc.fd, 4096);
        let res = shm::with_buffer_contents(&trunc.server_buf, |ptr, len, _| {
            assert!(len >= 8192);
            // SAFETY: `8192 < len` inside Smithay's `SIGBUS_GUARD`.
            let byte = unsafe { std::ptr::read_volatile(ptr.add(8192)) };
            // TODO: Remove once upstream Smithay makes `SIGBUS_GUARD` atomic or
            // inserts a compiler barrier around its thread-local `Cell` fault
            // bit. When `LocalKey::with` inlines under `--release`, LLVM can
            // otherwise forward `false` across the faulting volatile load and
            // eliminate the `BadMap` branch.
            std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
            byte
        });
        assert!(matches!(res, Err(BufferAccessError::BadMap)));
        assert_eq!(
            h.protocol_error_code(),
            Some(wl_shm::Error::InvalidFd as u32)
        );
    }

    #[test]
    fn test_with_buffer_contents_panic_releases_guard_slot() {
        // 1. End-to-end `with_buffer_contents` unwind on worker threads
        //    (runs first so Smithay installs its `SIGBUS` handler before
        //    ours, and each thread starts with a clean Smithay TLS guard).
        let mut h = ShmTestHarness::new();
        let buf = h.make_buffer(32, 32, &vec![0x33u8; 32 * 32 * 4]);
        for _ in 0..4 {
            let sbuf = buf.server_buf.clone();
            let join = std::thread::spawn(move || {
                let _ = with_buffer_contents(&sbuf, |_, _| {
                    panic!("simulated panic inside with_buffer_contents");
                });
            })
            .join();
            assert!(join.is_err());
        }

        // 2. Direct `PoolGuard` unwinds across > `MAX_ACTIVE_POOLS` (64)
        //    iterations prove `Drop` always reclaims slots cleanly.
        for i in 0..80usize {
            let res = std::panic::catch_unwind(|| {
                let _guard = sigbus_guard::PoolGuard::enter(0x10000 + i * 0x1000, 4096);
                panic!("simulated panic holding PoolGuard");
            });
            assert!(res.is_err());
        }
        assert_eq!(
            with_buffer_contents(&buf.server_buf, |d, _| d.len()).unwrap(),
            32 * 32 * 4
        );
    }
}

#[test]
fn test_build_axis_frame() {
    // `wl_pointer` v8+ vertical wheel scroll (`value120 = 120`, `discrete = 0`).
    let wheel_frame = build_axis_frame(
        InputTime::from_millis(42),
        AxisScroll::default(),
        SctkAxisScroll {
            absolute: 15.0,
            discrete: 0,
            value120: 120,
            relative_direction: Some(SctkAxisRelativeDirection::Inverted),
            stop: false,
        }
        .into(),
        Some(AxisSource::Wheel),
    );
    assert_eq!(wheel_frame.time, InputTime::from_millis(42));
    assert_eq!(wheel_frame.source, Some(SmithayAxisSource::Wheel));
    assert_eq!(wheel_frame.axis, (0.0, 15.0));
    assert_eq!(wheel_frame.v120, Some((0, 120)));
    assert_eq!(
        wheel_frame.relative_direction,
        (
            SmithayAxisRelativeDirection::Identical,
            SmithayAxisRelativeDirection::Inverted,
        )
    );
    assert_eq!(wheel_frame.stop, (false, false));

    // High-resolution two-axis scroll combined with legacy v5-v7 `discrete`.
    let mixed_frame = build_axis_frame(
        InputTime::from_millis(99),
        SctkAxisScroll {
            absolute: -7.5,
            discrete: 0,
            value120: -60,
            relative_direction: None,
            stop: false,
        }
        .into(),
        SctkAxisScroll {
            absolute: -30.0,
            discrete: -2,
            value120: 0,
            relative_direction: None,
            stop: false,
        }
        .into(),
        Some(AxisSource::WheelTilt),
    );
    assert_eq!(mixed_frame.source, Some(SmithayAxisSource::WheelTilt));
    assert_eq!(mixed_frame.axis, (-7.5, -30.0));
    assert_eq!(mixed_frame.v120, Some((-60, -240)));

    // Continuous touchpad scroll leaves `v120 == None`.
    let touchpad_frame = build_axis_frame(
        InputTime::from_millis(123),
        AxisScroll {
            absolute: 3.5,
            v120: 0,
            relative_direction: AxisRelativeDirection::Inverted,
            stop: false,
        },
        AxisScroll {
            absolute: -4.25,
            v120: 0,
            relative_direction: AxisRelativeDirection::Inverted,
            stop: false,
        },
        Some(AxisSource::Finger),
    );
    assert_eq!(touchpad_frame.source, Some(SmithayAxisSource::Finger));
    assert_eq!(touchpad_frame.axis, (3.5, -4.25));
    assert_eq!(touchpad_frame.v120, None);
    assert_eq!(
        touchpad_frame.relative_direction,
        (
            SmithayAxisRelativeDirection::Inverted,
            SmithayAxisRelativeDirection::Inverted,
        )
    );
    assert_eq!(touchpad_frame.stop, (false, false));

    // `source: None` with asymmetric `stop` flags and zero deltas.
    let stop_h = build_axis_frame(
        InputTime::from_millis(456),
        AxisScroll {
            stop: true,
            ..AxisScroll::default()
        },
        AxisScroll::default(),
        None,
    );
    assert_eq!(stop_h.time, InputTime::from_millis(456));
    assert_eq!(stop_h.source, None);
    assert_eq!(stop_h.axis, (0.0, 0.0));
    assert_eq!(stop_h.v120, None);
    assert_eq!(stop_h.stop, (true, false));

    let stop_v = build_axis_frame(
        InputTime::from_millis(789),
        AxisScroll::default(),
        AxisScroll {
            stop: true,
            ..AxisScroll::default()
        },
        Some(AxisSource::Continuous),
    );
    assert_eq!(stop_v.time, InputTime::from_millis(789));
    assert_eq!(stop_v.source, Some(SmithayAxisSource::Continuous));
    assert_eq!(stop_v.axis, (0.0, 0.0));
    assert_eq!(stop_v.v120, None);
    assert_eq!(stop_v.stop, (false, true));
}

#[test]
fn test_update_output_logical_position_and_fractional_scale() {
    use smithay::output::PhysicalProperties;
    use smithay::output::Subpixel;

    use crate::serialization::wayland::Mode as SerMode;
    use crate::serialization::wayland::Subpixel as SerSubpixel;
    use crate::serialization::wayland::Transform as SerTransform;

    let make_info = |dimensions: (i32, i32),
                     scale_factor: i32,
                     transform: SerTransform,
                     location: (i32, i32),
                     logical_position: Option<(i32, i32)>,
                     logical_size: Option<(i32, i32)>,
                     preferred: bool| OutputInfo {
        id: 1,
        model: "TestModel".to_string(),
        make: "TestMake".to_string(),
        location: location.into(),
        physical_size: (600, 340).into(),
        subpixel: SerSubpixel::None,
        transform,
        scale_factor,
        mode: SerMode {
            dimensions: dimensions.into(),
            refresh_rate: 60000,
            current: true,
            preferred,
        },
        logical_position: logical_position.map(Into::into),
        logical_size: logical_size.map(Into::into),
        name: Some("DP-1".to_string()),
        description: None,
    };

    let mut output = Output::new(
        "1_DP-1".to_string(),
        PhysicalProperties {
            size: (600, 340).into(),
            subpixel: Subpixel::None,
            make: "TestMake".to_string(),
            model: "TestModel".to_string(),
            serial_number: String::new(),
        },
    );

    // Sway reports `wl_output.location = (0, 0)` while placing the monitor
    // via `zxdg_output_v1.logical_position` and fractional `logical_size`.
    update_output(
        &mut output,
        make_info(
            (3840, 2160),
            2,
            SerTransform::Normal,
            (0, 0),
            Some((1920, 0)),
            Some((2560, 1440)),
            true,
        ),
    );
    assert_eq!(output.current_location(), Point::from((1920, 0)));
    assert_eq!(output.current_scale().integer_scale(), 2);
    assert_eq!(
        output
            .current_mode()
            .unwrap()
            .size
            .to_f64()
            .to_logical(output.current_scale().fractional_scale())
            .to_i32_round(),
        Size::from((2560, 1440))
    );
    assert_eq!(output.preferred_mode(), output.current_mode());

    // Non-dyadic fractional scaling and 90-degree rotation must both
    // reproduce exact host `logical_size` under Smithay's rounding formula.
    for (mode_size, scale_factor, transform, logical_size) in [
        ((1920, 1080), 2, SerTransform::Normal, (1097, 617)),
        ((1366, 768), 2, SerTransform::Normal, (1093, 614)),
        ((3440, 1440), 2, SerTransform::Normal, (2752, 1152)),
        ((1920, 1080), 2, SerTransform::_90, (720, 1280)),
        ((3840, 2160), 2, SerTransform::_270, (1080, 1920)),
    ] {
        update_output(
            &mut output,
            make_info(
                mode_size,
                scale_factor,
                transform,
                (0, 0),
                Some((100, 200)),
                Some(logical_size),
                true,
            ),
        );
        let smithay_transform: Transform = transform.into();
        let advertised_logical = smithay_transform.transform_size(
            output
                .current_mode()
                .unwrap()
                .size
                .to_f64()
                .to_logical(output.current_scale().fractional_scale())
                .to_i32_round(),
        );
        assert_eq!(
            advertised_logical,
            Size::from(logical_size),
            "{mode_size:?} {transform:?} -> {logical_size:?}"
        );
        assert_eq!(output.current_scale().integer_scale(), scale_factor);
    }

    // Without `zxdg_output_v1` metadata, fall back to `wl_output` location
    // and integer scale.
    update_output(
        &mut output,
        make_info(
            (1920, 1080),
            1,
            SerTransform::Normal,
            (1920, 1080),
            None,
            None,
            true,
        ),
    );
    assert_eq!(output.current_location(), Point::from((1920, 1080)));
    assert_eq!(output.current_scale().integer_scale(), 1);
    assert!((output.current_scale().fractional_scale() - 1.0).abs() < f64::EPSILON);
    assert_eq!(output.modes().len(), 1);
}

#[test]
fn test_surface_translation_hint_to_buffer_scale_transforms_and_viewport() {
    // 1. Scale 2x, Normal transform.
    let h2 = surface_translation_hint_to_buffer(
        Some((150.0, 200.0)),
        (-32.0, -24.0),
        2,
        Transform::Normal,
        None,
        (1600, 1200),
    )
    .unwrap();
    assert_eq!(h2.focus_px, Some((300, 400)));
    assert_eq!(h2.delta_px, Some((-64, -48)));

    // 2. Viewport fractional scale + source crop (`560x360` -> `600x400`).
    let vp = viewport(
        Some(geometry::Rectangle::new(20.0, 20.0, 560.0, 360.0)),
        Some((600, 400)),
    );
    let hvp = surface_translation_hint_to_buffer(
        Some((300.0, 200.0)),
        (-60.0, 40.0),
        1,
        Transform::Normal,
        Some(&vp),
        (1200, 800),
    )
    .unwrap();
    assert_eq!(hvp.focus_px, Some((300, 200)));
    assert_eq!(hvp.delta_px, Some((-56, 36)));

    // 3. All 8 transforms keep focus in-bounds and map oriented delta identically
    //    to `transform.invert()`.
    let all_transforms = [
        (Transform::Normal, (-40, 20)),
        (Transform::_90, (20, 40)),
        (Transform::_180, (40, -20)),
        (Transform::_270, (-20, -40)),
        (Transform::Flipped, (40, 20)),
        (Transform::Flipped90, (20, -40)),
        (Transform::Flipped180, (-40, -20)),
        (Transform::Flipped270, (-20, 40)),
    ];
    for (transform, expected_delta) in all_transforms {
        let h = surface_translation_hint_to_buffer(
            Some((100.0, 80.0)),
            (-40.0, 20.0),
            1,
            transform,
            None,
            (1200, 800),
        )
        .unwrap();
        assert_eq!(h.delta_px, Some(expected_delta), "{transform:?}");
        let (fx, fy) = h.focus_px.unwrap();
        assert!(fx < 1200 && fy < 800, "{transform:?} focus=({fx},{fy})");
    }

    // 4. Zero delta, invalid buffer size, and non-finite inputs safely return None.
    assert_eq!(
        surface_translation_hint_to_buffer(
            Some((10.0, 10.0)),
            (0.0, 0.0),
            1,
            Transform::Normal,
            None,
            (640, 480),
        ),
        None
    );
    assert_eq!(
        surface_translation_hint_to_buffer(
            Some((10.0, 10.0)),
            (f64::NAN, 10.0),
            1,
            Transform::Normal,
            None,
            (640, 480),
        ),
        None
    );
    assert_eq!(
        surface_translation_hint_to_buffer(
            Some((10.0, 10.0)),
            (10.0, 0.0),
            1,
            Transform::Normal,
            None,
            (0, 480),
        ),
        None
    );
    let h_nan_focus = surface_translation_hint_to_buffer(
        Some((f64::INFINITY, 10.0)),
        (-12.0, 0.0),
        1,
        Transform::Normal,
        None,
        (640, 480),
    )
    .unwrap();
    assert_eq!(h_nan_focus.focus_px, None);
    assert_eq!(h_nan_focus.delta_px, Some((-12, 0)));
}
