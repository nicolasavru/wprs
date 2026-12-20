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

use std::os::unix::net::UnixStream;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicUsize;
use std::thread;

#[cfg(target_os = "linux")]
use nix::sys::stat::fstat;
use smithay_client_toolkit::delegate_dispatch2;
use smithay_client_toolkit::delegate_registry;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::EventQueue;
use smithay_client_toolkit::reexports::client::delegate_noop;
use smithay_client_toolkit::reexports::client::globals::registry_queue_init;
use smithay_client_toolkit::reexports::client::protocol::wl_compositor::WlCompositor;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface;
use smithay_client_toolkit::registry::ProvidesRegistryState;
use smithay_client_toolkit::registry::RegistryState;
use smithay_client_toolkit::registry_handlers;
use smithay_client_toolkit::shm::Shm;
use smithay_client_toolkit::shm::ShmHandler;
use wayland_server::Client as ServerClient;
use wayland_server::DataInit;
use wayland_server::Dispatch as ServerDispatch;
use wayland_server::Display;
use wayland_server::DisplayHandle;
use wayland_server::GlobalDispatch;
use wayland_server::New;
use wayland_server::Resource;
use wayland_server::backend::ClientData;
use wayland_server::backend::ClientId as ServerClientId;
use wayland_server::backend::DisconnectReason;
use wayland_server::protocol::wl_buffer as srv_buffer;
use wayland_server::protocol::wl_buffer::WlBuffer as ServerWlBuffer;
use wayland_server::protocol::wl_compositor as srv_compositor;
use wayland_server::protocol::wl_compositor::WlCompositor as ServerWlCompositor;
use wayland_server::protocol::wl_shm as srv_shm;
use wayland_server::protocol::wl_shm::WlShm as ServerWlShm;
use wayland_server::protocol::wl_shm_pool as srv_pool;
use wayland_server::protocol::wl_shm_pool::WlShmPool as ServerWlShmPool;
use wayland_server::protocol::wl_surface as srv_surface;
use wayland_server::protocol::wl_surface::WlSurface as ServerWlSurface;

use super::*;

fn entry_ranges(fl: &FreeList) -> Vec<(usize, usize)> {
    fl.entries.iter().map(|e| (e.offset, e.len)).collect()
}

fn assert_freelist_invariants(fl: &FreeList, pool_len: usize) {
    assert_eq!(fl.pool_len, pool_len);
    for (i, e) in fl.entries.iter().enumerate() {
        assert!(
            e.len > 0,
            "zero-length freelist entry at {i}: {:?}",
            fl.entries
        );
        assert!(
            e.offset + e.len <= pool_len,
            "freelist entry out of pool bounds: {e:?} > {pool_len}"
        );
        if let Some((r_start, r_end)) = e.reclaimed {
            assert!(
                r_start < r_end,
                "invalid reclaimed range [{r_start}..{r_end}) in {e:?}"
            );
            assert_eq!(r_start % fl.page_size, 0, "unaligned r_start in {e:?}");
            assert_eq!(r_end % fl.page_size, 0, "unaligned r_end in {e:?}");
            let (p_start, p_end) = page_aligned_interior(e.offset, e.len, fl.page_size)
                .expect("reclaimed entry must have a page-aligned interior");
            assert!(
                p_start <= r_start && r_end <= p_end,
                "reclaimed [{r_start}..{r_end}) outside interior [{p_start}..{p_end}) in {e:?}"
            );
        }
        if e.last_freed_at.is_some() {
            assert!(
                e.is_reclaim_eligible(fl.page_size),
                "last_freed_at set on ineligible entry {e:?}"
            );
        }
        if i + 1 < fl.entries.len() {
            let next = fl.entries[i + 1];
            assert!(
                e.offset + e.len < next.offset,
                "unsorted or uncoalesced entries at {i}: {e:?} vs {next:?}"
            );
        }
    }
}

struct DummyClient;
impl ClientData for DummyClient {
    fn initialized(&self, _: ServerClientId) {}
    fn disconnected(&self, _: ServerClientId, _: DisconnectReason) {}
}

#[derive(Default)]
pub(crate) struct MockShmHost {
    pub(crate) resizes: Vec<i32>,
    pub(crate) created_offsets: Vec<i32>,
    pub(crate) buffers: Vec<ServerWlBuffer>,
    pub(crate) destroyed_ids: Vec<u32>,
    pub(crate) created_pools: usize,
}

impl GlobalDispatch<ServerWlShm, ()> for MockShmHost {
    fn bind(
        _: &mut Self,
        _: &DisplayHandle,
        _: &ServerClient,
        resource: New<ServerWlShm>,
        _: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        let shm = data_init.init(resource, ());
        shm.format(srv_shm::Format::Argb8888);
        shm.format(srv_shm::Format::Xrgb8888);
    }
}

impl ServerDispatch<ServerWlShm, ()> for MockShmHost {
    fn request(
        state: &mut Self,
        _: &ServerClient,
        _: &ServerWlShm,
        req: srv_shm::Request,
        _: &(),
        _: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let srv_shm::Request::CreatePool { id, .. } = req {
            state.created_pools += 1;
            data_init.init(id, ());
        }
    }
}

impl ServerDispatch<ServerWlShmPool, ()> for MockShmHost {
    fn request(
        state: &mut Self,
        _: &ServerClient,
        _: &ServerWlShmPool,
        req: srv_pool::Request,
        _: &(),
        _: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match req {
            srv_pool::Request::CreateBuffer { id, offset, .. } => {
                state.created_offsets.push(offset);
                state.buffers.push(data_init.init(id, ()));
            },
            srv_pool::Request::Resize { size } => {
                state.resizes.push(size);
            },
            _ => {},
        }
    }
}

impl ServerDispatch<ServerWlBuffer, ()> for MockShmHost {
    fn request(
        state: &mut Self,
        _: &ServerClient,
        res: &ServerWlBuffer,
        req: srv_buffer::Request,
        _: &(),
        _: &DisplayHandle,
        _: &mut DataInit<'_, Self>,
    ) {
        if matches!(req, srv_buffer::Request::Destroy) {
            state.destroyed_ids.push(res.id().protocol_id());
        }
    }
}

impl GlobalDispatch<ServerWlCompositor, ()> for MockShmHost {
    fn bind(
        _: &mut Self,
        _: &DisplayHandle,
        _: &ServerClient,
        resource: New<ServerWlCompositor>,
        _: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl ServerDispatch<ServerWlCompositor, ()> for MockShmHost {
    fn request(
        _: &mut Self,
        _: &ServerClient,
        _: &ServerWlCompositor,
        req: srv_compositor::Request,
        _: &(),
        _: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let srv_compositor::Request::CreateSurface { id } = req {
            data_init.init(id, ());
        }
    }
}

impl ServerDispatch<ServerWlSurface, ()> for MockShmHost {
    fn request(
        _: &mut Self,
        _: &ServerClient,
        _: &ServerWlSurface,
        _: srv_surface::Request,
        _: &(),
        _: &DisplayHandle,
        _: &mut DataInit<'_, Self>,
    ) {
    }
}

pub(crate) struct TestClient {
    registry_state: RegistryState,
    pub(crate) shm: Shm,
}

impl ShmHandler for TestClient {
    fn shm_state(&mut self) -> &mut Shm {
        &mut self.shm
    }
}

impl ProvidesRegistryState for TestClient {
    fn registry(&mut self) -> &mut RegistryState {
        &mut self.registry_state
    }
    registry_handlers!();
}

delegate_dispatch2!(TestClient);
delegate_registry!(TestClient);
delegate_noop!(TestClient: WlCompositor);
delegate_noop!(TestClient: WlSurface);

pub(crate) struct TestShmEnv {
    conn: Connection,
    display: Display<MockShmHost>,
    pub(crate) host: MockShmHost,
    queue: EventQueue<TestClient>,
    pub(crate) client: TestClient,
    pub(crate) surface: WlSurface,
}

impl TestShmEnv {
    pub(crate) fn new() -> Self {
        let mut display: Display<MockShmHost> = Display::new().unwrap();
        let mut dh = display.handle();
        dh.create_global::<MockShmHost, ServerWlShm, _>(1, ());
        dh.create_global::<MockShmHost, ServerWlCompositor, _>(4, ());

        let (server_sock, client_sock) = UnixStream::pair().unwrap();
        dh.insert_client(server_sock, Arc::new(DummyClient))
            .unwrap();
        let mut host = MockShmHost::default();

        let conn = Connection::from_socket(client_sock).unwrap();
        let done = Arc::new(AtomicBool::new(false));
        let done_bg = Arc::clone(&done);
        let bg = thread::spawn(move || {
            while !done_bg.load(Ordering::Acquire) {
                display.dispatch_clients(&mut host).unwrap();
                display.flush_clients().unwrap();
                thread::sleep(Duration::from_millis(1));
            }
            display.dispatch_clients(&mut host).unwrap();
            display.flush_clients().unwrap();
            (display, host)
        });
        let (globals, queue) = registry_queue_init::<TestClient>(&conn).unwrap();
        done.store(true, Ordering::Release);
        let (display, host) = bg.join().unwrap();

        let qh = queue.handle();
        let shm = Shm::bind(&globals, &qh).unwrap();
        let compositor: WlCompositor = globals.bind(&qh, 1..=4, ()).unwrap();
        let surface = compositor.create_surface(&qh, ());
        let client = TestClient {
            registry_state: RegistryState::new(&globals),
            shm,
        };
        Self {
            conn,
            display,
            host,
            queue,
            client,
            surface,
        }
    }

    pub(crate) fn sync(&mut self) {
        self.conn.flush().unwrap();
        self.display.dispatch_clients(&mut self.host).unwrap();
        self.display.flush_clients().unwrap();
        for _ in 0..4 {
            if let Some(guard) = self.conn.prepare_read() {
                let _ = guard.read();
            }
            self.queue.dispatch_pending(&mut self.client).unwrap();
            self.conn.flush().unwrap();
            self.display.dispatch_clients(&mut self.host).unwrap();
            self.display.flush_clients().unwrap();
        }
    }
}

#[test]
fn test_free_list_alignment_and_bounds() {
    assert_eq!(FreeList::align_slot_len(0), None);
    assert_eq!(FreeList::align_slot_len(1), Some(64));
    assert_eq!(FreeList::align_slot_len(63), Some(64));
    assert_eq!(FreeList::align_slot_len(64), Some(64));
    assert_eq!(FreeList::align_slot_len(65), Some(128));
    assert_eq!(
        FreeList::align_slot_len(3840 * 2160 * 4),
        Some(3840 * 2160 * 4)
    );
    assert_eq!(FreeList::align_slot_len(usize::MAX), None);
    assert_eq!(FreeList::align_slot_len(MAX_POOL_LEN), None); // rounds past i32::MAX
    assert_eq!(
        FreeList::align_slot_len(MAX_POOL_LEN & !(SLOT_ALIGN - 1)),
        Some(MAX_POOL_LEN & !(SLOT_ALIGN - 1))
    );
}

#[test]
fn test_page_aligned_interior_boundaries_and_overflow() {
    // 4 KiB pages.
    assert_eq!(page_aligned_interior(0, 0, 4096), None);
    assert_eq!(page_aligned_interior(0, 4032, 4096), None);
    assert_eq!(page_aligned_interior(0, 4096, 4096), Some((0, 4096)));
    assert_eq!(page_aligned_interior(64, 4096, 4096), None);
    assert_eq!(page_aligned_interior(64, 8192, 4096), Some((4096, 8192)));
    assert_eq!(
        page_aligned_interior(4096 - 64, 4096 + 128, 4096),
        Some((4096, 8192)),
    );
    assert_eq!(
        page_aligned_interior(4096, 4096 + 64, 4096),
        Some((4096, 8192)),
    );
    assert_eq!(
        page_aligned_interior(8192, 12288, 4096),
        Some((8192, 20480)),
    );

    // 16 KiB and 64 KiB pages (aarch64 / Apple Silicon).
    assert_eq!(page_aligned_interior(64, 16384, 16384), None);
    assert_eq!(
        page_aligned_interior(64, 32768, 16384),
        Some((16384, 32768)),
    );
    assert_eq!(page_aligned_interior(64, 65536, 65536), None);
    assert_eq!(
        page_aligned_interior(64, 131072, 65536),
        Some((65536, 131072)),
    );

    // Overflow safety.
    assert_eq!(page_aligned_interior(usize::MAX, 64, 4096), None);
    assert_eq!(page_aligned_interior(usize::MAX - 10, 100, 4096), None);
    assert_eq!(page_aligned_interior(4096, usize::MAX, 4096), None);
}

#[test]
fn test_free_list_coalescing_and_growth() {
    let t0 = Instant::now();
    let mut pool_len = 256usize;
    let mut fl = FreeList::new(pool_len);
    assert_freelist_invariants(&fl, pool_len);

    // Allocate 4 exact 64-byte slots -> freelist becomes empty (no 0-len entries).
    let o0 = fl.alloc_from_existing(64).unwrap();
    let o1 = fl.alloc_from_existing(64).unwrap();
    let o2 = fl.alloc_from_existing(64).unwrap();
    let o3 = fl.alloc_from_existing(64).unwrap();
    assert_eq!((o0, o1, o2, o3), (0, 64, 128, 192));
    assert_eq!(fl.live_slots, 4);
    assert!(fl.entries.is_empty());
    assert_eq!(fl.alloc_from_existing(64), None);

    // Free non-adjacent slots (0 and 2), then bridge with 1 (both-side merge),
    // then free 3 (left merge) -> coalesces back to one 256-byte region.
    assert!(fl.free(o0, 64, t0).is_none());
    assert!(fl.free(o2, 64, t0).is_none());
    assert_eq!(entry_ranges(&fl), vec![(0, 64), (128, 64)]);
    assert_eq!(fl.live_slots, 2);
    assert!(fl.last_all_freed_at.is_none());

    assert!(fl.free(o1, 64, t0).is_none());
    assert_eq!(entry_ranges(&fl), vec![(0, 192)]);
    assert!(fl.free(o3, 64, t0).is_none());
    assert_eq!(entry_ranges(&fl), vec![(0, 256)]);
    assert_eq!(fl.live_slots, 0);
    assert_eq!(fl.last_all_freed_at, Some(t0));
    assert_freelist_invariants(&fl, pool_len);

    // Right-only merge: alloc 0..128 and 128..192, leaving free [192..256); free 128..192.
    let a = fl.alloc_from_existing(128).unwrap();
    let b = fl.alloc_from_existing(64).unwrap();
    assert_eq!((a, b), (0, 128));
    assert!(fl.last_all_freed_at.is_none());
    assert!(fl.free(b, 64, t0).is_none());
    assert_eq!(entry_ranges(&fl), vec![(128, 128)]);
    assert_freelist_invariants(&fl, pool_len);

    // Tail reuse + doubling growth: requesting 192 bytes reuses tail [128..256),
    // doubling pool_len 256 -> 512, allocating at offset 128, leaving [320..512).
    let (rv, target, pop_tail) = fl.plan_growth(pool_len, 192).unwrap();
    assert_eq!((rv, target, pop_tail), (128, 512, true));
    // Simulating failed resize leaves `fl` completely unchanged!
    assert_eq!(entry_ranges(&fl), vec![(128, 128)]);
    pool_len = target;
    fl.commit_growth(rv, 192, pool_len, pop_tail);
    assert_eq!(entry_ranges(&fl), vec![(320, 192)]);
    assert_freelist_invariants(&fl, pool_len);

    // Allocation larger than 2x current pool grows to exact needed size.
    let (rv2, target2, pop_tail2) = fl.plan_growth(pool_len, 2048).unwrap();
    assert_eq!((rv2, target2, pop_tail2), (320, 2368, true));
    pool_len = target2;
    fl.commit_growth(rv2, 2048, pool_len, pop_tail2);
    assert!(fl.entries.is_empty());
    assert_freelist_invariants(&fl, pool_len);

    // Overflow past `i32::MAX` is rejected cleanly.
    assert_eq!(fl.plan_growth(MAX_POOL_LEN - 64, 128), None);
}

#[test]
fn test_free_list_reclaim_stamping_chunking_coalescing_and_rollover_schedule() {
    const MIB: usize = 1024 * 1024;
    let grace = DEFAULT_RECLAIM_GRACE_PERIOD;
    let t0 = Instant::now();

    // 1. Fresh pool starts fully marked as untouched/reclaimed -> no pending deadline.
    let mut fl = FreeList::new_with_page_size(16 * MIB, 4096, true);
    let wake_count = Arc::new(AtomicUsize::new(0));
    let wake_count_cb = Arc::clone(&wake_count);
    fl.reclaim_notifier = Some(Arc::new(move || {
        wake_count_cb.fetch_add(1, Ordering::Relaxed);
    }));
    assert_eq!(fl.entries[0].last_freed_at, None);
    assert_eq!(fl.entries[0].reclaimed, Some((0, 16 * MIB)));
    assert_eq!(fl.next_reclaim_deadline(grace), None);
    assert_freelist_invariants(&fl, 16 * MIB);

    // Allocate: 64 B prefix (forces unaligned start of big hole!), 12 MiB hole,
    // 64 B suffix (forces unaligned end of big hole!), plus 256 KiB small slot.
    let pfx = fl.alloc_from_existing(64).unwrap();
    let big = fl.alloc_from_existing(12 * MIB).unwrap();
    let sfx = fl.alloc_from_existing(64).unwrap();
    let small = fl.alloc_from_existing(256 * 1024).unwrap();
    assert_eq!((pfx, big, sfx), (0, 64, 64 + 12 * MIB));
    assert_eq!(fl.live_slots, 4);
    assert_freelist_invariants(&fl, 16 * MIB);

    // Freeing a small (< 1 MiB) slot adjacent to the untouched tail merges with
    // the untouched tail ([small..16 MiB) >= 1 MiB) and marks only the freed
    // front pages unreclaimed. First test an isolated small slot (< 1 MiB):
    // allocate the remaining tail so `small` is isolated.
    let tail_len = fl.entries[0].len;
    let tail = fl.alloc_from_existing(tail_len).unwrap();
    assert!(fl.entries.is_empty());

    let t1 = t0 + Duration::from_secs(1);
    assert!(fl.free(small, 256 * 1024, t1).is_none());
    assert_eq!(fl.entries.len(), 1);
    assert_eq!(fl.entries[0].last_freed_at, None);
    assert_eq!(fl.next_reclaim_deadline(grace), None);
    assert_freelist_invariants(&fl, 16 * MIB);

    // 2. Free the unaligned 12 MiB slot at `offset = 64`: must stamp `last_freed_at`,
    //    arm wakeup once, and punch strictly interior pages [4096..12 MiB) in 3 chunks.
    let t2 = t0 + Duration::from_secs(5);
    let notifier = fl
        .free(big, 12 * MIB, t2)
        .expect("freeing >= 1 MiB hole must arm reclaim wake");
    notifier();
    assert_eq!(wake_count.load(Ordering::Relaxed), 1);
    assert!(fl.reclaim_wake_armed);
    assert_eq!(fl.next_reclaim_deadline(grace), Some(t2 + grace));
    assert_freelist_invariants(&fl, 16 * MIB);

    // Before grace period elapses -> nothing planned.
    assert_eq!(
        fl.plan_reclaim_chunk(t2 + Duration::from_secs(59), grace, RECLAIM_CHUNK_BYTES),
        None,
    );

    // After grace period -> 3 chunks of <= 4 MiB strictly inside [4096 .. 12 MiB).
    let due = t2 + grace;
    let mut chunks = Vec::new();
    while let Some((start, end)) = fl.plan_reclaim_chunk(due, grace, RECLAIM_CHUNK_BYTES) {
        assert_eq!(start % 4096, 0);
        assert_eq!(end % 4096, 0);
        assert!(start >= 4096, "must never punch leading shared page 0");
        assert!(
            end <= 12 * MIB,
            "must never punch trailing shared page at 12 MiB"
        );
        assert!(end - start <= RECLAIM_CHUNK_BYTES);
        chunks.push((start, end));
        fl.record_reclaimed(start, end);
        assert_freelist_invariants(&fl, 16 * MIB);
    }
    assert_eq!(
        chunks,
        vec![
            (4096, 4096 + 4 * MIB),
            (4096 + 4 * MIB, 4096 + 8 * MIB),
            (4096 + 8 * MIB, 12 * MIB),
        ],
    );
    assert_eq!(fl.next_reclaim_deadline(grace), None);
    assert!(!fl.reclaim_wake_armed);

    // 3. Reclaim tail (merging with `small`), then test left+right merge keeping
    //    larger reclaimed span and punching backwards contiguously from `r_start`.
    let t3 = t0 + Duration::from_secs(100);
    let notifier = fl.free(tail, tail_len, t3).expect("tail merge wakes");
    notifier();
    assert_eq!(wake_count.load(Ordering::Relaxed), 2);
    // Reclaim the right side completely first.
    while let Some((s, e)) = fl.plan_reclaim_chunk(t3 + grace, grace, RECLAIM_CHUNK_BYTES) {
        fl.record_reclaimed(s, e);
    }
    assert_eq!(fl.next_reclaim_deadline(grace), None);

    // Now bridge left ([64..64+12 MiB), reclaimed ~12 MiB) and right
    // ([64+12 MiB+64..16 MiB), reclaimed ~3.75 MiB) by freeing `sfx` (64 B).
    let t4 = t0 + Duration::from_secs(200);
    let notifier = fl
        .free(sfx, 64, t4)
        .expect("bridging two reclaimed spans leaves unreclaimed right half");
    notifier();
    // Larger reclaimed span (left ~12 MiB) must be preserved!
    assert_eq!(fl.entries.len(), 1);
    assert_eq!(fl.entries[0].reclaimed, Some((4096, 12 * MIB)));
    // Free `pfx` (64 B) so page 0 becomes part of the interior -> backwards punch test!
    assert!(fl.free(pfx, 64, t4).is_none()); // already armed
    assert_eq!(fl.entries[0].offset, 0);
    assert_eq!(fl.entries[0].len, 16 * MIB);
    assert_eq!(fl.entries[0].reclaimed, Some((4096, 12 * MIB)));
    // First chunk must punch backwards from `r_start = 4096` -> [0..4096), coalescing
    // into (0, 12 MiB), then forward [12 MiB..16 MiB)!
    let c0 = fl
        .plan_reclaim_chunk(t4 + grace, grace, RECLAIM_CHUNK_BYTES)
        .unwrap();
    assert_eq!(c0, (0, 4096));
    fl.record_reclaimed(c0.0, c0.1);
    assert_eq!(fl.entries[0].reclaimed, Some((0, 12 * MIB)));
    let c1 = fl
        .plan_reclaim_chunk(t4 + grace, grace, RECLAIM_CHUNK_BYTES)
        .unwrap();
    assert_eq!(c1, (12 * MIB, 16 * MIB));
    fl.record_reclaimed(c1.0, c1.1);
    assert_eq!(fl.entries[0].reclaimed, Some((0, 16 * MIB)));
    assert_eq!(fl.entries[0].last_freed_at, None);
    assert_eq!(fl.live_slots, 0);
    assert_eq!(fl.last_all_freed_at, Some(t4));
    assert_freelist_invariants(&fl, 16 * MIB);

    // 4. Front-split allocation clips `reclaimed` and clears `last_freed_at` once
    //    the remainder is either fully reclaimed or < MIN_RECLAIM_HOLE_BYTES.
    let mut fl2 = FreeList::new_with_page_size(8 * MIB, 4096, true);
    let a = fl2.alloc_from_existing(4 * MIB).unwrap();
    fl2.free(a, 4 * MIB, t0);
    assert_eq!(fl2.entries[0].reclaimed, Some((4 * MIB, 8 * MIB)));
    assert_eq!(fl2.entries[0].last_freed_at, Some(t0));
    // Allocating the entire dirty front 4 MiB leaves [4 MiB..8 MiB) already reclaimed!
    let _b = fl2.alloc_from_existing(4 * MIB).unwrap();
    assert_eq!(fl2.entries[0].offset, 4 * MIB);
    assert_eq!(fl2.entries[0].reclaimed, Some((4 * MIB, 8 * MIB)));
    assert_eq!(fl2.entries[0].last_freed_at, None);
    assert_freelist_invariants(&fl2, 8 * MIB);

    // 5. Newly grown tail has `last_freed_at == None` and `reclaimed` set on fresh tail.
    let (rv, target, pop_tail) = fl2.plan_growth(8 * MIB, 6 * MIB).unwrap();
    assert_eq!((rv, target, pop_tail), (4 * MIB, 16 * MIB, true));
    fl2.commit_growth(rv, 6 * MIB, target, pop_tail);
    assert_eq!(fl2.entries.len(), 1);
    assert_eq!(fl2.entries[0].offset, 10 * MIB);
    assert_eq!(fl2.entries[0].len, 6 * MIB);
    assert_eq!(fl2.entries[0].last_freed_at, None);
    assert_eq!(fl2.entries[0].reclaimed, Some((10 * MIB, 16 * MIB)));
    assert_freelist_invariants(&fl2, 16 * MIB);

    // 6. Non-Linux rollover scheduling (`punch_hole_supported = false`).
    let mut fl_mac = FreeList::new_with_page_size(4 * MIB, 16384, false);
    let mac_wakes = Arc::new(AtomicUsize::new(0));
    let mac_wakes_cb = Arc::clone(&mac_wakes);
    fl_mac.reclaim_notifier = Some(Arc::new(move || {
        mac_wakes_cb.fetch_add(1, Ordering::Relaxed);
    }));
    let extra = fl_mac.alloc_from_existing(64).unwrap();
    let (rv, target, pop_tail) = fl_mac.plan_growth(4 * MIB, 20 * MIB).unwrap();
    fl_mac.commit_growth(rv, 20 * MIB, target, pop_tail);
    assert!(fl_mac.pool_len > ROLLOVER_POOL_THRESHOLD_BYTES);
    assert_eq!(fl_mac.live_slots, 2);
    // Freeing first slot while one remains live -> no rollover deadline, no wake.
    assert!(fl_mac.free(rv, 20 * MIB, t0).is_none());
    assert_eq!(fl_mac.live_slots, 1);
    assert_eq!(fl_mac.next_reclaim_deadline(grace), None);
    // Freeing last slot -> `live_slots == 0` -> wakes once and schedules rollover!
    let t_empty = t0 + Duration::from_secs(3);
    let notify = fl_mac
        .free(extra, 64, t_empty)
        .expect("empty oversized pool must arm rollover wake");
    notify();
    assert_eq!(mac_wakes.load(Ordering::Relaxed), 1);
    assert_eq!(fl_mac.next_reclaim_deadline(grace), Some(t_empty + grace));
    // Re-allocating clears `last_all_freed_at` and cancels rollover deadline.
    let _ = fl_mac.alloc_from_existing(64).unwrap();
    assert_eq!(fl_mac.next_reclaim_deadline(grace), None);
    assert_freelist_invariants(&fl_mac, target);
}

#[test]
fn test_disjoint_subranges_orderings_overlap_and_bounds() {
    let mut mem: Vec<u8> = (0u8..128).collect();

    // src < dst (with gap and adjacent)
    let (s, d) = disjoint_subranges(&mut mem, 0, 32, 64, 32).unwrap();
    assert_eq!(s.len(), 32);
    assert_eq!(d.len(), 32);
    d.copy_from_slice(s);
    assert_eq!(&mem[64..96], &mem[0..32]);

    let (s, d) = disjoint_subranges(&mut mem, 0, 64, 64, 64).unwrap();
    assert_eq!(s[0], 0);
    d[0] = 0xAA;
    assert_eq!(mem[64], 0xAA);

    // dst < src (with gap and adjacent)
    let (s, d) = disjoint_subranges(&mut mem, 96, 32, 0, 32).unwrap();
    d.copy_from_slice(s);
    assert_eq!(&mem[0..32], &mem[96..128]);

    let (s, d) = disjoint_subranges(&mut mem, 64, 64, 0, 64).unwrap();
    d[63] = s[0];
    assert_eq!(mem[63], 0xAA);

    // Overlapping / identical / out-of-bounds / overflow -> None
    assert!(disjoint_subranges(&mut mem, 0, 64, 32, 64).is_none());
    assert!(disjoint_subranges(&mut mem, 32, 64, 0, 64).is_none());
    assert!(disjoint_subranges(&mut mem, 16, 32, 16, 32).is_none());
    assert!(disjoint_subranges(&mut mem, 0, 129, 0, 0).is_none());
    assert!(disjoint_subranges(&mut mem, 0, 16, 100, 32).is_none());
    assert!(disjoint_subranges(&mut mem, usize::MAX, 16, 0, 16).is_none());
}

#[test]
fn test_buffer_data_atomic_lifecycle_and_concurrent_drop_release() {
    let free_list = Arc::new(Mutex::new(FreeList::new(256)));

    // 1. Inactive drop destroys immediately and frees slot.
    let off = free_list.lock().unwrap().alloc_from_existing(64).unwrap();
    let data = Arc::new(BufferData::new(Arc::downgrade(&free_list), off, 64));
    assert!(data.is_released());
    let mut destroyed = 0usize;
    data.handle_drop(|| destroyed += 1);
    assert_eq!(destroyed, 1);
    assert_eq!(entry_ranges(&free_list.lock().unwrap()), vec![(0, 256)]);
    drop(data); // BufferData::drop must NOT double-free DEAD slot.
    assert_eq!(entry_ranges(&free_list.lock().unwrap()), vec![(0, 256)]);

    // 2. Activate, double-activate error, release, spurious release, then drop.
    let off = free_list.lock().unwrap().alloc_from_existing(64).unwrap();
    let data = Arc::new(BufferData::new(Arc::downgrade(&free_list), off, 64));
    assert_eq!(data.activate(), Ok(()));
    assert!(!data.is_released());
    assert_eq!(data.activate(), Err(ActivateBufferError::AlreadyActive));
    let mut destroyed = 0usize;
    data.handle_release(|| destroyed += 1);
    assert_eq!(destroyed, 0);
    assert!(data.is_released());
    // Spurious second release on INACTIVE is a no-op.
    data.handle_release(|| destroyed += 1);
    assert_eq!(destroyed, 0);
    data.handle_drop(|| destroyed += 1);
    assert_eq!(destroyed, 1);
    drop(data);
    assert_eq!(entry_ranges(&free_list.lock().unwrap()), vec![(0, 256)]);

    // 3. Dropped while active -> deferred destroy + slot free on release.
    let off = free_list.lock().unwrap().alloc_from_existing(64).unwrap();
    let data = Arc::new(BufferData::new(Arc::downgrade(&free_list), off, 64));
    data.activate().unwrap();
    let mut destroyed = 0usize;
    data.handle_drop(|| destroyed += 1);
    assert_eq!(destroyed, 0);
    assert_eq!(entry_ranges(&free_list.lock().unwrap()), vec![(64, 192)]);
    data.handle_release(|| destroyed += 1);
    assert_eq!(destroyed, 1);
    assert_eq!(entry_ranges(&free_list.lock().unwrap()), vec![(0, 256)]);
    // Spurious release on DEAD is a no-op.
    data.handle_release(|| destroyed += 1);
    assert_eq!(destroyed, 1);
    drop(data);
    assert_eq!(entry_ranges(&free_list.lock().unwrap()), vec![(0, 256)]);

    // 4. Dropped while active, connection closes without release -> BufferData::drop frees slot.
    let off = free_list.lock().unwrap().alloc_from_existing(64).unwrap();
    let data = Arc::new(BufferData::new(Arc::downgrade(&free_list), off, 64));
    data.activate().unwrap();
    data.handle_drop(|| panic!("must not destroy synchronously while active"));
    assert_eq!(entry_ranges(&free_list.lock().unwrap()), vec![(64, 192)]);
    drop(data);
    assert_eq!(entry_ranges(&free_list.lock().unwrap()), vec![(0, 256)]);

    // 5. Concurrent `handle_drop` vs `handle_release` race (Miri-verified!):
    //    destroy must fire exactly once and the slot must return exactly once.
    let iters = if cfg!(miri) { 8 } else { 128 };
    for _ in 0..iters {
        let off = free_list.lock().unwrap().alloc_from_existing(64).unwrap();
        let data = Arc::new(BufferData::new(Arc::downgrade(&free_list), off, 64));
        data.activate().unwrap();
        let destroy_count = Arc::new(AtomicUsize::new(0));
        let d1 = Arc::clone(&data);
        let c1 = Arc::clone(&destroy_count);
        let t = thread::spawn(move || {
            d1.handle_release(|| {
                c1.fetch_add(1, Ordering::Relaxed);
            });
        });
        data.handle_drop(|| {
            destroy_count.fetch_add(1, Ordering::Relaxed);
        });
        t.join().unwrap();
        drop(data);
        assert_eq!(destroy_count.load(Ordering::Relaxed), 1);
        assert_eq!(entry_ranges(&free_list.lock().unwrap()), vec![(0, 256)]);
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_shm_slot_pool_wayland_lifecycle_disjoint_slices_and_errors() {
    let mut env = TestShmEnv::new();

    let mut pool = ShmSlotPool::new(128, &env.client.shm).unwrap();
    let mut other_pool = ShmSlotPool::new(128, &env.client.shm).unwrap();
    assert_eq!(pool.len(), 128);

    // Invalid dimensions fail without modifying pool.
    assert!(matches!(
        pool.create_buffer(0, 4, 16, wl_shm::Format::Xrgb8888),
        Err(CreateBufferError::InvalidDimensions { .. })
    ));
    assert!(matches!(
        pool.create_buffer(4, -1, 16, wl_shm::Format::Xrgb8888),
        Err(CreateBufferError::InvalidDimensions { .. })
    ));
    assert!(matches!(
        pool.create_buffer(4, 4, 0, wl_shm::Format::Xrgb8888),
        Err(CreateBufferError::InvalidDimensions { .. })
    ));

    // 1. 64-byte slot alignment + doubling growth:
    //    `buf_a` is 100 bytes (aligned to 128 -> offset 0); `buf_b` is 100 bytes
    //    (triggers doubling 128 -> 256 -> offset 128).
    let buf_a = pool
        .create_buffer(5, 5, 20, wl_shm::Format::Xrgb8888)
        .unwrap();
    assert_eq!(buf_a.stride(), 20);
    assert_eq!(buf_a.byte_len(), 100);
    let buf_b = pool
        .create_buffer(5, 5, 20, wl_shm::Format::Xrgb8888)
        .unwrap();
    assert_eq!(pool.len(), 256);
    let buf_other = other_pool
        .create_buffer(5, 5, 20, wl_shm::Format::Xrgb8888)
        .unwrap();
    env.sync();
    assert_eq!(env.host.created_offsets[0], 0);
    assert_eq!(env.host.created_offsets[1], 128);
    assert_eq!(env.host.resizes, vec![256]);

    // Cross-pool mismatch rejected cleanly.
    assert!(!pool.is_released(&buf_other));
    assert!(pool.canvas(&buf_other).is_none());
    assert!(pool.raw_data(&buf_other).is_none());
    assert!(pool.disjoint_buffer_slices(&buf_a, &buf_other).is_none());
    assert!(pool.disjoint_buffer_slices(&buf_other, &buf_a).is_none());

    // Same-buffer rejection in `disjoint_buffer_slices`.
    assert!(pool.disjoint_buffer_slices(&buf_a, &buf_a).is_none());

    // Write pattern into `buf_a`, activate (`attach_to`), verify double-activate
    // returns `AlreadyActive`, and verify `disjoint_buffer_slices` works with
    // ACTIVE `src` in BOTH offset orderings (`a -> b` and `b -> a`) while
    // rejecting ACTIVE `dst`!
    let pattern_a: Vec<u8> = (0u8..100)
        .map(|i| i.wrapping_mul(3).wrapping_add(1))
        .collect();
    pool.canvas(&buf_a).unwrap().copy_from_slice(&pattern_a);
    buf_a.attach_to(&env.surface).unwrap();
    assert_eq!(buf_a.activate(), Err(ActivateBufferError::AlreadyActive));
    assert!(!pool.is_released(&buf_a));
    assert!(pool.canvas(&buf_a).is_none());
    assert_eq!(pool.raw_data(&buf_a).unwrap(), pattern_a.as_slice());

    // `src = buf_a` (offset 0, ACTIVE), `dst = buf_b` (offset 128, INACTIVE) -> OK!
    {
        let (src, dst) = pool.disjoint_buffer_slices(&buf_a, &buf_b).unwrap();
        assert_eq!(src, pattern_a.as_slice());
        dst.copy_from_slice(src);
    }
    assert_eq!(pool.raw_data(&buf_b).unwrap(), pattern_a.as_slice());

    // `dst = buf_a` (ACTIVE) -> rejected!
    assert!(pool.disjoint_buffer_slices(&buf_b, &buf_a).is_none());

    // Release `buf_a` from host, activate `buf_b`, test reverse ordering (`src_off > dst_off`)!
    let srv_a = env.host.buffers[0].clone();
    let srv_b = env.host.buffers[1].clone();
    srv_a.release();
    env.sync();
    assert!(pool.is_released(&buf_a));

    let pattern_b: Vec<u8> = (0u8..100)
        .map(|i| i.wrapping_mul(7).wrapping_add(5))
        .collect();
    pool.canvas(&buf_b).unwrap().copy_from_slice(&pattern_b);
    buf_b.attach_to(&env.surface).unwrap();
    assert!(!pool.is_released(&buf_b));
    {
        let (src, dst) = pool.disjoint_buffer_slices(&buf_b, &buf_a).unwrap();
        assert_eq!(src, pattern_b.as_slice());
        dst.copy_from_slice(src);
    }
    assert_eq!(pool.raw_data(&buf_a).unwrap(), pattern_b.as_slice());

    // 2. Inactive drop (`buf_a`) sends `wl_buffer.destroy` immediately and frees offset 0.
    let id_a = srv_a.id().protocol_id();
    let id_b = srv_b.id().protocol_id();
    drop(buf_a);
    env.sync();
    assert_eq!(env.host.destroyed_ids, vec![id_a]);

    // Reusing freed slot at offset 0 does NOT grow the pool!
    let buf_c = pool
        .create_buffer(5, 5, 20, wl_shm::Format::Xrgb8888)
        .unwrap();
    assert_eq!(pool.len(), 256);
    env.sync();
    assert_eq!(*env.host.created_offsets.last().unwrap(), 0);
    drop(buf_c);
    env.sync();

    // 3. Active drop (`buf_b`) defers `wl_buffer.destroy` AND slot reuse until `Release`!
    drop(buf_b);
    env.sync();
    assert!(!env.host.destroyed_ids.contains(&id_b));

    // Now compositor sends `wl_buffer.release` -> deferred destroy fires and slot coalesces!
    srv_b.release();
    env.sync();
    assert!(env.host.destroyed_ids.contains(&id_b));
    assert_eq!(
        entry_ranges(&pool.free_list.lock().unwrap()),
        vec![(0, 256)]
    );

    drop(buf_other);
}

#[cfg(target_os = "linux")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_shm_slot_pool_linux_fallocate_reclaim_preserves_live_neighbor_and_reuses_hole() {
    let mut env = TestShmEnv::new();
    let mut pool = ShmSlotPool::new(4 * 1024 * 1024, &env.client.shm).unwrap();
    pool.set_reclaim_grace_period(Duration::from_millis(10));

    // Allocate a 64-byte leading live buffer so the 4K window starts at offset 64
    // (sharing page 0 with `buf_prefix`) and ends at `64 + 3840 * 2160 * 4`
    // (sharing its trailing page with `buf_small`).
    let buf_prefix = pool
        .create_buffer(1, 1, 4, wl_shm::Format::Xrgb8888)
        .unwrap();
    let buf_4k = pool
        .create_buffer(3840, 2160, 3840 * 4, wl_shm::Format::Xrgb8888)
        .unwrap();
    let buf_small = pool
        .create_buffer(256, 256, 256 * 4, wl_shm::Format::Xrgb8888)
        .unwrap();
    assert_eq!(buf_prefix.data.offset, 0);
    assert_eq!(buf_4k.data.offset, 64);
    assert_eq!(buf_small.data.offset, 64 + 3840 * 2160 * 4);
    env.sync();

    let prefix_pattern = [0xDE, 0xAD, 0xBE, 0xEF];
    let small_pattern: Vec<u8> = (0..(256 * 256 * 4))
        .map(|i| ((i * 31 + 17) & 0xFF) as u8)
        .collect();
    pool.canvas(&buf_prefix)
        .unwrap()
        .copy_from_slice(&prefix_pattern);
    pool.canvas(&buf_4k).unwrap().fill(0x5A);
    pool.canvas(&buf_small)
        .unwrap()
        .copy_from_slice(&small_pattern);

    let allocated_before = (fstat(pool.as_fd()).unwrap().st_blocks as u64) * 512;
    assert!(
        allocated_before >= 31 * 1024 * 1024,
        "expected >= 31 MiB resident before drop, got {allocated_before}",
    );

    // Close the 4K window while keeping both boundary-sharing neighbors live.
    drop(buf_4k);
    env.sync();

    // Before the grace period elapses, `reclaim_step` must be a no-op.
    assert!(!pool.reclaim_step(Instant::now()));

    let after_grace = Instant::now() + Duration::from_millis(20);
    let mut steps = 0usize;
    while pool.reclaim_step(after_grace) {
        steps += 1;
        assert!(steps <= 16, "reclaim_step did not terminate");
    }
    assert!(
        (7..=9).contains(&steps),
        "expected 7..=9 4 MiB chunks for 31.6 MiB hole, ran {steps}",
    );
    assert_eq!(pool.next_reclaim_deadline(), None);

    let allocated_after = (fstat(pool.as_fd()).unwrap().st_blocks as u64) * 512;
    let reclaimed_bytes = allocated_before.saturating_sub(allocated_after);
    assert!(
        reclaimed_bytes >= 28 * 1024 * 1024,
        "expected >= 28 MiB reclaimed while small window stays live, got {reclaimed_bytes} \
         (before={allocated_before}, after={allocated_after})",
    );

    // Both live neighbors sharing partial boundary pages must be 100% bit-exact.
    assert_eq!(pool.raw_data(&buf_prefix).unwrap(), &prefix_pattern);
    assert_eq!(pool.raw_data(&buf_small).unwrap(), small_pattern.as_slice());

    // Re-allocating a fresh 4K buffer reuses the punched hole without growing.
    let pool_len_before = pool.len();
    let buf_4k_reused = pool
        .create_buffer(3840, 2160, 3840 * 4, wl_shm::Format::Xrgb8888)
        .unwrap();
    assert_eq!(pool.len(), pool_len_before);
    assert_eq!(buf_4k_reused.data.offset, 64);
    pool.canvas(&buf_4k_reused).unwrap().fill(0xA5);
    assert!(
        pool.raw_data(&buf_4k_reused)
            .unwrap()
            .iter()
            .all(|&b| b == 0xA5)
    );
    assert_eq!(pool.raw_data(&buf_prefix).unwrap(), &prefix_pattern);
    assert_eq!(pool.raw_data(&buf_small).unwrap(), small_pattern.as_slice());

    drop(buf_4k_reused);
    drop(buf_small);
    drop(buf_prefix);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_shm_slot_pool_rollover_when_idle() {
    const INITIAL_LEN: usize = 4 * 1024 * 1024;
    let mut env = TestShmEnv::new();
    let mut pool = ShmSlotPool::new(INITIAL_LEN, &env.client.shm).unwrap();
    pool.set_reclaim_grace_period(Duration::from_millis(10));
    env.sync();
    assert_eq!(env.host.created_pools, 1);

    let buf_4k = pool
        .create_buffer(3840, 2160, 3840 * 4, wl_shm::Format::Xrgb8888)
        .unwrap();
    assert!(pool.len() > ROLLOVER_POOL_THRESHOLD_BYTES);

    // Must not roll over while any slot is live, even far past the grace period.
    assert!(
        !pool
            .try_rollover_if_idle(Instant::now() + Duration::from_secs(120))
            .unwrap(),
    );

    drop(buf_4k);
    env.sync();

    // Must not roll over before the grace period elapses.
    assert!(!pool.try_rollover_if_idle(Instant::now()).unwrap());

    // Rolls over back to `INITIAL_LEN` once idle past the grace period.
    assert!(
        pool.try_rollover_if_idle(Instant::now() + Duration::from_millis(20))
            .unwrap(),
    );
    assert_eq!(pool.len(), INITIAL_LEN);
    env.sync();
    assert_eq!(env.host.created_pools, 2);

    // Second call is a no-op because the pool is already small.
    assert!(
        !pool
            .try_rollover_if_idle(Instant::now() + Duration::from_secs(120))
            .unwrap(),
    );

    // Fresh allocations in the rolled-over pool work cleanly.
    let buf_small = pool
        .create_buffer(64, 64, 256, wl_shm::Format::Xrgb8888)
        .unwrap();
    pool.canvas(&buf_small).unwrap().fill(0x3C);
    assert!(
        pool.raw_data(&buf_small)
            .unwrap()
            .iter()
            .all(|&b| b == 0x3C)
    );
    env.sync();
    drop(buf_small);
}

#[test]
fn test_free_list_hugepage_growth_rounding_and_reclaimed_overlap_plan() {
    const MIB: usize = 1024 * 1024;
    let t0 = Instant::now();

    // 1. Growth targets >= 4 MiB round up to 2 MiB multiples for shmem THP.
    let mut fl = FreeList::new_with_page_size(4 * MIB, 4096, true);
    let _prefix = fl.alloc_from_existing(64).unwrap();
    let frame_4k = 3840 * 2160 * 4; // 33,177,600 B (31.64 MiB)
    let (rv, target, pop_tail) = fl.plan_growth(4 * MIB, frame_4k).unwrap();
    assert_eq!(rv, 64);
    assert!(pop_tail);
    assert_eq!(target, 32 * MIB);
    assert_eq!(target % HUGE_PAGE_ALIGN, 0);

    // Near MAX_POOL_LEN, rounding must not spuriously reject an in-bounds size.
    let fl_max = FreeList::new_with_page_size(MAX_POOL_LEN - 64, 4096, true);
    let (rv_max, target_max, pop_max) =
        fl_max.plan_growth(MAX_POOL_LEN - 64, MAX_POOL_LEN).unwrap();
    assert_eq!((rv_max, target_max, pop_max), (0, MAX_POOL_LEN, true));

    // 2. `plan_alloc_from_existing` reports exact overlap with reclaimed spans
    //    and `None` when reusing a warm unpunched slot.
    let mut fl2 = FreeList::new_with_page_size(8 * MIB, 4096, true);
    let a = fl2.alloc_from_existing(2 * MIB).unwrap();
    let b = fl2.alloc_from_existing(2 * MIB).unwrap();
    fl2.free(a, 2 * MIB, t0);
    // Warm unpunched slot -> `None` overlap (zero syscalls on hot reuse).
    assert_eq!(fl2.plan_alloc_from_existing(2 * MIB), Some((0, 0, None)));
    // Punch `[0..2 MiB)` -> subsequent allocation reports exact overlap.
    fl2.record_reclaimed(0, 2 * MIB);
    assert_eq!(
        fl2.plan_alloc_from_existing(MIB),
        Some((0, 0, Some((0, MIB)))),
    );
    let _ = b;
}

#[cfg(target_os = "linux")]
#[test]
#[cfg_attr(miri, ignore)]
fn test_memfd_raw_pool_mremap_growth_seal_grow_rollback_and_seccomp_fallback() {
    use std::env;

    use nix::fcntl::FcntlArg;
    use nix::fcntl::SealFlag;
    use nix::fcntl::fcntl;
    use nix::sys::memfd;
    use nix::sys::memfd::MFdFlags;

    const MIB: usize = 1024 * 1024;
    let mut env = TestShmEnv::new();

    // 1. Multi-step `mremap` growth (`4 MiB -> 16 MiB -> 64 MiB`) aligns large
    //    growths to 2 MiB multiples and preserves existing slot bytes bit-for-bit.
    let mut pool = ShmSlotPool::new(4 * MIB, &env.client.shm).unwrap();
    let buf_small = pool
        .create_buffer(256, 256, 256 * 4, wl_shm::Format::Xrgb8888)
        .unwrap();
    let pattern_small: Vec<u8> = (0..(256 * 256 * 4))
        .map(|i| ((i * 29 + 11) & 0xFF) as u8)
        .collect();
    pool.canvas(&buf_small)
        .unwrap()
        .copy_from_slice(&pattern_small);

    let buf_12m = pool
        .create_buffer(1024, 3072, 1024 * 4, wl_shm::Format::Xrgb8888)
        .unwrap();
    assert_eq!(pool.len(), 14 * MIB);
    assert_eq!(pool.len() % HUGE_PAGE_ALIGN, 0);
    assert_eq!(pool.raw_data(&buf_small).unwrap(), pattern_small.as_slice());
    pool.canvas(&buf_12m).unwrap().fill(0x5C);

    let buf_4k = pool
        .create_buffer(3840, 2160, 3840 * 4, wl_shm::Format::Xrgb8888)
        .unwrap();
    assert_eq!(pool.len(), 44 * MIB);
    assert_eq!(pool.len() % HUGE_PAGE_ALIGN, 0);
    assert_eq!(pool.raw_data(&buf_small).unwrap(), pattern_small.as_slice());
    assert!(pool.raw_data(&buf_12m).unwrap().iter().all(|&b| b == 0x5C));
    pool.canvas(&buf_4k).unwrap().fill(0xA3);
    env.sync();
    drop((buf_4k, buf_12m, buf_small, pool));

    // 2. Failed growth (`fallocate` returning `EPERM` on an `F_SEAL_GROW` fd)
    //    must return `Err(CreateBufferError::Io)` without `SIGBUS`, without
    //    corrupting `pool.len()`, and without emitting `wl_shm_pool.resize`.
    let resizes_before = env.host.resizes.len();
    let sealed_fd = memfd::memfd_create(
        c"wprs-test-seal-grow",
        MFdFlags::MFD_CLOEXEC | MFdFlags::MFD_ALLOW_SEALING,
    )
    .unwrap();
    let mut sealed_pool =
        ShmSlotPool::new_from_fd_for_test(sealed_fd, false, 4096, &env.client.shm).unwrap();
    let existing = sealed_pool
        .create_buffer(8, 8, 32, wl_shm::Format::Xrgb8888)
        .unwrap();
    let existing_pattern: Vec<u8> = (0u8..=255).collect();
    sealed_pool
        .canvas(&existing)
        .unwrap()
        .copy_from_slice(&existing_pattern);
    fcntl(
        sealed_pool.as_fd(),
        FcntlArg::F_ADD_SEALS(SealFlag::F_SEAL_GROW),
    )
    .unwrap();

    let grow_err = sealed_pool
        .create_buffer(64, 64, 256, wl_shm::Format::Xrgb8888)
        .unwrap_err();
    match grow_err {
        CreateBufferError::Io(io_err) => {
            assert_eq!(io_err.kind(), io::ErrorKind::PermissionDenied);
        },
        other => panic!("Expected Io(PermissionDenied) from F_SEAL_GROW fallocate, got {other:?}"),
    }
    assert_eq!(sealed_pool.len(), 4096);
    env.sync();
    assert_eq!(
        env.host.resizes.len(),
        resizes_before,
        "Failed resize must never send wl_shm_pool.resize to the compositor.",
    );
    assert_eq!(
        sealed_pool.raw_data(&existing).unwrap(),
        existing_pattern.as_slice(),
    );
    // In-bounds allocation from remaining space still succeeds without panicking.
    let fits = sealed_pool
        .create_buffer(8, 8, 32, wl_shm::Format::Xrgb8888)
        .unwrap();
    sealed_pool.canvas(&fits).unwrap().fill(0x77);
    assert!(
        sealed_pool
            .raw_data(&fits)
            .unwrap()
            .iter()
            .all(|&b| b == 0x77)
    );
    drop((fits, existing, sealed_pool));

    // 3. Simulated seccomp `memfd_create` `EPERM` fallback creates an anonymous
    //    unlinked backing file that supports `ShmSlotPool` creation and growth.
    let (fallback_fd, allow_sealing) =
        local_fd::create_backing_shm_fd_with(|_| Err(Errno::EPERM), &[env::temp_dir()]).unwrap();
    assert!(!allow_sealing);
    let mut fallback_pool =
        ShmSlotPool::new_from_fd_for_test(fallback_fd, allow_sealing, 4096, &env.client.shm)
            .unwrap();
    let fb_buf = fallback_pool
        .create_buffer(64, 64, 256, wl_shm::Format::Xrgb8888)
        .unwrap();
    assert!(fallback_pool.len() >= 16384);
    fallback_pool.canvas(&fb_buf).unwrap().fill(0x42);
    assert!(
        fallback_pool
            .raw_data(&fb_buf)
            .unwrap()
            .iter()
            .all(|&b| b == 0x42),
    );
    env.sync();
    drop((fb_buf, fallback_pool));
}

#[test]
fn test_macos_apfs_punch_hole_range_and_errno_classification() {
    // Empty or inverted ranges produce None.
    assert_eq!(macos_punch_hole_block_range(4096, 4096, 4096), None);
    assert_eq!(macos_punch_hole_block_range(8192, 4096, 4096), None);
    // Unaligned range smaller than one block produces None.
    assert_eq!(macos_punch_hole_block_range(64, 4096, 4096), None);
    assert_eq!(macos_punch_hole_block_range(64, 16384, 16384), None);

    // 4 KiB page size aligns inward to 4 KiB blocks.
    assert_eq!(
        macos_punch_hole_block_range(64, 12_288 + 128, 4096),
        Some((4096, 12_288)),
    );
    // 16 KiB Apple Silicon page size aligns strictly inward to 16 KiB pages
    // (which are also 4 KiB APFS block-aligned).
    assert_eq!(
        macos_punch_hole_block_range(4096, 49_152 + 4096, 16_384),
        Some((16_384, 49_152)),
    );
    // Sub-4 KiB synthetic page size still enforces the 4 KiB APFS minimum.
    assert_eq!(
        macos_punch_hole_block_range(1024, 10_240, 2048),
        Some((4096, 8192)),
    );

    // Preallocate errno classification: unsupported filesystems fall back,
    // genuine space exhaustion surfaces as fatal to avoid SIGBUS.
    for fallback_errno in [
        nix::libc::ENOTSUP,
        nix::libc::EOPNOTSUPP,
        nix::libc::EINVAL,
        nix::libc::ENOSYS,
    ] {
        assert_eq!(
            classify_macos_preallocate_errno(fallback_errno),
            MacOsPreallocateOutcome::UnsupportedFallback,
        );
    }
    for fatal_errno in [
        nix::libc::ENOSPC,
        nix::libc::EDQUOT,
        nix::libc::EFBIG,
        nix::libc::EIO,
    ] {
        assert_eq!(
            classify_macos_preallocate_errno(fatal_errno),
            MacOsPreallocateOutcome::Fatal,
        );
    }

    // Punch-hole errno classification: unsupported filesystems switch to idle
    // pool rollover; transient/hole errors skip only the affected hole.
    for fallback_errno in [
        nix::libc::ENOTSUP,
        nix::libc::EOPNOTSUPP,
        nix::libc::EINVAL,
        nix::libc::ENOSYS,
        nix::libc::EPERM,
    ] {
        assert_eq!(
            classify_macos_punch_hole_errno(fallback_errno),
            MacOsPunchHoleOutcome::UnsupportedFallback,
        );
    }
    for skip_errno in [nix::libc::EIO, nix::libc::EBUSY, nix::libc::EAGAIN] {
        assert_eq!(
            classify_macos_punch_hole_errno(skip_errno),
            MacOsPunchHoleOutcome::SkipHole,
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_file_backed_mmap_unlinked_creation_and_repeated_resize() {
    use std::os::unix::fs::PermissionsExt;

    let dir = env::temp_dir().join(format!(
        "wprsc-file-mmap-test-{}-{}",
        process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
    ));
    state_dir::ensure_private_dir_0700(&dir).unwrap();

    // Invalid lengths (0 and > MAX_POOL_LEN) fail loudly.
    assert!(FileBackedMmap::new_in(&dir, 0).is_err());
    assert!(FileBackedMmap::new_in(&dir, MAX_POOL_LEN + 1).is_err());

    let mut backing = FileBackedMmap::new_in(&dir, 4096).unwrap();
    assert_eq!(backing.len(), 4096);
    // Backing file was immediately unlinked so zero files linger in `dir`.
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);
    // Descriptor mode is user-private 0o600.
    let meta = backing.file.metadata().unwrap();
    assert_eq!(meta.permissions().mode() & 0o777, 0o600);

    // Write pattern, shrink-resize is a no-op, and multiple growths preserve
    // all prior bytes (unlike macOS `shm_open` where a second `ftruncate` fails
    // with `EINVAL`).
    backing.as_mut_slice()[..16].copy_from_slice(b"wprs-macos-shm!!");
    backing.resize(1024).unwrap();
    assert_eq!(backing.len(), 4096);

    backing.resize(16 * 1024).unwrap();
    assert_eq!(backing.len(), 16 * 1024);
    assert_eq!(&backing.as_mut_slice()[..16], b"wprs-macos-shm!!");
    backing.as_mut_slice()[12 * 1024..12 * 1024 + 4].copy_from_slice(&[1, 2, 3, 4]);

    backing.resize(64 * 1024).unwrap();
    assert_eq!(backing.len(), 64 * 1024);
    assert_eq!(&backing.as_mut_slice()[..16], b"wprs-macos-shm!!");
    assert_eq!(
        &backing.as_mut_slice()[12 * 1024..12 * 1024 + 4],
        &[1, 2, 3, 4]
    );
    assert!(backing.resize(MAX_POOL_LEN + 1).is_err());
    assert_eq!(backing.len(), 64 * 1024);

    drop(backing);
    let _ = fs::remove_dir_all(&dir);

    // Default constructor uses `default_runtime_dir()` (falling back to temp dir)
    // and maps a private unlinked backing file cleanly.
    let mut default_backing = FileBackedMmap::new(4096).unwrap();
    assert_eq!(default_backing.len(), 4096);
    default_backing.as_mut_slice()[0] = 0x5A;
    assert_eq!(default_backing.as_mut_slice()[0], 0x5A);
}
