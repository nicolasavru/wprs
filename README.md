# wprs

Like [Xpra](https://en.wikipedia.org/wiki/Xpra), but for Wayland, written in Rust.

`wprs` provides rootless remote access to Wayland (and X11, via XWayland) applications, persistent full remote desktops via nested Wayland compositors, live desktop session shadowing via PipeWire and `xdg-desktop-portal`, and a zero-install browser client. Sessions survive client disconnects, restarts, and reattaching from another machine.

## Overview & Architecture

`wprs` splits remote Wayland display into a stateful remote server (`wprsd`) and a stateless local client (`wprsc` or `wprsc-web`):

- `wprsd` (remote server) implements a non-compositing Wayland compositor using [Smithay](https://github.com/Smithay/smithay). Instead of compositing to a local screen, it maintains the Wayland session state (surfaces, roles, metadata, and latest frame buffers) and streams idempotent state updates serialized with [rkyv](https://github.com/rkyv/rkyv). When no client is attached, `wprsd` pauses frame callbacks so idle applications stop redrawing.
- `wprsc` (native client) implements a Wayland client using [Smithay Client Toolkit](https://github.com/Smithay/client-toolkit). It materializes each remote window as a normal local window and forwards input, clipboard, drag-and-drop, and output metadata back to `wprsd`. Because `wprsc` is stateless, it can disconnect, restart, or be displaced by a client on another machine without losing remote applications. (Restarting `wprsd` still ends Wayland clients connected directly to it, unless X11 apps are isolated behind a standalone reconnectable `xwayland-xdg-shell`.)
- `wprs-shadow` (live session bridge) captures an existing Wayland desktop session via `xdg-desktop-portal`, PipeWire, and EIS and feeds it into `wprsd` as normal remote toplevels.
- `wprs` (launcher) orchestrates SSH or QUIC connections, socket forwarding, local client supervision (`systemd-run --user` with detached fallback), companion forwarders, nested desktop and shadow sessions, live control (`wprs ctl`), and `.desktop` launcher export.
- Browser stack (`wprsc-web`, `wprs-web-proxy`, `wprs-web-session`) serves a WebAssembly + TypeScript client over HTTP/HTTPS WebSockets (and optional WebTransport) for single-user or privilege-separated multi-user PAM deployments.

```text
Remote Host (Linux)                                      Local Client Machine (Linux)
+------------------------------------------------+       +-----------------------------------------------+
| Wayland Apps  &  X11 Apps (xwayland-xdg-shell) |       | Native Client                                 |
|   or Nested DE (wprs-desktop.service)          |       |   Local Wayland Compositor                    |
|   or Live Session (wprs-shadow / PipeWire)     |       |         ^                                     |
|         | Wayland ($WAYLAND_DISPLAY=wprs-0)    |       |         | Wayland                             |
|         v                                      |       |         |                                     |
|       wprsd  <--- wprs-open (URL/OAuth)        |       |       wprsc  <--- wprs launcher / wprs-tray   |
|         |                                      |       +-----------------------------------------------+
|         | Transports:                          |                         ^
|         +--- Unix sock (SSH -L) / TCP / vsock -+-------------------------+
|         +--- QUIC (iroh, Ed25519 mTLS) --------+-------------------------+
|         +--- Same-kernel SCM_RIGHTS (SHM / DMA-BUF) ---------------------+
|         |                                      |
|         +--- wprs-web-proxy [--multi-user] ----+-- HTTPS/WSS or WebTransport (HTTP/3) --> Browser
|                   | (multi-user PAM)           |   (wprsc-web WASM: WebGPU / WebGL2 + WebCodecs)
|              wprs-web-session                  |
|                                                |       Companion Forwarders (over SSH -L Unix sockets)
|   fidofwdd  /  audiofwdd  /  shellfwdd         +<====> fidofwd  /  audiofwd  /  shellfwd
+------------------------------------------------+
```

### Transports

- Unix domain sockets (`unix://<path>` or a bare path, default `$XDG_RUNTIME_DIR/wprs.sock`): the default transport, forwarded over SSH (`ssh -L`) by `wprs`.
- Plaintext TCP (`tcp://<host>:<port>`): refused by default (including on loopback, which lacks OS-level UID isolation on multi-user hosts) unless `--allow-insecure-tcp` is passed explicitly (for example, over a trusted WireGuard/VPN link). Optional `--tcp-bbr` requests `TCP_CONGESTION=bbr` where supported.
- Linux virtio vsock (`vsock://<cid>:<port>`): supports numeric CIDs plus `any`, `host`, `hypervisor`, and `local` for VM guests and hosts. `wprsd` listeners require explicit peer allowlisting via repeatable `--vsock-allowed-cid <CID>`.
- QUIC via `iroh` (opt-in `--features quic`, `quic://...`): uses TLS 1.3 via `aws-lc-rs` with post-quantum `X25519MLKEM768` preferred (no `ring`), authenticates peers with RFC 7250 Ed25519 raw public keys (`--print-quic-id`, `--quic-key`, `--quic-listen`, `--quic-authorized-clients`), multiplexes traffic across three ordered streams (`Primary`, `Interactive`, `Bulk`) to avoid head-of-line blocking, supports 0-RTT reconnects and connection migration, and disables external relays and mDNS by default (opt in via `?relay=default|<url>` or `?mdns=true`). `wprs --quic` / `wprs --transport=auto` performs one-shot SSH key exchange and falls back to SSH tunneling automatically if UDP is blocked (`--quic-fallback`).
- Same-kernel local fast paths: over direct local Unix sockets on Linux, `wprsd` and `wprsc` automatically negotiate `SCM_RIGHTS` file-descriptor passing for sealed-`memfd` SHM buffers and zero-copy DMA-BUF + explicit syncobj passthrough.

> **Wire protocol compatibility:** the `wprsc <-> wprsd` protocol is not version-stable. Both peers verify a compile-time schema hash during handshake and reject mismatched builds or versions.

### Workspace Crates

The root Cargo workspace builds 10 default members (`default-members`); `crates/wprsc-web` is an opt-in member targeting `wasm32-unknown-unknown`, and companion forwarders, fuzzers, and WLCS live in standalone workspaces.

| Path | Membership | Binaries / Artifacts | Purpose |
| :--- | :--- | :--- | :--- |
| `crates/speshka` | Default | Library | 2D tiled pixel codec (`encode`, `decode`, `jpeg`, `pure-rust-decode`, `wasm`) |
| `crates/wprs-protocol` | Default | Library | Shared `rkyv` wire protocol, CLI/RON config, transports, file DnD, loopback OAuth, wire traces |
| `crates/wprsd` | Default | `wprsd`, `wprs-open` | Remote Wayland transpositor daemon and `BROWSER=` URL forwarder |
| `crates/wprsc` | Default | `wprsc`, `wprs-tray` | Native Wayland client and optional Linux D-Bus StatusNotifierItem tray applet |
| `crates/xwayland-xdg-shell` | Default | `xwayland-xdg-shell` | Rootless XWayland-to-`xdg_shell` bridge (embedded or standalone reconnectable) |
| `crates/wprs-shadow` | Default | `wprs-shadow` | Live desktop shadowing bridge via `xdg-desktop-portal`, PipeWire, and EIS |
| `crates/wprs-replay` | Default | `wprs-replay`, example `speshka-inspect` | Offline `.wprst` wire-trace inspection, replay, A/B re-encoding, and frame export |
| `crates/wprs-web-proxy` | Default | `wprs-web-proxy` | Unprivileged HTTP/HTTPS/WebSocket/WebTransport bridge and static web asset server |
| `crates/wprs-web-session` | Default | `wprs-web-session` | Privileged Linux-PAM session helper for multi-user `wprs-web-proxy --multi-user` |
| `crates/wprs-e2e` | Default | Tests & benchmarks | Integration/E2E suite, Wayland XML host oracle, Stateright models, stateful protocol fuzzer, Criterion benchmarks |
| `crates/wprsc-web` | Opt-in member | `wprsc_web.wasm` + TS web bundle | Browser client (`wasm32-unknown-unknown`, C `libzstd` + `simd128`, WebGPU/WebGL2, WebCodecs) |
| [`fidofwd/`](fidofwd/README.md) | Standalone | `fidofwdd`, `fidofwd` | FIDO2/CTAPHID virtual security key forwarder over `/dev/uhid` |
| [`audiofwd/`](audiofwd/README.md) | Standalone | `audiofwdd`, `audiofwd` | PipeWire/PulseAudio Opus audio playback and opt-in reverse microphone forwarder |
| [`shellfwd/`](shellfwd/README.md) | Standalone | `shellfwdd`, `shellfwd` | Remote D-Bus notifications, desktop theme/font sync, and opt-in SNI/DBusMenu tray proxy |
| `fuzz/` | Standalone | 10 libFuzzer targets + `corpus_smoke` | `cargo-fuzz` / libFuzzer targets with deterministic seed corpora and dictionaries |
| `wlcs/` | Standalone | `libwprs_wlcs.so` + `run_wlcs.sh` | WLCS Wayland conformance test module |

### Comparison to Waypipe

[Waypipe](https://gitlab.freedesktop.org/mstoeckl/waypipe) forwards the Wayland wire stream transparently (analogous to X11 forwarding), which gives partial forward compatibility with new protocols but keeps client state tied to the session and limits resumption across client restarts. `wprs` terminates the Wayland protocol inside `wprsd` (analogous to Xpra), which requires explicit support for each Wayland protocol in exchange for stateless clients, reconnect across hosts or restarts, browser clients, and server-paced frames.

### Security Model

`wprsd` is a Wayland compositor and has full access to every surface and input stream running against it. Its Unix socket (`$XDG_RUNTIME_DIR/wprs.sock`) and control socket (`$XDG_RUNTIME_DIR/wprsd-ctrl.sock`) are created with mode `0600` in the user's private runtime directory. Transport authentication is delegated to the active layer: SSH for Unix-socket tunneling, Ed25519 raw-public-key allowlists (`--quic-authorized-clients`) for QUIC, `--vsock-allowed-cid` allowlists for vsock, and Linux-PAM or shared-token authentication for `wprs-web-proxy`. Plaintext `tcp://` always requires explicit `--allow-insecure-tcp`.

## Compression & Video Pipeline

### `speshka` Tiled Compression

`wprs` compresses pixel buffers with `speshka`, a multithreaded SIMD-accelerated 2D tiled codec (`x86_64` runtime dispatch across AVX-512, AVX2, SSSE3, and scalar; `aarch64` NEON; `wasm32` `simd128`):

- Incremental diffing and `CopyRect`: buffers are partitioned into `256x256` tiles and diffed against a per-surface shadow buffer, skipping unchanged `128x128` quadrants, cropping small dirty edits to tight bounding boxes, and emitting `CopyRect` commands for scrolled or shifted regions.
- Per-tile lossless codecs: each dirty tile selects among `Solid` (single color), `Palette` (`1/2/4/8` bpp + Zstd for up to 256 colors), `BandRepRow` (repeated-row band encoding with optional cross-frame session band dictionaries), `StripRans` (4-way interleaved rANS), and `AosZstd` (`SubGreen` decorrelation + per-row adaptive prediction + Zstd, omitting the alpha plane on opaque tiles).
- 2-tier lockstep tile cache and reconnect resume: clients maintain a local decoded L1 cache (`--tile-cache-l1-mib`, default `256`) and a server-synchronized compressed S3-FIFO L2 cache (`--tile-cache-l2-mib`, default `256`). Reconnecting clients send a `TileCacheResumeToken` during handshake so warm caches survive transient disconnects without re-transmitting unchanged tiles.

### Lossless & Adaptive Hybrid Modes

Select compression mode on `wprsc` with `--compression-mode` / `--mode` (`lossless`, `hybrid`, or `av1`) or switch live with `wprs ctl <dest> mode <lossless|hybrid|av1>`:

- `lossless` (default): exact pixel reproduction using `speshka`.
- `hybrid`: classifies each tile/sub-tile with a `TextSafe` detector so text, sharp edges, and UI chrome stay lossless while photographic regions use TurboJPEG (defaults `--jpeg-quality 91`, `--jpeg-subsamp 444`, with lossless separate alpha on translucent tiles and non-recursive `Split` sub-tiling for mixed text/photo tiles).
  - `adaptive_hybrid` (enabled by default in `wprsd.ron`): monitors link bandwidth and queuing delay, stepping down quality along configurable tiers (default `(Q85, 4:2:0) -> (Q70, 4:2:0)`), enabling WAN-gated optimal JPEG Huffman coding, pacing framerate down to `min_adaptive_framerate` (default `20` Hz) under link saturation, and issuing selective idle sharp refreshes (`idle_refresh_delay_ms`, default `350` ms) once motion settles.

### Automatic Per-Surface & Sub-Rect Video Mode

When built with the `av1` feature (default) or `vulkan` hardware video encode and running in `hybrid` mode, `wprsd` enables automatic video encoding (`--video-mode=true` / `video_mode.enabled: true` in `wprsd.ron`) using SVT-AV1 RTC (`preset: 11`, ABR `500..=60000` kbps, `max_encoder_threads: 6`) or Vulkan Video (`AV1 > H.265 > H.264`) on the server and `rav1d`, Vulkan Video decode, or WebCodecs `VideoDecoder` on the client:

- Engages automatically per `wl_surface` / `wl_subsurface` (or on an animated `128x128`-tile video sub-rectangle inside a larger window) when sustained high-area non-`TextSafe` motion, a `wp_content_type_v1::Video` hint, or a `--content-type-rule PATTERN=TYPE` override coincides with link pressure.
- Automatically applies 2x downscaling on surfaces larger than `1920x1080` if per-frame CPU encode time exceeds `max_encode_budget_ms` (`16` ms).
- Exits video mode and sends a native-resolution lossless `speshka` refresh after `exit_idle_ms` (`500` ms) of inactivity so paused video returns to crisp native pixels.

### Opt-In Full-AV1 Mode

For constrained links or thin browser clients that want video everywhere, full-AV1 mode is strictly opt-in and never the default:

```bash
wprsc --compression-mode av1        # or --mode=av1 (also accepts "video")
wprs ctl <destination> mode av1     # switch an active session live
```

- Encodes eligible opaque non-cursor surfaces (`>= 64x64`) directly with the negotiated video codec, bypassing hybrid content-classification, warmup, scroll, and link-pressure gates.
- Bounded by `Av1EncoderPool` (`video_mode.max_concurrent_encoders`, default `4`, range `1..=16`; `video_mode.max_encoder_memory_mib`, default `256`, range `32..=4096`; `500 ms` LRU eviction cooldown) so multi-window rootless sessions cannot exhaust server RAM; overflow surfaces fall back cleanly to `speshka`.
- Browser clients configured with the handshake `video_only` capability (`WebClientConfig.video_only` in `crates/wprsc-web`) require an advertised video codec and instruct `wprsd` to suppress idle lossless `speshka` refreshes on video-encoded surfaces.

## Wayland Protocols

`wprsd` registers the following Wayland globals and bridges them to `wprsc` (versions verified against `wprsd`'s global registrations and pinned Smithay). Host-dependent protocols degrade cleanly when the local compositor does not advertise the matching global.

### Core Protocols

| Interface | Version | Notes |
| :--- | :--- | :--- |
| `wl_compositor` | v6 | Surfaces, buffer scale/transform, damage, opaque/input regions, frame callbacks |
| `wl_subcompositor` | v1 | Synchronized/desynchronized subsurfaces and z-ordering |
| `wl_shm` | v2 | Shared-memory buffers (`ARGB8888`/`XRGB8888`); same-kernel sealed-`memfd` fast path on local Unix sockets |
| `wl_seat` | v10 | `wl_keyboard` (XKB keymaps, repeat info), `wl_pointer` (high-res scroll, relative direction), `wl_touch` (shape/orientation) |
| `wl_output` | v4 | Multi-monitor geometry, modes, scale, transform, name/description |
| `zxdg_output_manager_v1` | v3 | Logical output positions and sizes |
| `wl_data_device_manager` | v3 | Clipboard and drag-and-drop; opt-in cross-machine file DnD (`wprsc --allow-file-dnd=true`) |
| `wl_fixes` | v1 | Registry cleanup (`destroy_registry`) |

### XDG Shell & Window Management

| Interface | Version | Notes |
| :--- | :--- | :--- |
| `xdg_wm_base` | v7 | Toplevels, popups, positioners, configure/ack, interactive move/resize, window bounds |
| `zxdg_decoration_manager_v1` | v2 | Client-side vs server-side decoration negotiation |
| `org_kde_kwin_server_decoration_manager` | v1 | Legacy KDE decoration negotiation (`wprsd --kde-server-side-decorations=true`, default `false`) |
| `xdg_activation_v1` | v1 | Focus/activation tokens forwarded to the local compositor |
| `xdg_wm_dialog_v1` | v1 | Modal dialog hints (`xdg_dialog_v1`) |
| `xdg_toplevel_icon_manager_v1` | v1 | Toplevel window icons (plus optional `--icon-badge-color` badge on `wprsc`) |
| `xdg_toplevel_tag_manager_v1` | v1 | Application window tags/descriptions |
| `xdg_toplevel_drag_manager_v1` | v1 | Tab/window tear-off drag attached to a `wl_data_source` |
| `xdg_system_bell_v1` | v1 | System bell / alert forwarding |
| `xdg_session_manager_v1` / `xx_session_manager_v1` | v1 / v1 | Window session persistence and per-monitor placement restore (`app-sessions.json` on `wprsd`, `host-sessions.json` on `wprsc`) |
| `zxdg_exporter_v2` / `zxdg_importer_v2` | v1 / v1 | Remote-to-remote only inside `wprsd` (translating `set_parent_of` into forwarded `xdg_toplevel.set_parent`), because host compositor foreign handles do not survive detach/reattach across hosts |

### Surface Presentation, Buffers, Color & Visual Effects

| Interface | Version | Notes |
| :--- | :--- | :--- |
| `wp_viewporter` | v1 | Source cropping and destination scaling |
| `wp_fractional_scale_manager_v1` | v1 | Fractional HiDPI scale factors |
| `wp_single_pixel_buffer_manager_v1` | v1 | Compact 1x1 solid-color buffers |
| `wp_alpha_modifier_v1` | v1 | Per-surface opacity multiplier |
| `ext_background_effect_manager_v1` | v1 | Background blur regions |
| `wp_content_type_manager_v1` | v1 | Content-type hints (`None`, `Photo`, `Video`, `Game`) forwarded to host and used by `wprsd`'s video detector |
| `wp_presentation` | v2 | Server-paced in remote `CLOCK_MONOTONIC` aligned to the host output refresh rate with `flags = 0`, so WAN RTT does not stall nested compositors or video players |
| `wp_fifo_manager_v1` | v1 | Server-paced FIFO commit barriers kept orthogonal to tearing control and released promptly on pause, unmap, destroy, or disconnect |
| `wp_commit_timing_manager_v1` | v1 | Target commit timestamps with strict timestamp validation (`tv_nsec < 1_000_000_000`) |
| `wp_tearing_control_manager_v1` | v1 | Per-surface async presentation hint forwarded to the host compositor |
| `wp_color_manager_v1` | v1..=v3 | Parametric color descriptions and Windows HDR (`windows_scrgb`, `windows_bt2100`) passthrough intersected with host capabilities (omits raw ICC FDs and 3D LUT baking); Vulkan compute performs GPU HDR-to-SDR tone-mapping (`PQ BT.2020` and `linear scRGB` -> sRGB) for 8-bit SDR pipelines |
| `wp_color_representation_manager_v1` | v1 | Per-surface alpha mode, YCbCr matrix (`Identity`/`BT.709`/`BT.601`), range (`Full`/`Limited`), and chroma location; also applied to `wprsc` hardware-decoded `NV12` DMA-BUF video surfaces |
| `zwp_linux_dmabuf_v1` | v6 (v3 fallback) | Advertised when hardware DRM/EGL/Vulkan readback (`--dmabuf` / `--dmabuf-backend`) or local zero-copy passthrough is active; v6 with `DmabufFeedback` (v3 fallback if local host lacks feedback) |
| `wp_linux_drm_syncobj_manager_v1` | v1 | Explicit DRM syncobj timeline synchronization, advertised alongside DMA-BUF when supported |

### Input, Pointer, IME, Tablet & Idle

| Interface | Version | Notes |
| :--- | :--- | :--- |
| `wp_cursor_shape_manager_v1` | v2 | Named cursor shapes; falls back to xcursor themes on Linux |
| `zwp_pointer_gestures_v1` | v3 | Touchpad swipe, pinch, and hold gestures |
| `zwp_relative_pointer_manager_v1` | v1 | Unaccelerated relative pointer motion deltas |
| `zwp_pointer_constraints_v1` | v1 | Locked and confined pointers (releasable locally via `--ungrab-chord`) |
| `wp_pointer_warp_v1` | v1 | Programmatic pointer warping within a focused surface |
| `zwp_keyboard_shortcuts_inhibit_manager_v1` | v1 | Keyboard shortcut grab bridged to host with local `--ungrab-chord` escape/restore |
| `zwp_xwayland_keyboard_grab_manager_v1` | v1 | XWayland keyboard grab bridged through `wprsc`'s shortcuts-inhibit and `--ungrab-chord` |
| `zwp_text_input_manager_v3` / `zwp_text_input_manager_v1` | v1 / v1 | Client-side IME preedit, commit string, surrounding text, and cursor rectangle (v1 translated onto the host v3 bridge for legacy clients) |
| `zwp_tablet_manager_v2` | v2 | Drawing tablets, styluses, pads, rings, strips, and dials |
| `zwp_idle_inhibit_manager_v1` | v1 | Per-surface idle / screensaver inhibition forwarded to host |
| `ext_idle_notifier_v1` | v2 | User idle notifications (`get_idle_notification` and v2 `get_input_idle_notification`) |

### Clipboard & Selection

| Interface | Version | Notes |
| :--- | :--- | :--- |
| `zwp_primary_selection_device_manager_v1` | v1 | Middle-click primary selection |
| `ext_data_control_manager_v1` | v1 | Background clipboard/primary-selection managers (e.g. `wl-copy`/`wl-paste`) |
| `zwlr_data_control_manager_v1` | v2 | Legacy wlroots data-control protocol (`wprsc` also binds host `ext_data_control_v1` / `zwlr_data_control_v1` when available for unfocused clipboard sync) |

### Intentionally Unsupported Protocols

`wprs` intentionally does not implement several Wayland protocols on `wprsd` that conflict with rootless remoting or security isolation:

- `ext_image_copy_capture_v1` / `ext_foreign_toplevel_list_v1`: privileged screen-capture and taskbar introspection protocols. `wprsd` is a non-compositing transpositor without a local composited desktop scene or host window list, and exposing host screen capture to remote applications breaks isolation.
- `zwlr_virtual_pointer_v1` / `zwp_virtual_keyboard_v1`: privileged synthetic input injection protocols. Bridging remote synthetic input onto the local host compositor is unsafe and outside rootless application remoting.
- `zwlr_layer_shell_v1` / `ext_session_lock_v1`: desktop-shell panels, wallpapers, and lockscreens belong to the local host compositor. For full desktop environments that use layer-shell, run a nested Wayland compositor via [Full Remote Desktop Mode](#full-remote-desktop-mode) (the nested compositor implements layer-shell internally). `wprsc` observes local host lock state via D-Bus (`logind` / `ScreenSaver`) to pause frame updates and suppress input while locked.
- `zwp_input_method_v2`: privileged compositor-side IME daemon protocol. Remote applications use client-side `zwp_text_input_v3` / `zwp_text_input_v1`, while the local host compositor owns the IME daemon.
- `wp_drm_lease_v1`: direct physical DRM connector or VR-headset leasing cannot be remoted over a network transport.
- Server-side `wp_security_context_v1`: depends on local sandbox/container PID and cgroup identity attached to a dedicated listening socket; `wprsd` runs as a single user-session transpositor. (On the client side, `wprsc --secctx <APP_ID>` connects to the local host compositor through a `wp_security_context_v1` sandbox.)

## XWayland, DMA-BUF & Vulkan Video

### XWayland

`wprsd` selects an XWayland backend via `--xwayland` (or `xwayland` in `wprsd.ron`), defaulting to `xwayland-xdg-shell` with automatic free X11 display selection (override with `--xwayland-display <NUM>`):

- `xwayland-xdg-shell` (default): built-in rootless bridge translating X11/XWayland surfaces, clipboard, and drag-and-drop into standard `xdg_shell` surfaces (same architectural model as [xwayland-proxy-virtwl](https://github.com/talex5/wayland-proxy-virtwl#xwayland-support)). `wprsd` pre-binds the X11 listening sockets with an isolated `Xauthority` file and launches `xwayland-xdg-shell` lazily on first X11 client connection via `-listenfd`. Key capabilities include `zwp_linux_dmabuf_v1` (v3..=v5) and `wp_linux_drm_syncobj_manager_v1` explicit-sync bridging, `wp_viewporter` + `wp_fractional_scale_manager_v1` HiDPI scaling, `_GTK_FRAME_EXTENTS` client-shadow geometry handling, and `_XSETTINGS_S0` + root `RESOURCE_MANAGER` `Xft.*` (`Xft.antialias`, `Xft.hinting`, `Xft.hintstyle`, `Xft.rgba`, `Xft.lcdfilter`, `Xft.dpi`) font rendering sync.
- `xwayland-satellite`: external XWayland rootless bridge.
- `disabled`: disables managed XWayland inside `wprsd`.

To keep X11 applications alive across `wprsd` restarts, set `--xwayland=disabled` (or `xwayland: Disabled` in `wprsd.ron`) and run `xwayland-xdg-shell` as a standalone reconnectable user service via [xwayland-xdg-shell.service](xwayland-xdg-shell.service) (or `xwayland-xdg-shell --auto-reconnect`, selecting `wprsd`'s socket via `--wayland-display` or `WAYLAND_DISPLAY`). In `--auto-reconnect` mode, `xwayland-xdg-shell` retains surface contents and window state while `wprsd` restarts and re-materializes surviving X11 windows automatically.

### DMA-BUF, Vulkan Compute & Vulkan Video

`wprsd` controls GPU buffer support via `--dmabuf` / `--dmabuf-backend {auto,on,gles,vulkan,off}` (default `auto`) and `--drm-render-node <PATH>` (requires the default `dmabuf` Cargo feature on `wprsd`, plus opt-in `--features vulkan` for Vulkan compute and Vulkan Video):

- EGL/GLES readback (`gles`, or `auto`/`on` without Vulkan): hardware-accelerated remote applications render into `zwp_linux_dmabuf_v1` buffers on the remote DRM render node with optional `wp_linux_drm_syncobj_manager_v1` explicit sync; `wprsd` waits on syncobj timelines and reads back frames via headless EGL/GLES into `speshka`/AV1. With `--dmabuf auto`, headless servers without a usable render node fall back cleanly to `wl_shm`; `--dmabuf on`, `--dmabuf gles`, and `--dmabuf vulkan` fail loudly if the requested backend cannot initialize.
- Vulkan compute pipeline (`crates/wprsd/src/server/vulkan/`, opt-in `--features vulkan`, default off): dynamically loads `libvulkan.so.1`, matches the selected DRM render node, maintains per-surface VRAM shadows, and runs precompiled SPIR-V compute shaders (`crates/wprsd/src/server/vulkan/shaders/`):
  - Coarse motion estimation (`downsample_luma8`, `coarse_me_vote`, `me_refine_and_plan`) and indirect VRAM `CopyRect` shifting (`copy_rect_shift`) before diffing.
  - Keyed 128-bit GPU-native tile hashing (Chaskey-12 with per-session CSPRNG key and 1-bit domain separation from CPU `AEGIS-128X2`) paired with a `320 KiB` (`16,384`-slot) open-addressed VRAM `ServerTileCache` mirror, plus `128x128` quadrant diff/scan (`diff_and_scan`) and `vkCmdDispatchIndirect` compacted dirty-tile staging (`pack_dirty_tiles`) so clean frames transfer 0 pixel bytes and partial edits transfer only dirty pixels.
  - 10-bit RGB and FP16 (`ABGR16161616F`/`XBGR16161616F`) direct `SAMPLED` (`sampler2D`) DMA-BUF import with deterministic spatial Interleaved Gradient Noise (IGN) dithering and GPU HDR-to-SDR tone-mapping (`PQ BT.2020` and `linear scRGB` -> sRGB) driven by `wp_color_management_v1` metadata.
  - `bgra_to_nv12` BT.709 color conversion with optional 2x box downscale, coded-extent edge replication, GPU linear-light SharpYUV chroma refinement, and zero-extra-read `r8i` text-edge delta-QP map generation.
- Vulkan Video hardware encode (`wprsd --features vulkan`) and decode (`wprsc --features vulkan`, Linux):
  - On the server, when the matched GPU exposes `VK_QUEUE_VIDEO_ENCODE_BIT_KHR` (`VK_KHR_video_encode_{av1,h265,h264}` negotiated in `AV1 > H.265 > H.264` priority order), `wprsd` feeds `bgra_to_nv12` and its GPU text-edge delta-QP map directly into hardware video encode, packs strictly disjoint dirty quadrants outside a video sub-rect as mixed-window `TextSafe` lossless overlay tiles, reads idle lossless `speshka` refreshes directly from the VRAM shadow, and falls back automatically to CPU SVT-AV1 or EGL/GLES readback on failure.
  - On the client (`crates/wprsc/src/video/`), `wprsc --features vulkan` probes host `zwp_linux_dmabuf_v1` `DRM_FORMAT_NV12` modifiers and `main_device`, probes hardware `VK_KHR_video_decode_{av1,h265,h264}` queues via dynamically loaded `libvulkan.so.1`, decodes frames into exported `NV12` DMA-BUF `wl_buffer`s tagged with `wp_color_representation_v1` matrix/range/chroma metadata and `wp_viewport` cropping/upscaling (direct attach for full-surface video, or a synchronized click-through `wl_subsurface` for mixed-window sub-rect video), and falls back cleanly to CPU `rav1d` + `wl_shm` when hardware decode is unavailable or fails.
  - Real-GPU and Lavapipe validation smoke testing is provided by [scripts/vulkan_video_smoke.sh](scripts/vulkan_video_smoke.sh) (Khronos Validation + Synchronization Validation, optional `--asan`, `--mpv`, `--require-gpu`) and the manual self-hosted runner workflow [.github/workflows/vulkan-video-gpu.yml](.github/workflows/vulkan-video-gpu.yml).
- Direct local Unix sockets (zero-copy passthrough): when `wprsd` and `wprsc` run on the same Linux kernel over a direct local Unix socket, `wprsc` advertises the local compositor's DMA-BUF and syncobj capabilities and `wprsd` passes DMA-BUF and DRM syncobj file descriptors straight through via `SCM_RIGHTS` without CPU readback or pixel compression.

## Installation, Building & Usage

`wprs` supports Linux on `x86_64` (SSE2 through AVX-512) and `aarch64` (NEON), plus `wasm32-unknown-unknown` (`simd128`) for the browser client.

### Building from Source

The Rust toolchain version is pinned in [rust-toolchain.toml](rust-toolchain.toml).

```bash
cargo build --profile=release-lto  # or --release; debug builds are too slow for interactive use
```

Linux build and runtime dependencies:

- Native crates (`wprsc`, `wprsd`, `xwayland-xdg-shell`, `wprs-shadow`): `libxkbcommon-dev`, `libwayland-dev`, `cmake`, `pkg-config`, and `nasm` (on `x86`/`x86_64` only, for bundled `libjpeg-turbo` SIMD).
- Optional runtime components: `libegl1` + `libgles2` (remote DMA-BUF readback), `libvulkan1` (optional Vulkan compute DMA-BUF diff/pack and Vulkan Video hardware encode/decode with `--features vulkan`), `pipewire` + `xdg-desktop-portal` (`wprs-shadow`), `xorg-xwayland` (X11 apps), `xdg-utils` (default `wprs-open` URL opener), `python3` + `openssh-client` (`wprs` launcher).

### macOS Client (Wawona & CoreAudio, Experimental)

The Wayland client (`wprsc`), native CoreAudio client (`audiofwd`), and launcher (`wprs`) include experimental macOS support for running against a macOS Wayland compositor such as Wawona (`wprsd` and `audiofwdd` remain Linux-only). This support is cross-compile checked locally for `aarch64-apple-darwin` and CI-tested on `macos-latest` (`speshka`, `wprs-protocol`, `audiofwd`, and `wprs`), and has **not** been tested on physical macOS hardware.

```bash
brew install cmake pkg-config libxkbcommon
cargo build --manifest-path audiofwd/Cargo.toml --release --bin audiofwd
```

Building `wprsc` on macOS currently requires applying a single Apple `pipe(2)` + `FD_CLOEXEC` patch to `smithay-client-toolkit 0.21.1` (replacing Linux-only `rustix::pipe::pipe_with(PipeFlags::CLOEXEC)` in `src/data_device_manager/data_offer.rs` and `src/primary_selection/offer.rs`) until upstream `Smithay/client-toolkit#476` is released.

On macOS, `wprsc` and `wprs` fall back to a private `0700` per-user runtime directory at `$TMPDIR/wprs-<uid>` when `XDG_RUNTIME_DIR` is unset (shortening hashed socket names and moving OpenSSH `ControlPath` under `/tmp` when needed to stay within Darwin's 103-byte `sun_path` cap), `wprsc` uses unlinked file-backed SHM pools with APFS `F_PREALLOCATE`/`F_PUNCHHOLE` reclamation, falls back to a built-in SHM cursor when neither `wp_cursor_shape_v1` nor xcursor themes are available, opens URLs with `open`, and shares `CLOCK_MONOTONIC` AV lip-sync shm with `audiofwd`. `audiofwd` defaults to native macOS CoreAudio (`--backend auto|coreaudio`) with live HAL + AudioQueue output latency reporting and opt-in `--mic` capture. `wprs` supervises detached `wprsc` and `audiofwd` processes directly without `systemd-run`.

Useful Cargo features:

| Feature | Crate(s) | Default | Description |
| :--- | :--- | :--- | :--- |
| `av1` | `wprsd`, `wprsc`, `wprs-replay` | On | SVT-AV1 encoding (`wprsd`) and `rav1d` decoding (`wprsc`, `wprs-replay`) |
| `rav1d-asm` | `wprsc`, `wprs-replay` | On | Hand-written `rav1d` SIMD assembly (disable with `--no-default-features --features av1`) |
| `dmabuf` | `wprsd` | On | Headless DRM/EGL/GLES DMA-BUF readback backend |
| `vulkan` | `wprsd`, `wprsc` | Off | Headless Vulkan 1.2+ compute VRAM diff/scan/pack and zero-copy Vulkan Video hardware encode (`wprsd`) and decode to exported `NV12` DMA-BUF (`wprsc`) (`AV1`, `H.265`, `H.264`; `libvulkan.so.1` loaded dynamically; falls back to CPU SVT-AV1/`rav1d` and EGL/GLES/`wl_shm`) |
| `dbus` | `wprsc`, `xwayland-xdg-shell` | On | Host lock-state monitoring (`logind`/`ScreenSaver`), `wprs-tray` applet, and XSettings portal watching |
| `quic` | `wprs-protocol`, `wprsd`, `wprsc`, `audiofwd` | Off | `iroh` QUIC transport (`quic://...` in `wprs`; `wprs/audio/1` in `audiofwd`) |
| `tracy`, `tracy-allocator` | `wprs-protocol`, `wprsd`, `wprsc`, `xwayland-xdg-shell` | Off | [Tracy](https://github.com/wolfpld/tracy) frame/span and heap-allocation profiling |

Minimal builds without AV1, DMA-BUF, or D-Bus work with `--no-default-features` (for example, `cargo build --profile=release-lto --no-default-features`).

### Packaging

- Debian/Ubuntu: build a `.deb` (requires `rustup`/Cargo matching `rust-toolchain.toml`, since distro `rustc` is older):
  ```bash
  dpkg-buildpackage --sanitize-env -us -uc -b -d -rfakeroot
  ```
- Docker: build the `.deb` inside a container (default `BASE_IMAGE=debian:trixie`):
  ```bash
  docker build . -t wprs
  # Or target another base image:
  docker build --build-arg BASE_IMAGE=ubuntu . -t wprs
  docker run --user "$(id -u):$(id -g)" -v "$(pwd):/deb" --rm wprs:latest bash -c "cp *.deb /deb/"
  ```
- Arch Linux (AUR): available as [`wprs-git`](https://aur.archlinux.org/packages/wprs-git) (see [PKGBUILD](PKGBUILD)).

The Debian package and `PKGBUILD` install the native binaries (`wprs`, `wprs-portable-session`, `wprsd`, `wprsc`, `wprs-open`, `wprs-replay`, `wprs-shadow`, `wprs-tray`, `xwayland-xdg-shell`, `audiofwd`, `audiofwdd`, `fidofwd`, `fidofwdd`, `shellfwd`, `shellfwdd`), user systemd units (`audiofwdd.socket`, `audiofwdd.service`, `shellfwdd.socket`, `shellfwdd.service`, `wprsd.socket`, `wprsd.service`, `wprs-desktop.service`, `wprs-shadow.service`, `wprs-tray.service`, `xwayland-xdg-shell.service`, disabled by default via [debian/50-wprsd.preset](debian/50-wprsd.preset)), system systemd units (`fidofwdd.socket`, `fidofwdd.service`, disabled by default via [debian/50-fidofwdd.preset](debian/50-fidofwdd.preset) and not enabled or started on install), `fidofwd/udev/71-fidofwd.rules`, and `wprs-portable.desktop`. Web binaries/assets are built separately.

### Systemd Socket Activation & Reconnect

On the remote host, install and enable `wprsd.socket` (on-demand socket activation) or `wprsd.service` (always running):

```bash
mkdir -p ~/.config/systemd/user
cp wprsd.service wprsd.socket ~/.config/systemd/user/
loginctl enable-linger
systemctl --user daemon-reload

# Start wprsd on demand on first connect:
systemctl --user enable --now wprsd.socket
# Or keep wprsd running eagerly (also activates wprsd.socket):
systemctl --user enable --now wprsd.service
```

(See the commented snippet in [wprsd.socket](wprsd.socket) if you also want systemd to pre-bind `wprs-0` via a separate `wayland` socket unit.)

Key reconnect behaviors:

- Auto-reconnect and in-place window preservation: `wprsc` reconnects automatically by default (`--auto-reconnect`, exponential backoff `200 ms` to `5 s`; disable with `--no-auto-reconnect`). While reconnecting to the same `wprsd` instance, existing host windows stay in place dimmed instead of closing and re-opening.
- Client displacement: by default (`wprsc --force` and `wprsd --force-disconnect`), a newly attaching client cleanly displaces an existing client. Opt out with `--no-force` on `wprsc` or `--no-force-disconnect` on `wprsd`.
- Optional tray status applet: install and enable [wprs-tray.service](wprs-tray.service) on your local Linux desktop to inspect and control active sessions from a StatusNotifierItem tray icon.

### `wprs` Launcher Usage

`wprs` accepts either `<destination> <subcommand>` or `<subcommand> <destination>`:

```bash
# Launch an application on a remote host (sets up tunnel, starts wprsc, runs app)
wprs <remote_host> run <application> [args...]

# Attach to an existing remote session without launching a new app
wprs <remote_host> attach

# Attach over QUIC (one-shot SSH bootstrap, auto-falls back to SSH if UDP is blocked)
wprs --quic <remote_host> attach           # or --transport=auto

# Connect directly to a local wprsd without SSH (also accepts 127.0.0.1, ::1, or local hostname)
wprs localhost attach
wprs localhost run <application>

# Connect to a direct transport endpoint (unix://, tcp://, vsock://, quic://)
wprs unix:///run/user/1000/wprs.sock attach

# Detach local client(s) while leaving remote apps running
wprs <remote_host> detach
wprs detach --all

# Inspect sessions, live telemetry, and client logs
wprs list
wprs info [<remote_host>] [--json] [--watch [1.0]]
wprs logs [-f] [-n 100] <remote_host>

# Control a live session (compression mode, tracing filter, heatmap overlay, fullscreen, wire recording)
wprs ctl <remote_host> mode hybrid --quality 85 --subsamp 420
wprs ctl <remote_host> log-level info,wprsd::server=debug --daemon both
wprs ctl <remote_host> debug-overlay toggle
wprs ctl <remote_host> fullscreen toggle
wprs ctl <remote_host> record-wire start /tmp/session.wprst

# Export remote .desktop entries into local application launchers
wprs export-apps <remote_host> --list

# Restart remote wprsd
wprs <remote_host> restart-wprsd
```

Notable launcher behaviors:

- Supervision: uses `systemd-run --user` when a systemd user session is available, falling back to detached background processes logging to `$XDG_STATE_HOME/wprs/` (`~/.local/state/wprs/`).
- GTK portals: `wprs run` sets `GTK_USE_PORTAL=0` and appends `no-portals` to `GDK_DEBUG` by default so GTK file dialogs open inside the `wprs` session instead of on another display (`--disable-gtk-portals=false` disables this).
- SSH agent refresh: when `SSH_AUTH_SOCK` is forwarded, `wprs` refreshes a stable `<remote_runtime_dir>/wprs-ssh-auth.sock` symlink for long-lived remote sessions.
- Visual host identification: distinguish remote windows using `--title-prefix`, `--title-prefix-hostname`, `--title-prefix-fqdn`, or `wprsc` flags `--border-color`, `--border-width`, and `--icon-badge-color`.
- Host security-context sandboxing: pass `wprsc --secctx <APP_ID>` to connect to the local host compositor through a `wp_security_context_v1` sandbox tagged with `<APP_ID>`.

### URL Opening, OAuth Loopback Forwarding & File Drag-and-Drop

- Local browser URL opening (`wprs-open`): set `BROWSER=wprs-open` on the remote host and enable `wprsc --allow-open-url=true` (optionally customizing `--open-url-command`). By default (`--allow-open-url-loopback=true`), `wprsc` detects loopback `redirect_uri` / callback URLs in OAuth flows and opens a temporary encrypted reverse tunnel back to the remote host so browser-based OAuth logins complete seamlessly.
- Cross-machine file drag-and-drop: opt in with `wprsc --allow-file-dnd=true` to stream dragged local/remote files over the `wprs` connection with staged temp files (clamped to Copy-only).

### Configuration Files & System Tuning

- Launcher config (JSON): `$XDG_CONFIG_HOME/wprs/wprs.json` (default `~/.config/wprs/wprs.json`, override with `--config-file <PATH>`).
- Daemon/client configs (RON): `$XDG_CONFIG_HOME/wprs/{wprsd,wprsc,xwayland-xdg-shell}.ron`. Generate defaults with:
  ```bash
  mkdir -p ~/.config/wprs
  wprsc --print-default-config-and-exit=true > ~/.config/wprs/wprsc.ron
  wprsd --print-default-config-and-exit=true > ~/.config/wprs/wprsd.ron
  ```
- Framerate: `wprsd --framerate` defaults to `60`; set `--framerate auto` (or `framerate: Auto` in `wprsd.ron`) to track the maximum connected host output refresh rate (clamped `30..=240` Hz).
- Linux socket buffers: increasing Linux kernel socket buffer limits (see [Arch Wiki sysctl tuning](https://wiki.archlinux.org/title/sysctl#Increase_the_memory_dedicated_to_the_network_interfaces)) improves throughput on high-BDP SSH links.

## Companion Forwarders

Three standalone Rust companion workspaces forward peripherals and desktop shell services over SSH `-L` Unix sockets alongside `wprs`:

- [`fidofwd`](fidofwd/README.md) (`fidofwdd` + `fidofwd`): forwards physical local USB/NFC FIDO2/U2F security keys to remote Linux apps (browsers, `ssh-keygen`, `libfido2`) via `/dev/uhid` with a hardcoded 34-byte FIDO-only HID descriptor, `SO_PEERCRED`-enforced `0600` `/dev/hidrawN` isolation, a strict CTAPHID/CTAP2 command allowlist, and a local Wayland `rpId` touch confirmation prompt.
  - Opt in via `wprs --fido-forwarding=true <remote_host> attach` (or `"fido_forwarding": true` in `wprs.json`).
- [`audiofwd`](audiofwd/README.md) (`audiofwdd` + `audiofwd`): captures remote audio from a persistent PipeWire/PulseAudio null sink (`audiofwd_sink`), streams low-latency stereo Opus (`10 ms` or `20 ms`) with DTX silence suppression, in-band FEC, and an adaptive jitter buffer (plus optional `--av-sync-shm` lip-sync with `wprsc` and optional `--features quic` transport), and supports opt-in reverse mono VoIP microphone forwarding (`audiofwd_mic`, default `30` kbps).
  - Playback is enabled by default in `wprs` for SSH destinations (`--audio-forwarding=false` disables); microphone capture is disabled by default (`--mic-forwarding=true` opts in).
- [`shellfwd`](shellfwd/README.md) (`shellfwdd` + `shellfwd`): forwards remote desktop notifications (`org.freedesktop.Notifications`), syncs local light/dark/high-contrast desktop appearance and font rendering (`org.freedesktop.portal.Settings` plus Fontconfig overlay), and optionally proxies remote system-tray icons (`org.kde.StatusNotifierItem` + `com.canonical.dbusmenu`).
  - Opt in via `wprs --shell-forwarding=true [--shell-tray=true] [--shell-theme=false] <remote_host> attach`.

## Full Remote Desktop Mode

When you want a full desktop environment (window manager, panels, notifications, lockscreen) instead of rootless windows, `wprs` launches a nested Wayland compositor inside `wprsd` managed by the persistent user unit [wprs-desktop.service](wprs-desktop.service):

```bash
# Auto-detect and start/attach to a persistent nested desktop (fullscreen, empty title prefix, shortcut inhibit on by default)
wprs <remote_host> desktop

# Choose a specific compositor and automatically match the local monitor count
wprs <remote_host> desktop --de=sway --outputs=auto

# Run windowed instead of fullscreen
wprs <remote_host> desktop --no-fullscreen

# Stop the persistent nested desktop without stopping wprsd
wprs <remote_host> desktop --stop
```

- Supported nested compositors (`--de`): `auto` (default, probes in order), `sway`, `labwc`, `plasma`, `gnome`, `niri`, and `weston`. Persistent defaults can also be configured in `~/.config/wprs/desktop.env` (`WPRS_DESKTOP_DE`, `WPRS_DESKTOP_OUTPUTS`, `WPRS_DESKTOP_MIRROR_OUTPUTS`, `WAYLAND_DISPLAY`).
- Multi-monitor pinning, hotplug, and restore: `--outputs=auto` matches the attached client's live `wl_output` count (`WprscInfo.output_count`, with `wlr-randr` / DRM sysfs fallbacks). On reconnect or client switching, `wprsd` reconciles `wl_output` globals atomically (updating matching monitors in place without churn and advertising replacement outputs before pruning stale ones on `OutputEvent::SyncComplete`). For `--de=plasma` (unless an explicit integer `--outputs=N` is passed), `wprs` sets `KWIN_WAYLAND_MIRROR_HOST_OUTPUTS=1` alongside `--output-count N`: patched KWin builds dynamically add, resize, reposition, and remove nested fullscreen outputs live without restarting the session (falling back to `--output-count N` on unpatched upstream KWin). When `--fullscreen` is enabled without host `xdg_session_manager_v1` placement restore, `wprsc` pins toplevels deterministically across host monitors in spatial layout order (`set_fullscreen(Some(&output))`). On compositors that support `xdg_session_manager_v1` / `xx_session_manager_v1`, saved per-monitor placement is preserved across detach/reattach.
- Fullscreen, keyboard-grab escape, and standby: `wprs desktop` defaults to `--fullscreen`, an empty `--title-prefix=`, and `--inhibit-shortcuts` (toggle fullscreen live with `wprs ctl <dest> fullscreen [on|off|toggle]`, or pass `--no-fullscreen`). Press `--ungrab-chord` (default `ctrl+alt+shift+g`; also accepts `<mods>+<key>`, `right-ctrl-double-tap`, `double-tap:<key>`, or `none`/`off`) to toggle grab release without leaking keystrokes to the remote desktop (`[grabbed]` / `[ungrabbed]` title indicator). Pass `--standby-on-displace` to `wprsc` (with optional `--on-displace-command`) to park cleanly in idle standby when displaced by a remote client instead of exiting, reclaiming automatically on host unlock or via `wprs ctl <dest> reattach`.
- Portable local `labwc` workstation session: packages install `/usr/share/wayland-sessions/wprs-portable.desktop` and `/usr/bin/wprs-portable-session` (`wprs portable-session`), which launches a minimal `labwc` kiosk shell (stripped WM keybinds, `kanshi`/`swayidle` DPMS integration, `C-A-S-r` reattach, `C-A-S-l` lock, `C-A-S-q` exit) attached to local `wprsd` + `wprs-desktop.service` with `--standby-on-displace` and automatic lock-on-displace / reclaim-on-unlock so you can roam between your local desk and remote machines.

## Live Desktop Shadowing (`wprs-shadow`)

To attach remotely to an already-running local Wayland desktop session (GNOME, KDE Plasma, wlroots, etc.) instead of launching a separate nested compositor, `crates/wprs-shadow` provides `wprs-shadow` (paired with [wprs-shadow.service](wprs-shadow.service) and `wprs <remote_host> shadow`).

`wprs-shadow` negotiates `org.freedesktop.portal.ScreenCast` and `org.freedesktop.portal.RemoteDesktop`, receives PipeWire video streams (loading `libpipewire-0.3.so.0` dynamically via `dlopen`, forwarding DMA-BUF or SHM frames to `wprsd`), and injects remote pointer, keyboard, and touch input back into the live session via EIS (`reis`):

```bash
# First run interactively inside the desktop session to grant portal consent and save a restore_token:
WAYLAND_DISPLAY=wprs-0 wprs-shadow

# Attach remotely (starts/reuses wprs-shadow.service or detached wprs-shadow on the remote host):
wprs <remote_host> shadow
wprs <remote_host> shadow --no-fullscreen --no-input   # windowed, view-only ScreenCast
wprs <remote_host> shadow --stop                       # stop wprs-shadow without stopping wprsd
```

Key `wprs-shadow` behaviors and options:

- Persistent portal `restore_token`: tokens are saved atomically with mode `0600` under `$XDG_STATE_HOME/wprs/shadow-tokens/<desktop>.token` (default `~/.local/state/wprs/shadow-tokens/<desktop>.token`, `0700` directory), scoped by `XDG_SESSION_DESKTOP` (falling back to `XDG_CURRENT_DESKTOP`, or overridden via `--session-desktop <NAME>`) so GNOME and KDE sessions on the same home directory do not clobber each other. Override or manage tokens with `--restore-token-file <PATH>`, `--no-restore-token`, `--reset-token`, and `--no-interactive` (used by `wprs-shadow.service` so background starts fail loudly instead of hanging on a consent dialog).
- Capture and input options: `--wayland-display <NAME>` (defaults to `$WAYLAND_DISPLAY`), `--cursor-mode <metadata|embedded|hidden>` (default `metadata`), `--fixed-fps <FPS>` (requests fixed `N/1` capture instead of variable `0/1`, useful for KWin half-speed animation workarounds), `--no-input` (read-only `ScreenCast` without `RemoteDesktop`/EIS), `--clipboard` / `--enable-clipboard` (opt-in `org.freedesktop.portal.Clipboard`, off by default), `--allow-cross-gpu-dmabuf` (default off), and `--log-level <error|warn|info|debug|trace>`.
- Systemd integration: [wprs-shadow.service](wprs-shadow.service) loads optional overrides from `~/.config/wprs/shadow.env` and `$XDG_RUNTIME_DIR/wprs-shadow.env` and runs `/usr/bin/wprs-shadow --no-interactive`.

## Browser Client

The browser stack (`crates/wprsc-web`, `crates/wprs-web-proxy`, `crates/wprs-web-session`) lets any modern desktop browser attach to `wprsd` with no native client install, making it suitable for Windows, macOS, X11, or locked-down workstations.

### Building the Web Stack

Install the `wasm32-unknown-unknown` target, `clang` + `llvm-ar` (to compile C `libzstd 1.6.0` for `wasm32`; no `ruzstd`), and TypeScript (`tsc`), build the browser bundle, and compile the proxy/session binaries with the bundle embedded:

```bash
rustup target add wasm32-unknown-unknown
npm ci --prefix crates/wprsc-web/web --ignore-scripts
./crates/wprsc-web/build_web.sh

# Embed the bundle into wprs-web-proxy at compile time:
WPRS_WEB_DIST_DIR=crates/wprsc-web/web/dist \
  cargo build --profile=release-lto -p wprs-web-proxy -p wprs-web-session
```

[crates/wprsc-web/build_web.sh](crates/wprsc-web/build_web.sh) compiles `wprsc-web` with `-C target-feature=+simd128` (enabling `speshka`'s `wasm32` `simd128` `RowKernel`, C `libzstd 1.6.0`, and `zune-jpeg`) and runs `wasm-opt -O4` when Binaryen is on `PATH`. Alternatively, pass `--static-dir <DIR>` to `wprs-web-proxy` at runtime to serve an external bundle directory without recompiling.

### Single-User Mode & Zero-Install SSH Tunneling

For a single user, run `wprs-web-proxy` directly or via [wprs-web-proxy.service](wprs-web-proxy.service) (listens on `127.0.0.1:8080` by default; customize via `$WPRS_WEB_PROXY_ARGS` in `~/.config/wprs/web-proxy.env`):

```bash
# Shared-token login (supports auto-login via https://.../#token=<secret>, stripped from URL)
wprs-web-proxy --auth=token --token-file ~/.config/wprs/web.token --auto-start-desktop

# Local-only with SSH tunnel authentication (no second login prompt)
wprs-web-proxy --auth=none --auto-start-desktop
```

Authentication modes (`--auth`):

- `pam` (default): Linux-PAM login using `--pam-service` (default `wprs-web`).
- `token`: constant-time comparison against `--token-file <PATH>` (supports `#token=...` URL hash auto-login).
- `none`: disables HTTP authentication (only use when bound to `127.0.0.1` behind SSH port forwarding or an authenticating reverse proxy).

For zero-install access from Windows, macOS, or X11, forward port `8080` over SSH and open `http://localhost:8080`:

```bash
ssh -L 8080:127.0.0.1:8080 user@remote-host
```

Browsers treat `http://localhost` and `http://127.0.0.1` as a Secure Context, enabling WebGPU, WebCodecs video/Opus, `AudioWorklet`, `SharedArrayBuffer` workers, Async Clipboard, and Keyboard Lock without managing TLS certificates.

### Multi-User Privilege-Separated PAM Service

For shared multi-user Linux hosts, `wprs-web-proxy --multi-user` runs unprivileged as `wprs-web` and delegates PAM login and per-user worker spawning to the privileged `wprs-web-session` daemon over a `0660 root:wprs-web` Unix socket:

```bash
sudo install -m 0755 target/release-lto/wprs-web-proxy /usr/bin/wprs-web-proxy
sudo install -m 0755 target/release-lto/wprs-web-session /usr/bin/wprs-web-session
sudo install -m 0644 wprs-web.sysusers /usr/lib/sysusers.d/wprs-web.conf
sudo install -m 0644 wprs-web.pam /etc/pam.d/wprs-web
sudo install -m 0644 wprs-web-session.socket wprs-web-session.service \
  wprs-web-proxy-system.service /etc/systemd/system/
sudo systemd-sysusers
sudo systemctl daemon-reload
sudo systemctl enable --now wprs-web-session.socket wprs-web-proxy-system.service
```

`wprs-web-session` validates peer UID via `SO_PEERCRED`, forks an isolated per-session leader subprocess (`--session-leader-fd`) for each authenticated user's full PAM lifecycle (`pam_loginuid`, `pam_systemd`, `pam_limits`, avoiding any daemon-wide PAM mutex bottleneck), enforces `--min-uid 1000`, `--allow-root` (off by default), `--max-sessions 64`, `--max-sessions-per-user 4`, and `--session-ttl-secs 86400`, and drops privileges before executing per-user `wprs-web-proxy --worker-fd`. Customize CLI flags via `systemctl edit` drop-ins or environment files `/etc/wprs/web-proxy.env` (`WPRS_WEB_PROXY_ARGS`) and `/etc/wprs/web-session.env` (`WPRS_WEB_SESSION_ARGS`).

### WebTransport, Renderer, Video, Audio & UI Features

- Optional WebTransport (HTTP/3 over QUIC): pass `--wt-listen <ADDR>` to single-user `wprs-web-proxy` (backed by `wtransport`, TLS 1.3-only via `aws-lc-rs` with `X25519MLKEM768` post-quantum key exchange, no `ring`) to bridge 3 reliable bidirectional streams (`Primary`, `Interactive`, `Bulk`) to `wprsd` and unreliable QUIC datagrams to `audiofwdd` (auto-rotating 13-day ECDSA P-256 self-signed certificates when `--tls-cert`/`--tls-key` are not supplied).
- Streaming tile decode and WebGPU VRAM L1 atlas: `wprsc-web` decodes `speshka` frames incrementally on either the main thread or a `SharedArrayBuffer` Web Worker pool. When WebGPU is available, non-cursor surfaces bypass WASM linear-memory pixel buffers using a `4 x 256x256x256` `bgra8unorm` VRAM L1 texture-array atlas (`1,024` slots, `256 MiB` VRAM) with O(1) LRU eviction; adapters exposing `bgra8unorm-storage` execute WGSL compute shaders directly for `Solid`, `Palette`, and opaque non-split `BandRepRow` tiles, falling back to WebGL2 otherwise.
- Display-P3 SDR color management: maps `wp_color_management_v1` surface color descriptions to `"srgb"` or `"display-p3"` canvas presentation when supported by the browser display.
- WebCodecs hardware video decode: probes and advertises `AV1`, `H.265`, and `H.264` in `AV1 > H.265 > H.264` priority order, forwarding encoded video frames zero-copy from WASM linear memory to browser `VideoDecoder`.
- Lazy WebAudio playback and reverse microphone: passing `--audiofwd-socket <PATH>` exposes `/ws-audio` (opened lazily on user gesture, or carried over WebTransport datagrams), playing Opus audio via `AudioDecoder` + `AudioWorklet` (`SharedArrayBuffer` PCM ring) and supporting opt-in reverse microphone capture via `WprsMicProcessor` (`STREAM_MIC`).
- Session launching and window controls: `--auto-start-desktop` starts `--desktop-service` (default `wprs-desktop.service`) on first connect when `wprsd` has zero surfaces; otherwise an empty session shows a landing screen and Apps drawer restricted strictly to server-allowlisted entries (`--allow-de`, `--allow-desktop-app`, `--apps-config`, `--app-desktop-dirs`). Rootless sessions render a window-switcher tab bar; fullscreen mode locks system shortcuts where supported (hover the top edge to reveal the toolbar); Pointer Lock (`Lock Mouse`) supports 3D and relative-pointer apps.

### TLS Termination (`--trust-proxy`) vs Plain HTTP over VPN

For remote browser access beyond `localhost`:

- Native TLS: pass `--tls-cert <PEM>` and `--tls-key <PEM>` to `wprs-web-proxy` (TLS 1.3-only via `tokio-rustls` + `aws-lc-rs` with `X25519MLKEM768` preferred).
- Reverse proxy TLS termination (recommended): terminate HTTPS/WSS in HAProxy or nginx and forward plain HTTP + WebSockets to `wprs-web-proxy --trust-proxy` (honoring `X-Forwarded-Proto` and `X-Forwarded-For` for same-origin validation, `Secure` session cookies, and per-IP rate limiting; requires loopback `--listen` unless `--allow-insecure-trust-proxy` is passed explicitly; add `--allowed-host <HOST>` for additional permitted `Host` headers).
- Plain HTTP over VPN: works out of the box with automatic fallback, but browsers classify non-`localhost` `http://` origins as non-Secure Contexts, disabling several high-performance Web APIs.

`wprs-web-proxy` sends `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` by default (`--no-coop-coep` disables) so `SharedArrayBuffer` works on Secure Contexts.

| Capability | Secure Context (HTTPS or `localhost`) | Plain HTTP (non-`localhost`) |
| :--- | :--- | :--- |
| Renderer | WebGPU (native `bgra8unorm`, VRAM L1 atlas, GPU `CopyRect`, `VideoFrame` blit, Display-P3); WebGL2 fallback | WebGL2 (`.bgra` shader swizzle) |
| Video decode | WebCodecs AV1 / H.265 / H.264 (`VideoDecoder`) | Disabled (`speshka` tiles only) |
| Audio (`/ws-audio` / WebTransport) | WebCodecs Opus + `AudioWorklet` playback and opt-in reverse mic | Unavailable (`Audio N/A`) |
| Tile decode parallelism | `SharedArrayBuffer` Web Worker pool (requires COOP/COEP) | Single-threaded WASM |
| Clipboard | Bidirectional Async Clipboard API (text + PNG) | Local-to-remote paste only (DOM `paste` event) |
| Fullscreen keyboard capture | `navigator.keyboard.lock()` (Chromium; see Firefox note below) | Unavailable |
| Pointer Lock | Supported (on user gesture) | Supported (on user gesture) |

#### Browser Overrides for Plain HTTP over VPN (and Linux WebGPU)

If you access a trusted VPN host over plain HTTP without TLS termination, or if WebGPU is blocklisted on Linux:

- Chromium / Chrome:
  - `chrome://flags/#unsafely-treat-insecure-origin-as-secure`: add the full origin with scheme and port (for example, `http://10.0.0.5:8080`) to restore Secure Context APIs.
  - `chrome://flags/#enable-unsafe-webgpu`: enable WebGPU on Linux systems where the GPU adapter is blocklisted.
- Firefox:
  - `about:config` -> `dom.securecontext.allowlist`: comma-separated hostnames or IP addresses without scheme or port (for example, `10.0.0.5,workstation.vpn`).
  - `about:config` -> `dom.webgpu.enabled`: enable WebGPU on Linux where not yet enabled by default.
  - `about:config` -> `media.hardware-video-decoding.enabled`: ensure hardware video decode is enabled where supported.
  - Fullscreen keyboard shortcuts: Firefox does not implement `navigator.keyboard.lock()`; grant Page Info -> Permissions -> Override Keyboard Shortcuts (or adjust `permissions.default.shortcuts` in `about:config`) to pass shortcuts like `Alt+Tab` or `Ctrl+W` to the remote session.
  - Async Clipboard: Firefox prompts on `readText`/`read` when triggered from a user gesture; `dom.events.asyncClipboard.readText` and `dom.events.asyncClipboard.clipboardItem` control availability on older or hardened profiles.

## Debugging, Benchmarking & Verification

### Runtime & Wayland Debugging

- Wayland wire tracing: run apps with `WAYLAND_DEBUG=1`, pass `wprs --wprsc-wayland-debug=true` / `--command-wayland-debug=true` or `wprsd --xwayland-wayland-debug=true`, or inspect protocol streams with `wayland-debug` and `wlhax`.
- Session status and live logs:
  ```bash
  wprs info --watch 1.0          # live FPS, bandwidth, tile cache, and codec telemetry
  wprs logs -f <destination>     # stream wprsc logs
  wprsd --build-info             # print exact version, schema hash, SIMD tier, and compiled features
  wprs ctl <destination> log-level debug,wprsd::server=trace --target all --daemon both
  ```
- Live tile-mode heatmap overlay: toggle with `wprsc --debug-overlay` or `wprs ctl <dest> debug-overlay toggle`. Unchanged pixels dim while updated regions highlight by encoding (`Solid` cyan, `Palette` green, `AosZstd` blue, `BandRepRow` mint, `BandRepRowDict` indigo, `StripRans` coral red, `Jpeg` amber, `Av1` magenta, `CacheHit` yellow, `CopyRect` aqua outline).
- Wire trace recording and offline replay:
  ```bash
  wprsc --record-wire /tmp/session.wprst
  # Or toggle on a running session:
  wprs ctl <destination> record-wire start /tmp/session.wprst
  wprs ctl <destination> record-wire stop

  # Inspect, benchmark decode, A/B re-encode under different codec/cache settings, or export raw frames:
  wprs-replay inspect /tmp/session.wprst
  wprs-replay decode /tmp/session.wprst
  wprs-replay reencode /tmp/session.wprst --mode hybrid --quality 85 --subsamp 420
  wprs-replay export --output-dir /tmp/frames/ /tmp/session.wprst
  ```
- Offline `speshka` codec inspector: evaluate PNGs, `--sequence` frame directories, or `.wprst` traces for exact tile counts, compression ratios, RGB PSNR, 8x8 BT.709 SSIM, MaxE, tile-mode overlays, and 10x error-diff PNGs:
  ```bash
  cargo run --profile=release-lto -p wprs-replay --example speshka-inspect -- --help
  ```

### Profiling & Benchmarking

- Tracy profiling: build with `--features tracy` (and optionally `--features tracy-allocator` for allocation tracking). Set `TRACY_NO_INVARIANT_CHECK=1` on hosts or VMs without an invariant TSC.
- Criterion compression and serialization benchmarks:
  ```bash
  # Compare both wall-clock speed and native CompressedBytes wire-byte ratios against a real screenshot corpus:
  WPRS_BENCH_IMAGE_DIR=/path/to/pngs cargo bench -p wprs-e2e --bench image_compression -- --save-baseline before
  WPRS_BENCH_IMAGE_DIR=/path/to/pngs cargo bench -p wprs-e2e --bench image_compression -- --baseline before
  ```
  Supports `WPRS_BENCH_1T=1`, `WPRS_BENCH_THREADS=N`, `WPRS_BENCH_ENC_THREADS=N`, `WPRS_BENCH_DEC_THREADS=N`, and `WPRS_BENCH_SUMMARY_TSV` / `WPRS_BENCH_SUMMARY_CSV`. See [docs/rejected-optimizations.md](docs/rejected-optimizations.md) for previously benchmarked dead ends and micro-architectural notes.
- Micro-architecture and codegen checks:
  - `cargo test --workspace --locked --release --test asm_invariants` verifies SIMD assembly invariants (`crates/wprsc/tests/asm_invariants.rs` and `crates/wprsd/tests/asm_invariants.rs`).
  - `crates/speshka/tests/wasm_invariants.rs` verifies `wasm32` SIMD and binary-size invariants; `speshka` also includes guard-page out-of-bounds and `proptest` SIMD equivalence tests.
  - Use `llvm-mca` on hot SIMD kernels and `valgrind --tool=cachegrind --branch-sim=yes` for cache and branch-misprediction profiling.

### Verification, Sanitizers & Fuzzing

Every check below is mirrored in [.github/workflows/presubmit.yml](.github/workflows/presubmit.yml) and [.github/workflows/nightly.yml](.github/workflows/nightly.yml) (plus manual GPU validation in [.github/workflows/vulkan-video-gpu.yml](.github/workflows/vulkan-video-gpu.yml)):

- WLCS Wayland conformance suite (`wlcs/`, requires the `wlcs` package; `wlcs` presubmit job and Clang `libclang_rt.asan` `wlcs-asan` nightly job; [wlcs/excluded_tests.txt](wlcs/excluded_tests.txt) documents upstream WLCS 1.8.1 and proxy-boundary exclusions):
  ```bash
  cargo build --manifest-path wlcs/Cargo.toml --locked --release
  cargo test --manifest-path wlcs/Cargo.toml --locked --release
  ./wlcs/run_wlcs.sh
  ```
- Stateright distributed protocol model checking and Wayland XML host oracle (`crates/wprs-e2e/tests/protocol_models/`: 10 `Model` implementations across 9 test modules verifying 525,875 unique states across surface/subsurface/popup lifecycles, seat focus/grabs, selection/DnD, frame backpressure/presentation, lockstep tile-cache WAL reconnect, syncobj passthrough/fallback, multi-client isolation, XWayland reconnect, and web decode ordering; `stateright` presubmit job):
  ```bash
  cargo test -p wprs-e2e --locked --no-default-features --lib -- wayland_oracle
  cargo test -p wprs-e2e --locked --no-default-features --release --test protocol_models -- --nocapture
  ```
- Stateful E2E Wayland protocol-contract fuzzer (`crates/wprs-e2e/tests/e2e/protocol_fuzzer.rs`, 5 tests asserting zero `WaylandHostOracle` errors across `RemoteApp <-> wprsd <-> wprsc <-> MockHost`; override default CI counts with `WPRS_PROTOCOL_FUZZ_SEEDS` and `WPRS_PROTOCOL_FUZZ_STEPS`):
  ```bash
  WPRS_PROTOCOL_FUZZ_SEEDS=64 WPRS_PROTOCOL_FUZZ_STEPS=100 \
    cargo test -p wprs-e2e --locked --test e2e protocol_fuzzer::
  ```
- Kani bounded model checking (198 `#[kani::proof]` harnesses across 8 crates: `speshka` 52, `wprsd` 48, `wprs-protocol` 32, `wprsc` 30, `fidofwd` 12, `audiofwd` 11, `wprs-web-proxy` 7, `shellfwd` 6; run in 3 parallel shards `speshka-tile-cache`, `core`, and `wayland-video-companions` in `presubmit.yml`):
  ```bash
  for crate in speshka wprs-protocol wprs-web-proxy wprsc wprsd; do
    cargo kani -Z stubbing -p "$crate" --no-default-features --lib -j --output-format terse
  done
  cargo kani -Z stubbing -p wprsc --no-default-features --features vulkan --lib --harness vulkan_decode --harness bitstream -j --output-format terse
  cargo kani -Z stubbing -p wprsd --no-default-features --features vulkan --lib --harness video_encode -j --output-format terse
  for dir in fidofwd audiofwd shellfwd; do
    cargo kani -Z stubbing --manifest-path "$dir/Cargo.toml" --lib -j --output-format terse
  done
  ```
- Loom C11 concurrency verification (79 tests across 9 crates: `wprs-protocol` 23, `speshka` 18, `wprsc` 14, `fidofwd` 6, `wprs-web-proxy` 4, `wprs-web-session` 4, `wprsd` 4, `audiofwd` 3, `shellfwd` 3; `loom` presubmit job):
  ```bash
  for crate in speshka wprs-protocol wprsc wprsd wprs-web-session wprs-web-proxy; do
    RUSTFLAGS="--cfg loom" cargo test --release --locked -p "$crate" --no-default-features --lib loom_tests
  done
  for dir in fidofwd audiofwd shellfwd; do
    RUSTFLAGS="--cfg loom" cargo test --release --locked --manifest-path "$dir/Cargo.toml" --no-default-features --lib loom_tests
  done
  ```
- `cargo-fuzz` / libFuzzer suite (10 targets in `fuzz/fuzz_targets/`: `bitstream_parse`, `companion_wire`, `decompress_and_unfilter`, `framed_read`, `rkyv_wire`, `speshka_tile_decoders`, `web_proxy_parsers`, `wprsc_web_wire`, `wprst_and_endpoint`, `xwayland_x11_parsers`; 65 deterministic seeds in `fuzz/corpus/` and 3 dictionaries in `fuzz/dicts/`; `fuzz-corpus-smoke` in `presubmit.yml` and 10-target ASan + SanCov + LSan `fuzz-smoke` in `nightly.yml`):
  ```bash
  cargo +nightly test --manifest-path fuzz/Cargo.toml --locked --test corpus_smoke
  cargo +nightly fuzz run --fuzz-dir fuzz framed_read
  ```
- Miri (Stacked Borrows and Tree Borrows across 30 64-bit CI matrix cells: 5 target/SIMD configs `x86_64-baseline`, `x86_64-ssse3-aes`, `x86_64-avx2-aes`, `x86_64-avx512-vaes`, `aarch64-neon-aes` x 6 shards covering `speshka` including `pure-rust-decode`, `wprs-protocol`, `wprsc`/`wprsd` with `av1,vulkan`, `wprsc-web`, and companions on `x86_64-baseline`, plus a parallel 32-bit `miri-32bit` job on `i686-unknown-linux-gnu` in `presubmit.yml`):
  ```bash
  cargo +nightly miri test -p speshka --locked --lib
  MIRIFLAGS="-Zmiri-tree-borrows" RUSTFLAGS="--cfg miri_tree_borrows" \
    cargo +nightly miri test -p speshka --locked --lib
  ```
- ASan + UBSan (+ LSan) (`asan-ubsan` presubmit job covering workspace `--lib`, `wprs-e2e` `e2e` and `video_roundtrip`, `wprs-web-proxy` `multi_user_e2e`, and LSan across the web crates and all 3 companions; build scripts instrument C shims in `crates/speshka/build.rs` and `crates/wprsd/build.rs`):
  ```bash
  RUSTFLAGS="-C target-cpu=x86-64-v3 -Z sanitizer=address --cfg=rustix_use_libc" \
    ASAN_OPTIONS="detect_leaks=0:allow_user_segv_handler=1:symbolize=1" \
    UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1" \
    cargo +nightly test --workspace --locked --target x86_64-unknown-linux-gnu --lib --all-features
  ```
- ThreadSanitizer (TSan) (`tsan` nightly job covering `--workspace --all-features --lib` plus `fidofwd`, `audiofwd --all-features`, and `shellfwd`, with SVT-AV1 `-DSANITIZER=Thread`):
  ```bash
  RUSTFLAGS="-C target-cpu=x86-64-v3 -Z sanitizer=thread --cfg=rustix_use_libc" \
    TSAN_OPTIONS="symbolize=1" \
    cargo +nightly test --workspace --locked -Z build-std --target x86_64-unknown-linux-gnu --lib --all-features -- --skip sigbus --skip quic::tests::
  ```
- Additional CI coverage: `presubmit.yml` also runs `test` (`--all-features`, `--no-default-features`, intermediate Cargo feature combinations, standalone `speshka` feature matrix, and all 3 companions), `test-x86-simd`, `asm-invariants`, `rustfmt`, `clippy` (nightly, stable + `cargo doc`, x86 SIMD tiers, aarch64, with `clippy.toml` `check-private-items = true` and `undocumented_unsafe_blocks = "warn"` across root and companions), `test-aarch64`, `wasm32-web` (`+simd128` build, `tsc`, Node.js tests, embedded proxy tests), `deny`, `pyrefly`, and `python-tests`; `nightly.yml` adds `release-lto` (workspace + companion release builds/tests), `test-nightly`, `wlcs-asan`, `fuzz-smoke`, `tsan`, and full `deny` advisory checks across all 6 manifests.

## Contributing & Thanks

See [CONTRIBUTING.md](CONTRIBUTING.md) and [LICENSE](LICENSE) (Apache-2.0).

Thanks to [Smithay](https://github.com/Smithay), [rkyv](https://github.com/rkyv/rkyv), [tracing](https://github.com/tokio-rs/tracing), [Tracy](https://github.com/wolfpld/tracy), [Waypipe](https://gitlab.freedesktop.org/mstoeckl/waypipe), and [xwayland-proxy-virtwl](https://github.com/talex5/wayland-proxy-virtwl#xwayland-support).
