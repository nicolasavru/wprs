# wprs-shadow

`wprs-shadow` bridges an already running Linux Wayland desktop session (GNOME,
KDE Plasma, or another compositor implementing `xdg-desktop-portal`) into a
running `wprsd` instance. It connects to `wprsd` as an ordinary Wayland client,
opening one `xdg_toplevel` window per captured monitor without changing the
`wprs` wire protocol.

Frames are captured through `xdg-desktop-portal` (`RemoteDesktop` and
`ScreenCast`) and runtime-loaded `libpipewire-0.3.so.0` (supporting both shared
memory and zero-copy DMA-BUF with PipeWire 1.2+ explicit synchronization).
Pointer, keyboard, scroll, and touch input from `wprsd` are injected back into
the live session via `RemoteDesktop.ConnectToEIS` (`reis`). Remote cursors are
requested in `metadata` mode by default and rendered onto a click-through
`wl_subsurface` only when the remote cursor diverges from the last injected
local pointer position (or when the local pointer leaves the shadowed window).

## Runtime Prerequisites

The target remote host needs:

- A running `xdg-desktop-portal` service with a compositor backend supporting
  `ScreenCast` (and `RemoteDesktop` with `ConnectToEIS` unless `--no-input` is
  passed).
- `libpipewire-0.3.so.0` installed on the system library path. PipeWire is
  loaded dynamically at runtime via `dlopen`, so no PipeWire development headers
  are required at build time.
- A running `wprsd` Wayland display socket (for example `wprs-0`).

## Persistent Portal Restore Token Setup

`xdg-desktop-portal` requires explicit interactive user consent the first time a
client requests remote desktop or screen-cast access. `wprs-shadow` requests
`persist_mode = 2` (persist until revoked) so subsequent sessions reconnect
without prompting again.

### One-Time Interactive Bootstrap

While logged into the live remote desktop session (with `DBUS_SESSION_BUS_ADDRESS`
pointing at the desktop session bus and `wprsd` running), run `wprs-shadow` once
interactively:

```sh
wprs-shadow --wayland-display wprs-0
```

Approve the desktop portal dialog (selecting the monitors and input devices to
share). Once the session starts, `wprs-shadow` writes the returned
`restore_token` atomically to disk. You can then stop the interactive process
with `Ctrl-C` (which closes the portal session cleanly so no screen-sharing tray
indicator is left behind) and switch to unattended runs or `wprs-shadow.service`.

### Token Storage Path and Permissions

By default, tokens are stored at:

```text
$XDG_STATE_HOME/wprs/shadow-tokens/<desktop>.token
```

If `XDG_STATE_HOME` is unset or relative, `~/.local/state` is used. The parent
directory is created with mode `0700` and each token file is written atomically
with mode `0600`.

The `<desktop>` stem is derived by sanitizing `XDG_SESSION_DESKTOP` (falling
back to `XDG_CURRENT_DESKTOP`) into lowercase ASCII (`[a-z0-9_-]`), rejecting
path separators and `..`. Scoping tokens per desktop ensures switching between
GNOME and KDE Plasma on the same home directory does not overwrite either
compositor's token.

Use these flags to customize token storage:

- `--restore-token-file <PATH>` overrides the token file path directly.
- `--session-desktop <NAME>` overrides the desktop stem used for the default
  path.
- `--no-restore-token` disables loading and saving tokens altogether.

### Unattended Reconnects and Token Rotation

GNOME and KDE portals rotate `restore_token` values on reconnect. Whenever
`Start()` returns a new non-empty token, `wprs-shadow` persists the replacement
automatically so future reconnects stay valid.

For unattended runs (including `wprs-shadow.service`), pass `--no-interactive`:

```sh
wprs-shadow --wayland-display wprs-0 --no-interactive
```

With `--no-interactive`, `wprs-shadow` refuses to pop up a consent dialog if no
saved token exists or if the saved token is rejected.

### Resetting, Rotating, or Revoking Tokens

- Pass `--reset-token` to delete the stored token file before opening a fresh
  interactive consent dialog.
- If a saved token was revoked by the compositor or its referenced monitors are
  no longer attached (`Start()` returns zero streams), an interactive run
  automatically deletes the stale token file and retries once with a fresh
  consent prompt. A `--no-interactive` run deletes the stale token file and
  exits with an error telling you to re-bootstrap interactively.
- To revoke access manually, remove the `.token` file from
  `$XDG_STATE_HOME/wprs/shadow-tokens/` and revoke the remote-desktop/screen-cast
  permission in your desktop environment's privacy or sharing settings.

## Launcher and Systemd User Service

From a local machine, attach `wprsc` (fullscreen with shortcut inhibition and no
window title prefix by default) and start, reuse, or stop the remote bridge via
the `wprs` launcher:

```sh
wprs <host> shadow
wprs <host> shadow --no-interactive
wprs <host> shadow --no-fullscreen --fixed-fps 60
wprs <host> shadow --reset-token
wprs <host> shadow --stop
```

Both `wprs <host> shadow` and `wprs shadow <host>` forms are supported.

`wprs-shadow.service` is an opt-in user unit (disabled by default) configured
with `Type=notify`, `Requires=wprsd.service`,
`After=graphical-session.target dbus.socket wprsd.service`, `WatchdogSec=30`,
`WAYLAND_DISPLAY=wprs-0`, optional `%E/wprs/shadow.env` / `%t/wprs-shadow.env`
overrides, and `--no-interactive`. After completing the one-time interactive
bootstrap above, enable and start it with:

```sh
systemctl --user enable --now wprs-shadow.service
```

Stopping the service (or ending the graphical session) sends `SIGTERM`, which
releases held input state, tears down PipeWire streams, and calls
`org.freedesktop.portal.Session.Close()`.

## CLI Options

- `--wayland-display <NAME>`: Target `wprsd` Wayland socket name or absolute
  path (defaults to `$WAYLAND_DISPLAY`).
- `--no-input`: Capture read-only via `ScreenCast` without `RemoteDesktop`
  device selection or EIS input injection.
- `--cursor-mode <metadata|embedded|hidden>`: Cursor delivery mode negotiated
  with `ScreenCast` (default: `metadata`).
- `--fixed-fps <FPS>`: Request a fixed `N/1` PipeWire framerate instead of the
  default variable `0/1` framerate (useful as a workaround on KWin 6.7 where
  variable-rate capture can cause half-speed animations).
- `--clipboard`: Request `org.freedesktop.portal.Clipboard` on `RemoteDesktop`
  sessions (default off).
- `--allow-cross-gpu-dmabuf`: Allow forwarding tiled DMA-BUFs across different
  PCI GPUs (disabled by default so hybrid-GPU hosts fall back cleanly to linear
  or SHM buffers).
- `--no-interactive`, `--reset-token`, `--no-restore-token`,
  `--restore-token-file <PATH>`, `--session-desktop <NAME>`: Token and consent
  controls described above.
- `--log-level <error|warn|info|debug|trace>`: Stderr log verbosity (default:
  `info`).

## Scope and Future Backends

This crate currently targets the `xdg-desktop-portal` + PipeWire + EIS stack,
which works across GNOME, KDE Plasma, and other portal-enabled Wayland desktops.
Direct non-portal backends (such as wlroots `wlr-screencopy` or X11
`XShm`/`XTest`, which bypass portal consent prompts) are intentionally left as
potential follow-up work.
