# shellfwd

Standalone desktop shell forwarding bridge over Unix stream sockets.

`shellfwd` forwards desktop notifications (`org.freedesktop.Notifications`,
including RGBA `image-data` hints, `replaces_id`, action buttons, and
bidirectional `ActionInvoked` / `NotificationClosed` signals), desktop
light/dark/high-contrast appearance (`org.freedesktop.portal.Settings`,
`org.freedesktop.appearance` `color-scheme` and `contrast`), and optional
system-tray icons (`org.kde.StatusNotifierWatcher` /
`org.kde.StatusNotifierItem` + `com.canonical.dbusmenu` menus, ARGB32
`IconPixmap`s, tooltips, and live updates) from/to a remote Linux session D-Bus
over a single Unix stream socket (for example forwarded via SSH `-L`).

## Architecture

```text
Remote host                               Local workstation
+---------------------------------+       +---------------------------------+
| Remote apps (browser, CLI, IDE) |       | Local notification daemon,      |
|   | Notifications, SNI/DBusMenu |       | StatusNotifierWatcher panel &   |
|   | & portal.Settings           |       | org.freedesktop.portal.Settings |
|   v                             |       |   ^                             |
|     shellfwdd                   |  SSH  |     shellfwd                    |
|   - Non-blocking remote IDs     | <===> |   - remote_id <-> local_id map  |
|   - Detached NotificationClosed | Unix  |   - Portal theme observer       |
|   - StatusNotifierWatcher cache | sock  |   - Optional --tray SNI proxy   |
|   - Portal Settings v2 cache    |       |   - Optional --prefix tag       |
|   - Path stripping & size caps  |       |   - Watcher/portal restart sync |
|   - Clean client displacement   |       |   - Bounded reconnect backoff   |
|   - 0% idle CPU while detached  |       |                                 |
+---------------------------------+       +---------------------------------+
```

- **`shellfwdd`** (remote user daemon): claims `org.freedesktop.Notifications`,
  and by default `org.kde.StatusNotifierWatcher` and
  `org.freedesktop.portal.Desktop` (`org.freedesktop.portal.Settings` v2 at
  `/org/freedesktop/portal/desktop`) on the remote session D-Bus, listening on
  `$XDG_RUNTIME_DIR/shellfwd.sock` (`0600`) or via user systemd socket
  activation. If an existing remote `xdg-desktop-portal` already owns
  `org.freedesktop.portal.Desktop` (or another watcher already owns
  `org.kde.StatusNotifierWatcher`), `shellfwdd` logs a warning and degrades
  cleanly without failing startup so the remaining features continue working.
  Returns allocated non-zero notification IDs immediately without blocking
  remote applications on WAN RTT (when detached, returns a valid ID and
  immediately emits `NotificationClosed(id, 4)` so apps never stall for a 25 s
  D-Bus timeout). Caches live remote `org.kde.StatusNotifierItem` snapshots and
  `com.canonical.dbusmenu` trees so reconnecting `--tray` clients get an
  immediate replay without restarting remote apps, and caches the last synced
  `org.freedesktop.appearance` (`color-scheme` and `contrast`) settings across
  transient client disconnects so remote GTK/Qt/Chromium apps do not flicker.
  Sanitizes icon names (`app_icon`, `image-path`, SNI/menu icon names) to strip
  unreachable remote filesystem paths/URIs, validates and caps
  images/pixmaps/menus, cleanly displaces any previous client on reconnect, and
  sleeps in `poll(2)` with 0% idle CPU while detached.
- **`shellfwd`** (local client): connects to the forwarded Unix socket with
  bounded exponential backoff (`200 ms` to `5 s`), queries local
  `GetCapabilities()` and sends `CapabilitiesUpdate` to `shellfwdd`, translates
  `remote_id <-> local_id` across `Notify`, `replaces_id`, `CloseNotification`,
  `ActionInvoked`, and `NotificationClosed`, and optionally prepends `--prefix`
  to notification summaries and proxied tray titles/tooltips. By default
  (`--theme=true`), queries local `org.freedesktop.portal.Settings` (`ReadOne`
  with Settings v1 `Read` fallback) for `org.freedesktop.appearance`
  `color-scheme` and `contrast`, sends the initial state right after handshake,
  subscribes to `SettingChanged` and `NameOwnerChanged` for portal restarts or
  late startup, and degrades cleanly if no local portal is running. When opted
  in with `--tray`, exports local `/org/wprs/shellfwd/Item/{id}`
  (`org.kde.StatusNotifierItem`) and `/org/wprs/shellfwd/Menu/{id}`
  (`com.canonical.dbusmenu`) objects, relays `Activate`/`SecondaryActivate`/
  `ContextMenu`/`Scroll`/`Event`/`AboutToShow` back to remote apps,
  automatically re-registers on local `StatusNotifierWatcher` restarts, and
  cleanly tears down all proxied local icons on disconnect or shutdown.

## Building

`shellfwd` is a self-contained pure-Rust Cargo workspace with zero C `-dev`
build dependencies:

```sh
cargo build --manifest-path shellfwd/Cargo.toml --release
```

Binaries are written to `target/release/shellfwdd` and `target/release/shellfwd`.

## Remote User Systemd Setup

Install the binary and user units on the remote host:

```sh
sudo install -m 0755 target/release/shellfwdd /usr/bin/shellfwdd
mkdir -p ~/.config/systemd/user
install -m 0644 shellfwd/systemd/shellfwdd.socket ~/.config/systemd/user/shellfwdd.socket
install -m 0644 shellfwd/systemd/shellfwdd.service ~/.config/systemd/user/shellfwdd.service
systemctl --user daemon-reload
systemctl --user enable --now shellfwdd.socket
```

## Standalone Usage Over SSH (`-L`)

1. Forward a local Unix socket to the remote user's `shellfwdd` socket:

```sh
REMOTE_UID=$(ssh user@remote-host id -u)
rm -f "${XDG_RUNTIME_DIR:-/tmp}/shellfwd.sock"
ssh -N -L "${XDG_RUNTIME_DIR:-/tmp}/shellfwd.sock:/run/user/${REMOTE_UID}/shellfwd.sock" user@remote-host
```

2. On the local workstation, start `shellfwd`:

```sh
shellfwd --socket "${XDG_RUNTIME_DIR:-/tmp}/shellfwd.sock"
# Opt in to remote StatusNotifierItem / DBusMenu system-tray proxying:
shellfwd --socket "${XDG_RUNTIME_DIR:-/tmp}/shellfwd.sock" --tray
# Disable desktop light/dark/high-contrast theme sync:
shellfwd --socket "${XDG_RUNTIME_DIR:-/tmp}/shellfwd.sock" --theme=false
# Optional host prefix on forwarded notification summaries and tray titles:
shellfwd --socket "${XDG_RUNTIME_DIR:-/tmp}/shellfwd.sock" --tray --prefix "[remote] "
```

## Launcher Integration (`wprs`)

Shell forwarding is **opt-in and disabled by default** in the `wprs` launcher
(rejected on local and direct non-SSH destinations). Once `--shell-forwarding=true`
is enabled, desktop notifications and theme sync (`--shell-theme=true`) are on
by default, while system-tray proxying (`--shell-tray=true`) stays opt-in:

```sh
wprs --shell-forwarding=true user@remote-host attach
# Also opt in to remote system-tray proxying (requires --shell-forwarding=true):
wprs --shell-forwarding=true --shell-tray=true user@remote-host attach
# Disable desktop theme sync while keeping notification forwarding:
wprs --shell-forwarding=true --shell-theme=false user@remote-host attach
```

Customize via `--shell-tray`, `--shell-theme`, `--shellfwd-path`,
`--shellfwd-remote-socket` (default `<remote_socket_dir>/shellfwd.sock`),
`--shellfwd-args`, or `wprs.json`:

```json
{
  "shell_forwarding": true,
  "shell_tray": true,
  "shell_theme": true,
  "shellfwd_path": "/usr/local/bin/shellfwd",
  "shellfwd_remote_socket": "/run/user/1000/shellfwd.sock",
  "shellfwd_args": ["--prefix=[remote] "]
}
```

`wprs` forwards the remote `shellfwdd` socket via SSH `-L`, supervises local
`shellfwd` alongside `wprsc` (via `systemd-run --user` with
`DBUS_SESSION_BUS_ADDRESS` forwarded, or detached fallback), restarts live
`shellfwd` if `--shell-tray` or `--shell-theme` changes on re-attach, surfaces
`shellfwd`, tray, and theme status in `wprs info`, and tears it down on
`wprs detach` / `wprs detach --all`.

## Options

### `shellfwdd` (remote)

- `--socket <PATH>`: Unix socket path when not socket-activated (default
  `$XDG_RUNTIME_DIR/shellfwd.sock`, mode `0600`, env `SHELLFWD_SOCKET`).
- `--dbus-address <ADDR>`: explicit remote session D-Bus address (defaults to
  `$DBUS_SESSION_BUS_ADDRESS`).
- `--tray <BOOL>`: claim `org.kde.StatusNotifierWatcher` and proxy remote
  system-tray items (default `true`; degrades cleanly if another watcher owns
  the name).
- `--theme <BOOL>`: claim `org.freedesktop.portal.Desktop` and serve
  `org.freedesktop.portal.Settings` for synced desktop appearance (default
  `true`; degrades cleanly if an existing `xdg-desktop-portal` already owns the
  bus name).
- `--log-level <LEVEL>`: log filter (`error`, `warn`, `info`, `debug`, `trace`).

### `shellfwd` (local)

- `-s, --socket <PATH>`: forwarded `shellfwdd` socket path (default
  `$XDG_RUNTIME_DIR/shellfwd.sock`, env `SHELLFWD_SOCKET`).
- `--dbus-address <ADDR>`: explicit local session D-Bus address (defaults to
  `$DBUS_SESSION_BUS_ADDRESS`).
- `--prefix <STR>`: optional display prefix prepended to notification summaries
  and proxied tray titles/tooltips (disabled by default).
- `--tray <BOOL>`: opt in to local `org.kde.StatusNotifierItem` /
  `com.canonical.dbusmenu` system-tray proxying (default `false`, env
  `SHELLFWD_TRAY`).
- `--theme <BOOL>`: sync local `org.freedesktop.portal.Settings` appearance
  (`color-scheme` and `contrast`) to `shellfwdd` (default `true`, env
  `SHELLFWD_THEME`).
- `--reconnect <BOOL>`: reconnect with bounded backoff (`200ms..5s`) on
  disconnect (default `true`).
- `--log-level <LEVEL>`: log filter (`error`, `warn`, `info`, `debug`, `trace`).
