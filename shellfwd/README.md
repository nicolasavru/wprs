# shellfwd

Standalone desktop shell forwarding bridge over Unix stream sockets.

`shellfwd` forwards desktop notifications (`org.freedesktop.Notifications`,
including RGBA `image-data` hints, `replaces_id`, action buttons, and
bidirectional `ActivationToken` / `ActionInvoked` / `NotificationClosed`
signals), desktop appearance, interface, and font-rendering settings
(`org.freedesktop.portal.Settings` plus an optional atomic per-session
`FONTCONFIG_FILE` overlay), and optional system-tray icons
(`org.kde.StatusNotifierWatcher` / `org.kde.StatusNotifierItem` and
`com.canonical.dbusmenu`, including remote `IconThemePath` PNG resolution,
`ProvideXdgActivationToken`, and dynamic `AboutToShow` menu updates) over a
single Unix stream socket (for example forwarded via SSH `-L`).

## Architecture

```text
Remote host                               Local workstation
+---------------------------------+       +---------------------------------+
| Remote apps (browser, CLI, IDE) |       | Local notification daemon,      |
|   | Notifications, SNI/Menu,    |       | StatusNotifierWatcher / panel,  |
|   | portal.Settings & Fontconfig|       | & org.freedesktop.portal.Settings|
|   v                             |       |   ^                             |
|     shellfwdd                   |  SSH  |     shellfwd                    |
|   - Non-blocking remote IDs     | <===> |   - remote_id <-> local_id map  |
|   - Detached NotificationClosed | Unix  |   - Body XML-escape & --prefix  |
|   - Remote SNI/DBusMenu cache   | sock  |   - Portal theme/font observer  |
|   - IconThemePath PNG decode    |       |   - Optional --tray SNI/Menu    |
|   - Portal Settings v2 & FC XML |       |   - XDG activation token relay  |
|   - Async pre-handshake slots   |       |   - BootTime & sleep-resume     |
|   - 0% idle CPU while detached  |       |   - Bounded reconnect backoff   |
+---------------------------------+       +---------------------------------+
```

- **`shellfwdd`** (remote user daemon): claims `org.freedesktop.Notifications`
  (and by default `org.kde.StatusNotifierWatcher` and
  `org.freedesktop.portal.Desktop` / `org.freedesktop.portal.Settings` v2 at
  `/org/freedesktop/portal/desktop`) on the remote session D-Bus and listens on
  `$XDG_RUNTIME_DIR/shellfwd.sock` (`0600`, or a verified `0700` per-UID temp
  fallback dir when `XDG_RUNTIME_DIR` is unset) or via user systemd socket
  activation. Before claiming `org.freedesktop.portal.Desktop`, `shellfwdd`
  checks `ListActivatableNames()` and skips claiming when an activatable
  `xdg-desktop-portal` service file is already installed (avoiding squatting on
  `FileChooser` / `OpenURI`). When `--fontconfig-overlay <PATH>` is passed,
  `shellfwdd` atomically writes a per-session `FONTCONFIG_FILE` XML overlay
  inside a verified `0700` directory (wrapping `/etc/fonts/fonts.conf` and the
  user's XDG `fontconfig/fonts.conf` without mutating
  `~/.config/fontconfig/fonts.conf`) and updates it on live font setting
  changes and client reconnects. Returns allocated non-zero notification IDs
  immediately without blocking remote applications on WAN RTT (when detached,
  returns a valid ID and immediately emits `NotificationClosed(id, 4)` so apps
  never stall for a 25 s D-Bus timeout). Caches live remote
  `org.kde.StatusNotifierItem` and `com.canonical.dbusmenu` snapshots (up to 64
  items, decoding remote `IconThemePath` / path-based `IconName` PNGs safely
  with `O_NOFOLLOW` and strict size/dimension caps) for instant replay on
  attach/reconnect, preserves last synced appearance and font settings across
  transient disconnects, addresses well-known SNI bus names, completes incoming
  handshakes asynchronously without displacing the active client until
  authenticated, bounds per-tick reads and decoder buffers, and sleeps in
  `poll(2)` with 0% idle CPU while detached.
- **`shellfwd`** (local client): connects to the forwarded Unix socket with
  `CLOCK_BOOTTIME` keepalive probes, `logind` `PrepareForSleep(false)` wake
  probing, and bounded exponential backoff (`200 ms` to `5 s`); queries local
  `GetCapabilities()` (stripping `body-markup`, `body-hyperlinks`, and
  `body-images`) and sends `CapabilitiesUpdate` to `shellfwdd`; XML-escapes
  notification bodies before local delivery; translates `remote_id <-> local_id`
  across `Notify`, `replaces_id`, `CloseNotification`, `ActivationToken`,
  `ActionInvoked`, and `NotificationClosed`; and optionally prepends `--prefix`
  to notification summaries and proxied tray titles/tooltips. By default
  (`--theme=true`), queries local `org.freedesktop.portal.Settings` (`ReadAll`
  with `ReadOne` / v1 `Read` fallback) for `org.freedesktop.appearance`
  (`color-scheme`, `contrast`, `accent-color`, `reduced-motion`), allowlisted
  `org.gnome.desktop.interface` keys (`font-name`, `text-scaling-factor`,
  `cursor-theme`, `cursor-size`, `enable-animations`, `overlay-scrolling`,
  `font-hinting`, `font-antialiasing`, `font-rgba-order`, `lcdfilter`), and
  `org.gnome.desktop.wm.preferences` (`button-layout`), forwards live
  `SettingChanged` updates, and re-queries on portal restarts or late startup.
  When opted in with `--tray`, exports capped local
  `/org/wprs/shellfwd/Item/{id}` (`org.kde.StatusNotifierItem`) and
  `/org/wprs/shellfwd/Menu/{id}` (`com.canonical.dbusmenu`) objects, relays
  `ProvideXdgActivationToken`, `Activate`/`SecondaryActivate`/`ContextMenu`/
  `Scroll`/`Event`/`AboutToShow` back to remote apps, automatically
  re-registers on local `StatusNotifierWatcher` restarts, and cleanly tears
  down all proxied local icons on disconnect or shutdown.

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

`shellfwdd.service` passes `--fontconfig-overlay %t/fontconfig-overlay.conf`, writing the per-session XML overlay inside `$XDG_RUNTIME_DIR` without touching `~/.config/fontconfig/fonts.conf`.

## Launcher Integration (`wprs`)

The `wprs` launcher does not start remote `shellfwdd` or `wprsd`; enable `shellfwdd.socket` on the remote host as above, then attach with `--shell-forwarding=true` (plus optional `--shell-tray=true` or `--shell-theme=false`, which also map to `shell_forwarding`, `shell_tray`, and `shell_theme` in `wprs.json`). When both `--shell-forwarding=true` and `--shell-theme=true` (the default) are active, `wprs run` exports `FONTCONFIG_FILE=<remote_runtime_dir>/fontconfig-overlay.conf` into the remote application environment unless overridden or unset via `--additional-command-env-vars`.

## Standalone Usage Over SSH (`-L`)

1. Forward a local Unix socket to the remote user's `shellfwdd` socket:

```sh
REMOTE_UID=$(ssh user@remote-host id -u)
LOCAL_DIR="${XDG_RUNTIME_DIR:-/tmp/shellfwd-$(id -u)}"
mkdir -m 0700 -p "${LOCAL_DIR}"
rm -f "${LOCAL_DIR}/shellfwd.sock"
ssh -N -L "${LOCAL_DIR}/shellfwd.sock:/run/user/${REMOTE_UID}/shellfwd.sock" user@remote-host
```

2. On the local workstation, start `shellfwd`:

```sh
shellfwd --socket "${LOCAL_DIR}/shellfwd.sock"
# Opt in to remote StatusNotifierItem / DBusMenu system-tray proxying:
shellfwd --socket "${LOCAL_DIR}/shellfwd.sock" --tray
# Disable desktop theme/font sync:
shellfwd --socket "${LOCAL_DIR}/shellfwd.sock" --theme=false
# Optional host prefix on forwarded notification summaries and tray titles:
shellfwd --socket "${LOCAL_DIR}/shellfwd.sock" --tray --prefix "[remote] "
```

## Options

### `shellfwdd` (remote)

- `--socket <PATH>`: Unix socket path when not socket-activated (default
  `$XDG_RUNTIME_DIR/shellfwd.sock` or `<temp_dir>/shellfwd-<uid>/shellfwd.sock`,
  mode `0600`, env `SHELLFWD_SOCKET`).
- `--dbus-address <ADDR>`: explicit remote session D-Bus address (defaults to
  `$DBUS_SESSION_BUS_ADDRESS`).
- `--tray <BOOL>`: claim `org.kde.StatusNotifierWatcher` and proxy remote
  system-tray items (default `true`; degrades cleanly if another watcher owns
  the name).
- `--theme <BOOL>`: claim `org.freedesktop.portal.Desktop` and serve
  `org.freedesktop.portal.Settings` for synced desktop appearance, interface,
  and font settings (default `true`; skips claiming if an existing or
  activatable `xdg-desktop-portal` is already present).
- `--fontconfig-overlay <PATH>`: optional path inside a private `0700` session
  directory where `shellfwdd` atomically writes a per-session `FONTCONFIG_FILE`
  XML overlay for synced font hinting, antialiasing, RGBA order, and LCD filter
  preferences (env `SHELLFWD_FONTCONFIG_OVERLAY`).
- `--log-level <LEVEL>`: log filter (`error`, `warn`, `info`, `debug`, `trace`).

### `shellfwd` (local)

- `-s, --socket <PATH>`: forwarded `shellfwdd` socket path (default
  `$XDG_RUNTIME_DIR/shellfwd.sock` or `<temp_dir>/shellfwd-<uid>/shellfwd.sock`,
  env `SHELLFWD_SOCKET`).
- `--dbus-address <ADDR>`: explicit local session D-Bus address (defaults to
  `$DBUS_SESSION_BUS_ADDRESS`).
- `--prefix <STR>`: optional display prefix prepended to notification summaries
  and proxied tray titles/tooltips (disabled by default).
- `--tray <BOOL>`: opt in to local `org.kde.StatusNotifierItem` /
  `com.canonical.dbusmenu` system-tray proxying (default `false`, env
  `SHELLFWD_TRAY`).
- `--theme <BOOL>`: sync local `org.freedesktop.portal.Settings` appearance,
  interface, and font preferences to `shellfwdd` (default `true`, env
  `SHELLFWD_THEME`).
- `--reconnect <BOOL>`: reconnect with bounded backoff (`200ms..5s`) on
  disconnect (default `true`).
- `--log-level <LEVEL>`: log filter (`error`, `warn`, `info`, `debug`, `trace`).
