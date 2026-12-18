# shellfwd

Standalone desktop shell forwarding bridge over Unix stream sockets.

`shellfwd` forwards desktop notifications (`org.freedesktop.Notifications`,
including RGBA `image-data` hints, `replaces_id`, action buttons, and
bidirectional `ActivationToken` / `ActionInvoked` / `NotificationClosed`
signals) and optional system-tray icons (`org.kde.StatusNotifierWatcher` /
`org.kde.StatusNotifierItem` and `com.canonical.dbusmenu`, including remote
`IconThemePath` PNG resolution, `ProvideXdgActivationToken`, and dynamic
`AboutToShow` menu updates) from a remote Linux session D-Bus to your local
workstation over a single Unix stream socket (for example forwarded via SSH
`-L`).

## Architecture

```text
Remote host                               Local workstation
+---------------------------------+       +---------------------------------+
| Remote apps (browser, CLI, IDE) |       | Local notification daemon &     |
|   | Notifications + SNI/Menu    |       | StatusNotifierWatcher / panel   |
|   v                             |       |   ^                             |
|     shellfwdd                   |  SSH  |     shellfwd                    |
|   - Non-blocking remote IDs     | <===> |   - remote_id <-> local_id map  |
|   - Detached NotificationClosed | Unix  |   - Body XML-escape & --prefix  |
|   - Remote SNI/DBusMenu cache   | sock  |   - Optional --tray SNI/Menu    |
|   - IconThemePath PNG decode    |       |   - XDG activation token relay  |
|   - Async pre-handshake slots   |       |   - BootTime & sleep-resume     |
|   - 0% idle CPU while detached  |       |   - Bounded reconnect backoff   |
+---------------------------------+       +---------------------------------+
```

- **`shellfwdd`** (remote user daemon): claims `org.freedesktop.Notifications`
  (and optionally `org.kde.StatusNotifierWatcher`) on the remote session D-Bus
  and listens on `$XDG_RUNTIME_DIR/shellfwd.sock` (`0600`, or a verified `0700`
  per-UID temp fallback dir when `XDG_RUNTIME_DIR` is unset) or via user
  systemd socket activation. Returns allocated non-zero notification IDs
  immediately without blocking remote applications on WAN RTT (when detached,
  returns a valid ID and immediately emits `NotificationClosed(id, 4)` so apps
  never stall for a 25 s D-Bus timeout). Caches live remote
  `org.kde.StatusNotifierItem` and `com.canonical.dbusmenu` snapshots (up to 64
  items, decoding remote `IconThemePath` / path-based `IconName` PNGs safely
  with `O_NOFOLLOW` and strict size/dimension caps) for instant replay on
  attach/reconnect, addresses well-known SNI bus names, completes incoming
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
  to notification summaries and proxied tray titles/tooltips. When opted in
  with `--tray`, exports capped local `/org/wprs/shellfwd/Item/{id}`
  (`org.kde.StatusNotifierItem`) and `/org/wprs/shellfwd/Menu/{id}`
  (`com.canonical.dbusmenu`) objects, relays `ProvideXdgActivationToken`,
  `Activate`/`SecondaryActivate`/`ContextMenu`/`Scroll`/`Event`/`AboutToShow`
  back to remote apps, automatically re-registers on local
  `StatusNotifierWatcher` restarts, and cleanly tears down all proxied local
  icons on disconnect or shutdown.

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
- `--reconnect <BOOL>`: reconnect with bounded backoff (`200ms..5s`) on
  disconnect (default `true`).
- `--log-level <LEVEL>`: log filter (`error`, `warn`, `info`, `debug`, `trace`).
