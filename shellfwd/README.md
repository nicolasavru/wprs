# shellfwd

Standalone desktop shell forwarding bridge over Unix stream sockets.

`shellfwd` forwards `org.freedesktop.Notifications` desktop notifications
(including RGBA `image-data` hints, `replaces_id`, action buttons, and
bidirectional `ActionInvoked` / `NotificationClosed` signals) from a remote
Linux session D-Bus to your local workstation's notification daemon over a
single Unix stream socket (for example forwarded via SSH `-L`).

## Architecture

```text
Remote host                               Local workstation
+---------------------------------+       +---------------------------------+
| Remote apps (browser, CLI, IDE) |       | Local notification daemon       |
|   | org.freedesktop.Notifications       |   ^ org.freedesktop.Notifications
|   v (Notify / CloseNotification)|       |   | (Notify / Close / signals)  |
|     shellfwdd                   |  SSH  |     shellfwd                    |
|   - Non-blocking remote IDs     | <===> |   - remote_id <-> local_id map  |
|   - Detached NotificationClosed | Unix  |   - Optional --prefix tag       |
|   - Path stripping & image caps | sock  |   - CapabilitiesUpdate relay    |
|   - Clean client displacement   |       |   - Bounded reconnect backoff   |
|   - 0% idle CPU while detached  |       |                                 |
+---------------------------------+       +---------------------------------+
```

- **`shellfwdd`** (remote user daemon): claims `org.freedesktop.Notifications`
  on the remote session D-Bus and listens on `$XDG_RUNTIME_DIR/shellfwd.sock`
  (`0600`) or via user systemd socket activation. Returns allocated non-zero
  notification IDs immediately without blocking remote applications on WAN RTT
  (when detached, returns a valid ID and immediately emits
  `NotificationClosed(id, 4)` so apps never stall for a 25 s D-Bus timeout).
  Sanitizes icon names (`app_icon`, `image-path`) to strip unreachable remote
  filesystem paths/URIs, validates and caps `image-data` (`<= 512x512`,
  `<= 1 MiB`), cleanly displaces any previous client on reconnect, and sleeps in
  `poll(2)` with 0% idle CPU while detached.
- **`shellfwd`** (local client): connects to the forwarded Unix socket with
  bounded exponential backoff (`200 ms` to `5 s`), queries local
  `GetCapabilities()` and sends `CapabilitiesUpdate` to `shellfwdd`, translates
  `remote_id <-> local_id` across `Notify`, `replaces_id`, `CloseNotification`,
  `ActionInvoked`, and `NotificationClosed`, and optionally prepends `--prefix`
  to notification summaries.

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
# Optional host prefix on forwarded notification summaries:
shellfwd --socket "${XDG_RUNTIME_DIR:-/tmp}/shellfwd.sock" --prefix "[remote] "
```

## Launcher Integration (`wprs`)

Shell notification forwarding is **opt-in and disabled by default** in the
`wprs` launcher (rejected on local and direct non-SSH destinations):

```sh
wprs --shell-forwarding=true user@remote-host attach
```

Customize via `--shellfwd-path`, `--shellfwd-remote-socket` (default
`<remote_socket_dir>/shellfwd.sock`), `--shellfwd-args`, or `wprs.json`:

```json
{
  "shell_forwarding": true,
  "shellfwd_path": "/usr/local/bin/shellfwd",
  "shellfwd_remote_socket": "/run/user/1000/shellfwd.sock",
  "shellfwd_args": ["--prefix=[remote] "]
}
```

`wprs` forwards the remote `shellfwdd` socket via SSH `-L`, supervises local
`shellfwd` alongside `wprsc` (via `systemd-run --user` with
`DBUS_SESSION_BUS_ADDRESS` forwarded, or detached fallback), surfaces `shellfwd`
status in `wprs info`, and tears it down on `wprs detach` / `wprs detach --all`.

## Options

### `shellfwdd` (remote)

- `--socket <PATH>`: Unix socket path when not socket-activated (default
  `$XDG_RUNTIME_DIR/shellfwd.sock`, mode `0600`, env `SHELLFWD_SOCKET`).
- `--dbus-address <ADDR>`: explicit remote session D-Bus address (defaults to
  `$DBUS_SESSION_BUS_ADDRESS`).
- `--log-level <LEVEL>`: log filter (`error`, `warn`, `info`, `debug`, `trace`).

### `shellfwd` (local)

- `-s, --socket <PATH>`: forwarded `shellfwdd` socket path (default
  `$XDG_RUNTIME_DIR/shellfwd.sock`, env `SHELLFWD_SOCKET`).
- `--dbus-address <ADDR>`: explicit local session D-Bus address (defaults to
  `$DBUS_SESSION_BUS_ADDRESS`).
- `--prefix <STR>`: optional display prefix prepended to notification summaries
  (disabled by default).
- `--reconnect <BOOL>`: reconnect with bounded backoff (`200ms..5s`) on
  disconnect (default `true`).
- `--log-level <LEVEL>`: log filter (`error`, `warn`, `info`, `debug`, `trace`).
