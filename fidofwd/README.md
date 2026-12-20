# fidofwd

Standalone FIDO2/CTAPHID virtual security key forwarder over Unix stream
sockets.

`fidofwd` lets remote Linux applications (browsers, `ssh-keygen`, `libfido2`,
WebAuthn clients) use a physical USB/NFC FIDO2/U2F security key plugged into
your local workstation without exposing full USB pass-through or non-FIDO HID
devices.

## Architecture

```text
Remote host                               Local workstation
+---------------------------------+       +---------------------------------+
| Browser / libfido2 / ssh-keygen |       | Physical FIDO2 security key     |
|        | /dev/hidrawN (0600)    |       |        ^ hidraw (0xF1D0 only)   |
|        v                        |       |        |                        |
| Linux kernel UHID (/dev/uhid)   |       |     fidofwd                     |
|        ^                        |  SSH  |   - CTAPHID + CBOR inspector    |
|        |                        |  -L   |   - Wayland rpId touch prompt   |
|     fidofwdd  <================ | <==== |   - Esc / Cancel -> CTAPHID_CANCEL
|   - SO_PEERCRED auth            | Unix  |   - fidofwd-* loopback guard    |
|   - Hardcoded 34-byte FIDO desc | sock  |                                 |
+---------------------------------+       +---------------------------------+
```

- **`fidofwdd`** (remote privileged helper): accepts Unix stream connections
  (via systemd socket activation or `--socket`), authenticates each connecting
  user via `SO_PEERCRED`, creates an isolated `/dev/uhid` virtual device with a
  hardcoded FIDO-only HID report descriptor, locates its `/dev/hidrawN` node by
  unique `HID_UNIQ` token, and safely assigns `0600` ownership to the peer
  UID/GID using `O_NOFOLLOW` + `fstat` + `fchown` + `fchmod`.
- **`fidofwd`** (local client): discovers local physical FIDO HID devices
  (`usage_page == 0xF1D0`, skipping `fidofwd-*` virtual devices), handles
  hot-plug/unplug, reassembles CTAPHID/CTAP2 CBOR and CTAP1 U2F traffic to show
  a lightweight Wayland touch prompt displaying the sanitized `rpId` (with
  `Esc` / Cancel sending `CTAPHID_CANCEL`), and bridges 64-byte HID reports.

## Building

`fidofwd` is a self-contained pure-Rust Cargo workspace with zero C `-dev`
library dependencies on Linux (using `hidapi`'s `linux-native-basic-udev`
backend and pure-Rust `wayland-client`):

```sh
cargo build --manifest-path fidofwd/Cargo.toml --release
```

Binaries are written to `target/release/fidofwdd` and `target/release/fidofwd`.

## Remote Host Setup (udev + systemd)

1. Install the binary, udev rule, and systemd units on the remote host:

```sh
sudo install -m 0755 target/release/fidofwdd /usr/bin/fidofwdd
sudo install -m 0644 fidofwd/udev/71-fidofwd.rules /etc/udev/rules.d/71-fidofwd.rules
sudo install -m 0644 fidofwd/systemd/fidofwdd.socket /etc/systemd/system/fidofwdd.socket
sudo install -m 0644 fidofwd/systemd/fidofwdd.service /etc/systemd/system/fidofwdd.service
sudo udevadm control --reload-rules
sudo systemctl daemon-reload
sudo systemctl enable --now fidofwdd.socket
```

2. Ensure the `uhid` kernel module is available (`sudo modprobe uhid`).

## Standalone Usage Over SSH (`-L`)

1. Forward a local Unix socket to the remote `fidofwdd` socket (so `sshd`
   connects to `/run/fidofwd/fidofwd.sock` under your remote user's UID/GID):

```sh
rm -f "${XDG_RUNTIME_DIR:-/tmp}/fidofwd.sock"
ssh -N -L "${XDG_RUNTIME_DIR:-/tmp}/fidofwd.sock:/run/fidofwd/fidofwd.sock" user@remote-host
```

2. On the local workstation, start `fidofwd`:

```sh
fidofwd --socket "${XDG_RUNTIME_DIR:-/tmp}/fidofwd.sock"
```

Useful options on `fidofwd`:

- `--no-prompt`: disable the Wayland touch-prompt window.
- `--prompt-delay-ms <MS>`: delay displaying the touch prompt.
- `--device-path <PATH>`: bind only to a specific local HID path (for example
  `/dev/hidraw3`).
- `--allow-client-pin`: permit CTAP2 `ClientPIN` authentication commands
  (still blocks `setPIN`/`changePIN` and caps consecutive `PIN_INVALID` errors
  unless `--allow-admin-commands` is also passed).
- `--allow-admin-commands`: permit administrative and vendor CTAPHID/CTAP2
  commands (`Reset`, `Config`, `CredentialManagement`, `BioEnrollment`,
  `LargeBlobs`, `CTAPHID_LOCK`, `setPIN`/`changePIN`, and vendor `0xC0..=0xFF`).
- `--no-reconnect`: exit on disconnect instead of reconnecting automatically.
- `--log-level <LEVEL>`: set log verbosity (`error`, `warn`, `info`, `debug`,
  `trace`).

## Launcher Integration (`wprs`)

FIDO forwarding is opt-in (disabled by default) in the `wprs` launcher for
SSH-tunneled sessions:

```sh
wprs --fido-forwarding=true user@remote-host attach
```

Optional overrides: `--fidofwd-path` (default `fidofwd`),
`--fidofwd-remote-socket` (default `/run/fidofwd/fidofwd.sock`),
`--fidofwd-args`, or a launcher JSON config file at
`$XDG_CONFIG_HOME/wprs/wprs.json` (default `~/.config/wprs/wprs.json`, or
explicit `--config-file <PATH>`):

```json
{
  "fido_forwarding": true,
  "fidofwd_path": "/usr/local/bin/fidofwd",
  "fidofwd_remote_socket": "/run/fidofwd/fidofwd.sock",
  "fidofwd_args": ["--prompt-delay-ms=100"]
}
```

`wprs` forwards the socket via SSH `-L`, supervises local `fidofwd` alongside
`wprsc` (via `systemd-run --user` or detached fallback), and tears both down on
`wprs detach` / `wprs detach --all`.

## Security Model

- **Hardcoded FIDO-only descriptor**: `fidofwdd` never accepts a HID report
  descriptor from clients. Every virtual device exposes only the standard
  34-byte FIDO Alliance CTAPHID descriptor (`Usage Page 0xF1D0`, `Usage 0x01`,
  64-byte IN/OUT reports), so a compromised client cannot emulate a keyboard,
  mouse, or other HID class.
- **Per-user `/dev/hidrawN` isolation**: `fidofwdd` authenticates peers with
  kernel-enforced `SO_PEERCRED`, locates the newly created `hidraw` node via
  its unique `fidofwd-<pid>-<seq>-<rand>` sysfs `HID_UNIQ` token, waits for
  `systemd-udevd` settlement, opens `/dev/hidrawN` with
  `O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC`, verifies `S_IFCHR` and
  exact `(major, minor)` via `fstat`, calls `fchown`, strips any
  `system.posix_acl_access` xattr, and enforces `fchmod 0600` on the open
  descriptor. The paired udev rule matches parent HID `uevent` `HID_PHYS` and
  `HID_UNIQ` to strip `TAG-="uaccess"` so other logged-in seat users do not
  receive ACL access.
- **Default CTAPHID/CTAP2 command allowlist**: `fidofwd` enforces a strict
  command allowlist and canonical CBOR duplicate-key validation before
  forwarding reports to the physical key, blocking `Reset`, `Config`,
  `CredentialManagement`, `BioEnrollment`, `LargeBlobs`, `CTAPHID_LOCK`,
  vendor `0xC0..=0xFF`, and (by default) `ClientPIN`.
- **Concurrency bounds**: `fidofwdd` enforces global (`32`) and per-UID (`4`)
  session caps and destroys virtual devices immediately on disconnect or signal.
- **Self-loopback protection**: `fidofwd` filters strictly to
  `usage_page == 0xF1D0` and skips any device whose serial or sysfs `HID_UNIQ`
  starts with `fidofwd-`, preventing loops when running locally alongside
  `fidofwdd`.
- **Visible `rpId` confirmation**: `fidofwd` inspects CTAP2 CBOR
  (`MakeCredential`, `GetAssertion`, `Reset`, `Selection`), CTAP1 U2F APDUs,
  and `CTAPHID_KEEPALIVE(UPNEEDED)`, suppressing silent pre-flight probes
  (`options.up == false`, `GetInfo`, U2F check-only/version) while displaying a
  sanitized floating prompt (via `zwlr_layer_shell_v1` overlay or fixed-size
  `xdg_toplevel` fallback) where pressing `Esc` or clicking Cancel emits
  `CTAPHID_CANCEL`.
