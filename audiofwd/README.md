# audiofwd

Standalone Opus audio forwarder over Unix stream sockets.

`audiofwd` captures desktop audio from a persistent virtual PulseAudio/PipeWire
null sink on a remote Linux host, compresses it into low-latency 20 ms stereo
Opus frames with DTX silence suppression and in-band FEC, and plays it back on
your local workstation through an adaptive jitter buffer.

## Architecture

```text
Remote host                               Local workstation
+---------------------------------+       +---------------------------------+
| Remote apps (browser, player)   |       | Local speakers / headphones     |
|        | 48 kHz stereo PCM      |       |        ^ PipeWire / PulseAudio  |
|        v                        |       |        | pacat (auto-paused on  |
| Persistent audiofwd_sink        |       |        | extended DTX silence)  |
|   (module-null-sink, survives   |       |     audiofwd                    |
|    detach/reattach & restarts)  |       |   - Adaptive jitter buffer      |
|        | parec (.monitor,       |  SSH  |   - Opus in-band FEC + PLC      |
|        v  spawned only on conn) |  -L   |   - Fade-out cap on link stall  |
|     audiofwdd  ================ | ====> |   - Bounded reconnect backoff   |
|   - PCM DTX silence gate        | Unix  |                                 |
|   - Opus 48 kHz stereo + FEC    | sock  |                                 |
|   - Bounded-latency send queue  |       |                                 |
|   - Clean client displacement   |       |                                 |
+---------------------------------+       +---------------------------------+
```

- **`audiofwdd`** (remote user daemon): listens on `$XDG_RUNTIME_DIR/audiofwd.sock`
  (`0600`) or via user systemd socket activation, ensures a persistent
  `module-null-sink` exists so playing apps are never interrupted across client
  detach/reattach or daemon restarts, spawns `parec` only while a client is
  attached (0% idle CPU when detached), suppresses silence with DTX markers,
  drops stale outbound audio frames under WAN congestion instead of building
  multi-second lag, and cleanly displaces any previous client when a new one
  connects.
- **`audiofwd`** (local client): connects to the forwarded Unix socket, absorbs
  WAN jitter via an RFC 3550 EWMA adaptive jitter buffer, recovers single-frame
  gaps with Opus in-band FEC, applies smooth PLC fade-out on sustained stalls,
  auto-pauses `pacat` after extended DTX silence so local audio hardware can
  suspend, and reconnects automatically with bounded exponential backoff
  (`200 ms` to `5 s`).

## Building

`audiofwd` is a self-contained Cargo workspace with zero `libpulse-dev`,
`libpipewire-dev`, or `libopus-dev` build dependencies (`opus` builds bundled
`libopus` via `cmake`; runtime audio uses `pactl`, `parec`, and `pacat` from
`pulseaudio-utils` / `pipewire-pulse`):

```sh
cargo build --manifest-path audiofwd/Cargo.toml --release
```

Binaries are written to `target/release/audiofwdd` and `target/release/audiofwd`.

## Persistent Null Sink

At startup, `audiofwdd` checks `pactl list short sinks` for `--sink-name`
(default `audiofwd_sink`):

- If `audiofwd_sink` already exists, `audiofwdd` reuses it untouched so active
  remote audio streams continue uninterrupted across client detach/reattach and
  daemon restarts.
- Otherwise, `audiofwdd` loads `module-null-sink` at `48 kHz` stereo `s16le`
  and (unless `--set-default-sink=false`) sets it as the default sink.
- Pass `--no-create-sink` if you manage the virtual sink externally.

## Remote User Systemd Setup

Install the binary and user units on the remote host:

```sh
sudo install -m 0755 target/release/audiofwdd /usr/bin/audiofwdd
mkdir -p ~/.config/systemd/user
install -m 0644 audiofwd/systemd/audiofwdd.socket ~/.config/systemd/user/audiofwdd.socket
install -m 0644 audiofwd/systemd/audiofwdd.service ~/.config/systemd/user/audiofwdd.service
systemctl --user daemon-reload
systemctl --user enable --now audiofwdd.socket
```

## Standalone Usage Over SSH (`-L`)

1. Forward a local Unix socket to the remote user's `audiofwdd` socket:

```sh
REMOTE_UID=$(ssh user@remote-host id -u)
rm -f "${XDG_RUNTIME_DIR:-/tmp}/audiofwd.sock"
ssh -N -L "${XDG_RUNTIME_DIR:-/tmp}/audiofwd.sock:/run/user/${REMOTE_UID}/audiofwd.sock" user@remote-host
```

2. On the local workstation, start `audiofwd`:

```sh
audiofwd --socket "${XDG_RUNTIME_DIR:-/tmp}/audiofwd.sock"
```

## Launcher Integration (`wprs`)

Audio forwarding is enabled by default in the `wprs` launcher for SSH-tunneled
sessions (skipped automatically for local and direct non-SSH destinations):

```sh
wprs user@remote-host attach
```

Disable it per invocation with `--audio-forwarding=false`, or customize with
`--audiofwd-path`, `--audiofwd-remote-socket` (default
`<remote_socket_dir>/audiofwd.sock`), `--audiofwd-args`, or a launcher JSON
config file at `$XDG_CONFIG_HOME/wprs/wprs.json` (default
`~/.config/wprs/wprs.json`, or explicit `--config-file <PATH>`):

```json
{
  "audio_forwarding": true,
  "audiofwd_path": "/usr/local/bin/audiofwd",
  "audiofwd_remote_socket": "/run/user/1000/audiofwd.sock",
  "audiofwd_args": ["--bitrate-kbps=192", "--min-jitter-ms=40"]
}
```

`wprs` forwards the remote `audiofwdd` socket via SSH `-L`, supervises local
`audiofwd` alongside `wprsc` (via `systemd-run --user` or detached fallback),
and tears both down on `wprs detach` / `wprs detach --all`.

## Tuning Options

### `audiofwdd` (remote)

- `--socket <PATH>`: Unix socket path when not socket-activated (default
  `$XDG_RUNTIME_DIR/audiofwd.sock`, mode `0600`, env `AUDIOFWD_SOCKET`).
- `--sink-name <NAME>`: persistent null sink name (default `audiofwd_sink`, env
  `AUDIOFWD_SINK_NAME`).
- `--sink-description <DESC>`: `device.description` property for a newly
  created sink (default `audiofwd`).
- `--set-default-sink <BOOL>`: mark a newly created sink as default (default
  `true`).
- `--no-create-sink`: do not load `module-null-sink` at startup.
- `--bitrate-kbps <16..=510>`: default Opus bitrate in kbps (default `128`).
- `--dtx <BOOL>`: enable DTX silence suppression by default (default `true`).
- `--log-level <LEVEL>`: log filter (`error`, `warn`, `info`, `debug`, `trace`).

### `audiofwd` (local)

- `--socket <PATH>`: forwarded `audiofwdd` socket path (default
  `$XDG_RUNTIME_DIR/audiofwd.sock`, env `AUDIOFWD_SOCKET`).
- `--device <SINK>`: optional local PulseAudio/PipeWire playback sink name.
- `--bitrate-kbps <16..=510>`: optional per-session bitrate override requested
  from `audiofwdd`.
- `--dtx <BOOL>`: optional per-session DTX override (`true` or `false`).
- `--min-jitter-ms <MS>`: minimum adaptive jitter buffer depth (default `40`).
- `--max-jitter-ms <MS>`: maximum adaptive jitter buffer depth (default `240`).
- `--reconnect <BOOL>`: reconnect with bounded backoff (`200ms..5s`) on
  disconnect (default `true`).
- `--log-level <LEVEL>`: log filter (`error`, `warn`, `info`, `debug`, `trace`).
