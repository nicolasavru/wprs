# audiofwd

Standalone Opus audio forwarder over Unix stream sockets.

`audiofwd` captures desktop audio from a persistent virtual PulseAudio/PipeWire
null sink on a remote Linux host, compresses it into low-latency 20 ms stereo
Opus frames with DTX silence suppression and in-band FEC, and plays it back on
your local workstation through an adaptive jitter buffer. When explicitly opted
in (`--mic` / `wprs --mic-forwarding=true`), it also streams low-bitrate
(~30 kbps) mono VoIP Opus microphone audio from your local microphone back to a
persistent remote virtual PipeWire/PulseAudio source (`audiofwd_mic`) over the
same tunnel.

## Architecture

```text
Remote host                               Local workstation
+---------------------------------+       +---------------------------------+
| Remote apps (browser, player)   |       | Local speakers / headphones     |
|   | 48 kHz stereo   ^ 48 kHz    |       |   ^ PipeWire/PA   | local mic   |
|   v                 | mono mic  |       |   | pacat (idle-  | parec (ONLY |
| audiofwd_sink   audiofwd_mic    |       |   | paused DTX)   | with --mic) |
| (persistent)    (lazy, persists |       |   |               v             |
|   | parec       across reattach)|       |     audiofwd                    |
|   v (.monitor)      ^ pacat     |  SSH  |   - Adaptive jitter buffer      |
|     audiofwdd  =====|========== | <===> |   - Opus in-band FEC + PLC      |
|   - Stereo Opus + DTX/FEC       | Unix  |   - Fade-out cap on link stall  |
|   - Mono VoIP jitter + FEC/PLC  | sock  |   - Opt-in mono VoIP Opus mic   |
|   - Bounded-latency send queue  |       |   - Bounded reconnect backoff   |
|   - Clean client displacement   |       |                                 |
+---------------------------------+       +---------------------------------+
```

- **`audiofwdd`** (remote user daemon): listens on `$XDG_RUNTIME_DIR/audiofwd.sock`
  (`0600`) or via user systemd socket activation, ensures a persistent
  `module-null-sink` exists so playing apps are never interrupted across client
  detach/reattach or daemon restarts, spawns `parec` only while a client is
  attached (0% idle CPU when detached), suppresses silence with DTX markers,
  drops stale outbound audio frames under WAN congestion instead of building
  multi-second lag, cleanly displaces any previous client when a new one
  connects, and lazily provisions a persistent virtual microphone source
  (`audiofwd_mic`) on the first mic-enabled attach (unless `--allow-mic=false`).
- **`audiofwd`** (local client): connects to the forwarded Unix socket, absorbs
  WAN jitter via an RFC 3550 EWMA adaptive jitter buffer, recovers single-frame
  gaps with Opus in-band FEC, applies smooth PLC fade-out on sustained stalls,
  auto-pauses `pacat` after extended DTX silence so local audio hardware can
  suspend, keeps microphone capture strictly disabled/muted unless `--mic` is
  passed (closing the local mic immediately on disconnect/shutdown and retrying
  on device hot-replug), and reconnects automatically with bounded exponential
  backoff (`200 ms` to `5 s`).

## Building

`audiofwd` is a self-contained Cargo workspace with zero `libpulse-dev`,
`libpipewire-dev`, or `libopus-dev` build dependencies (`opus` builds bundled
`libopus` via `cmake`; runtime audio uses `pactl`, `parec`, and `pacat` from
`pulseaudio-utils` / `pipewire-pulse`):

```sh
cargo build --manifest-path audiofwd/Cargo.toml --release
```

Binaries are written to `target/release/audiofwdd` and `target/release/audiofwd`.

## Persistent Virtual Sink & Virtual Microphone

At startup, `audiofwdd` checks `pactl list short sinks` for `--sink-name`
(default `audiofwd_sink`):

- If `audiofwd_sink` already exists, `audiofwdd` reuses it untouched so active
  remote audio streams continue uninterrupted across client detach/reattach and
  daemon restarts.
- Otherwise, `audiofwdd` loads `module-null-sink` at `48 kHz` stereo `s16le`
  and (unless `--set-default-sink=false`) sets it as the default sink.
- Pass `--no-create-sink` if you manage the virtual sink externally.

Reverse microphone forwarding is **disabled/muted by default** on the client:
`audiofwd` never opens your local microphone unless `--mic` is explicitly
enabled, and `audiofwdd` does not create a virtual microphone at startup. On the
first client attach that negotiates mic forwarding (when `--allow-mic=true`),
`audiofwdd` lazily ensures a persistent mono backing `module-null-sink`
(`<mic_source_name>_sink`, immediately restoring the prior default playback sink
so desktop playback routing is never hijacked) and a `module-remap-source`
named `--mic-source-name` (default `audiofwd_mic`), reusing both across
subsequent reconnects. Pass `--allow-mic=false` on `audiofwdd` to disable
reverse microphone forwarding server-wide (clients asking for `--mic` fall back
cleanly to playback-only).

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

2. On the local workstation, start `audiofwd` (playback only by default; add
   `--mic` to opt into reverse microphone forwarding):

```sh
audiofwd --socket "${XDG_RUNTIME_DIR:-/tmp}/audiofwd.sock"
# Or with reverse microphone forwarding (~30 kbps mono VoIP Opus):
audiofwd --socket "${XDG_RUNTIME_DIR:-/tmp}/audiofwd.sock" --mic
```

## Launcher Integration (`wprs`)

Audio playback forwarding is enabled by default in the `wprs` launcher for
SSH-tunneled sessions (skipped automatically for local and direct non-SSH
destinations), while reverse microphone forwarding is **disabled by default**:

```sh
wprs user@remote-host attach
# Opt in to reverse microphone forwarding over the same audiofwd tunnel:
wprs --mic-forwarding=true user@remote-host attach
```

Disable audio forwarding per invocation with `--audio-forwarding=false`, or
customize with `--mic-forwarding={true,false}`, `--mic-device`,
`--mic-bitrate-kbps`, `--audiofwd-path`, `--audiofwd-remote-socket` (default
`<remote_socket_dir>/audiofwd.sock`), `--audiofwd-args`, or a launcher JSON
config file at `$XDG_CONFIG_HOME/wprs/wprs.json` (default
`~/.config/wprs/wprs.json`, or explicit `--config-file <PATH>`):

```json
{
  "audio_forwarding": true,
  "mic_forwarding": false,
  "mic_device": null,
  "mic_bitrate_kbps": 30,
  "audiofwd_path": "/usr/local/bin/audiofwd",
  "audiofwd_remote_socket": "/run/user/1000/audiofwd.sock",
  "audiofwd_args": ["--bitrate-kbps=192", "--min-jitter-ms=40"]
}
```

`wprs` forwards the remote `audiofwdd` socket via SSH `-L`, supervises local
`audiofwd` alongside `wprsc` (via `systemd-run --user` or detached fallback),
surfaces mic status in `wprs info`, and tears both down on `wprs detach` /
`wprs detach --all`.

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
- `--allow-mic <BOOL>`: allow clients to opt into reverse mono microphone
  forwarding (default `true`).
- `--mic-source-name <NAME>`: persistent virtual microphone source name
  (default `audiofwd_mic`, env `AUDIOFWD_MIC_SOURCE_NAME`).
- `--mic-source-description <DESC>`: `device.description` property for a newly
  created virtual microphone source (default `audiofwd_mic`).
- `--set-default-mic-source <BOOL>`: mark a newly created virtual microphone as
  the default source (default `true`).
- `--no-create-mic-source`: skip loading the virtual microphone modules
  (assumes `--mic-source-name` and `<mic-source-name>_sink` already exist).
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
- `--mic [BOOL]`: opt in to reverse mono VoIP Opus microphone capture (default
  `false`, env `AUDIOFWD_MIC`).
- `--mic-device <SOURCE>`: optional local PulseAudio/PipeWire capture source
  name (defaults to system default capture source).
- `--mic-bitrate-kbps <16..=510>`: reverse mono mic Opus target bitrate in kbps
  (default `30`).
- `--mic-dtx <BOOL>`: enable DTX silence suppression on reverse mic capture
  (default `true`).
- `--log-level <LEVEL>`: log filter (`error`, `warn`, `info`, `debug`, `trace`).
