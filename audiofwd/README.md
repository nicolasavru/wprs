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
  `module-null-sink` (`priority.session=0`) exists on startup and client attach
  so playing apps survive detach/reattach and PipeWire restarts, spawns `parec`
  only while a client is attached (0% idle CPU when detached), encodes stereo
  `Application::LowDelay` Opus (`10 ms` or `20 ms`, `16`-bit LSB depth),
  suppresses silence with DTX markers, emits `1 Hz` `Frame::ClockSync` anchors,
  bounds socket buffering (`SO_SNDBUF` + `WriteQueue`), and validates incoming
  handshakes asynchronously before displacing the active client.
- **`audiofwd`** (local client): connects to the forwarded Unix socket, absorbs
  WAN jitter via an RFC 3550 EWMA adaptive jitter buffer with a PI-controlled
  4-tap cubic Hermite fractional resampler, recovers gaps with FEC/PLC fade-out
  and clickless resume fade-in, supports optional 64-byte `0o600` seqlock shm
  AV lip-sync with `wprsc`, auto-pauses `pacat` non-blockingly on extended DTX
  silence, and reconnects with suspend-aware `CLOCK_BOOTTIME` keepalives and
  healthy-session-gated backoff (`200 ms` to `5 s`).

## Building

`audiofwd` is a self-contained Cargo workspace with zero `libpulse-dev`,
`libpipewire-dev`, or `libopus-dev` build dependencies (`opus` builds bundled
`libopus` via `cmake`; on Linux, runtime audio prefers in-process `dlopen` of
`libpipewire-0.3.so.0` under `--backend auto` and falls back cleanly to
`parec`/`pacat` from `pulseaudio-utils` / `pipewire-pulse`, while persistent
virtual sink/mic creation uses `pactl`).

On macOS (experimental, cross-compile checked for `aarch64-apple-darwin` and
CI-tested on `macos-latest`, not yet tested on physical macOS hardware),
`audiofwd` uses native CoreAudio (`AudioToolbox.framework` `AudioQueue` +
`CoreAudio.framework` HAL output latency queries) by default (`--backend auto`
or `--backend coreaudio`), supporting 48 kHz stereo `i16`/`f32` playback with
live AV lip-sync latency reporting and opt-in 48 kHz mono `--mic` capture.
`audiofwdd` remains Linux-only.

```sh
cargo build --manifest-path audiofwd/Cargo.toml --release
# Optional: enable mutually authenticated iroh QUIC transport (TLS 1.3 RPK +
# aws-lc-rs X25519MLKEM768 + unreliable audio datagrams):
cargo build --manifest-path audiofwd/Cargo.toml --release --features quic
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

Audio playback forwarding is enabled by default in the `wprs` launcher for
SSH-tunneled sessions (skipped automatically for local and direct non-SSH
destinations):

```sh
wprs user@remote-host attach
```

Disable playback per invocation with `--audio-forwarding=false`, or opt into
reverse mono microphone capture with `--mic-forwarding=true` (requires audio
forwarding; optional `--mic-device <SOURCE>` and `--mic-bitrate-kbps <16..510>`).
Customize binary and socket settings with `--audiofwd-path` (default `audiofwd`),
`--audiofwd-remote-socket` (default `<remote_socket_dir>/audiofwd.sock`),
`--audiofwd-args`, or a launcher JSON config file at
`$XDG_CONFIG_HOME/wprs/wprs.json` (default `~/.config/wprs/wprs.json`, or
explicit `--config-file <PATH>`):

```json
{
  "audio_forwarding": true,
  "audiofwd_path": "/usr/local/bin/audiofwd",
  "audiofwd_remote_socket": "/run/user/1000/audiofwd.sock",
  "audiofwd_args": ["--bitrate-kbps=192", "--min-jitter-ms=40"],
  "mic_forwarding": false
}
```

`wprs` forwards the remote `audiofwdd` socket via SSH `-L` (requesting
`IPQoS=af41` on the SSH mux unless overridden), wires a shared `--av-sync-shm`
path between `wprsc` and `audiofwd` for local AV lip-sync, supervises local
`audiofwd` alongside `wprsc` (via `systemd-run --user` or detached fallback),
and tears both down on `wprs detach` / `wprs detach --all`.

## Tuning Options

### `audiofwdd` (remote)

- `--socket <PATH>`: Unix socket path when not socket-activated (default
  `$XDG_RUNTIME_DIR/audiofwd.sock`, mode `0600`, env `AUDIOFWD_SOCKET`).
- `--backend <auto|pipewire|pulse>`: audio capture/playback backend (default
  `auto`, env `AUDIOFWD_BACKEND`). `auto` loads `libpipewire-0.3.so.0` in-process
  when PipeWire is reachable and falls back to `parec`/`pacat` otherwise;
  `pipewire` fails loudly if PipeWire is unavailable; `pulse` uses `parec`/`pacat`.
- `--quic-listen <HOST:PORT>` (`--features quic`): listen for mutually
  authenticated `iroh` QUIC audio connections (`wprs/audio/1`, reliable priority
  control stream + unreliable `AudioPacket` datagrams).
- `--quic-key <PATH>` (`--features quic`): `0o600` Ed25519 server private key
  path (default `$XDG_STATE_HOME/audiofwd/quic-server.key`).
- `--quic-authorized-clients <PATH>` (`--features quic`): static Ed25519
  `EndpointId` allowlist (default `$XDG_CONFIG_HOME/audiofwd/authorized_clients`).
- `--sink-name <NAME>`: persistent null sink name (default `audiofwd_sink`, env
  `AUDIOFWD_SINK_NAME`).
- `--sink-description <DESC>`: `device.description` property for a newly
  created sink (default `audiofwd`).
- `--set-default-sink <BOOL>`: mark a newly created sink as default (default
  `true`).
- `--no-create-sink`: do not load `module-null-sink` at startup.
- `--bitrate-kbps <16..=510>`: default Opus bitrate in kbps (default `128`).
- `--frame-ms <10|20>`: default Opus frame duration in milliseconds (default
  `20`).
- `--dtx <BOOL>`: enable DTX silence suppression by default (default `true`).
- `--allow-mic <BOOL>`: allow clients to opt into reverse mono microphone
  forwarding (default `true`; clients still disable mic capture by default).
- `--mic-source-name <NAME>`: persistent virtual microphone source name created
  lazily on first mic-enabled attach (default `audiofwd_mic`, env
  `AUDIOFWD_MIC_SOURCE_NAME`).
- `--mic-source-description <DESC>`: `device.description` for the virtual
  microphone source (default `audiofwd-mic`).
- `--set-default-mic-source <BOOL>`: mark a newly created virtual mic as the
  default source (default `true`).
- `--no-create-mic-source`: skip creating the virtual mic modules.
- `--log-level <LEVEL>`: log filter (`error`, `warn`, `info`, `debug`, `trace`).

### `audiofwd` (local)

- `--socket <PATH>`: forwarded `audiofwdd` socket path (default
  `$XDG_RUNTIME_DIR/audiofwd.sock`, env `AUDIOFWD_SOCKET`).
- `--backend <auto|pipewire|pulse|coreaudio>`: audio playback/capture backend
  (default `auto`, env `AUDIOFWD_BACKEND`; selects CoreAudio on macOS, or
  PipeWire with PulseAudio CLI fallback on Linux).
- `--quic-connect <ENDPOINT_ID@HOST:PORT>` (`--features quic`): connect directly
  to `audiofwdd --quic-listen` over mutually authenticated `iroh` QUIC
  (`wprs/audio/1`, conflicts with `--socket`).
- `--quic-key <PATH>` (`--features quic`): `0o600` Ed25519 client private key
  path (default `$XDG_STATE_HOME/audiofwd/quic-client.key`).
- `--device <SINK>`: optional local playback sink name (PulseAudio/PipeWire
  sink on Linux, CoreAudio device UID on macOS).
- `--bitrate-kbps <16..=510>`: optional per-session bitrate override requested
  from `audiofwdd`.
- `--dtx <BOOL>`: optional per-session DTX override (`true` or `false`).
- `--frame-ms <10|20>`: optional Opus frame duration override (`10` or `20` ms).
- `--min-jitter-ms <MS>`: minimum adaptive jitter buffer depth (default `40`).
- `--max-jitter-ms <MS>`: maximum adaptive jitter buffer depth (default `240`).
- `--av-sync-shm <PATH>`: optional 64-byte `0o600` seqlock shm path shared with
  `wprsc` for shared-host `CLOCK_MONOTONIC` AV lip-sync.
- `--output-latency-ms <MS>`: optional estimated local playback sink latency
  for AV lip-sync telemetry.
- `--reconnect <BOOL>`: reconnect with bounded backoff (`200ms..5s`) on
  disconnect (default `true`).
- `--mic [BOOL]`: opt into reverse mono VoIP (`Signal::Voice`, `media.role=phone`)
  microphone capture (`false` by default, env `AUDIOFWD_MIC`).
- `--mic-device <SOURCE>`: optional local PulseAudio/PipeWire microphone source.
- `--mic-bitrate-kbps <16..=510>`: reverse mono mic Opus bitrate (default `30`).
- `--mic-dtx <BOOL>`: enable reverse mic DTX silence suppression (default
  `true`).
- `--log-level <LEVEL>`: log filter (`error`, `warn`, `info`, `debug`, `trace`).
