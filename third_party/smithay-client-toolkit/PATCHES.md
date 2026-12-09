# Local Patches to `smithay-client-toolkit` 0.21.1

This directory contains `smithay-client-toolkit` 0.21.1 (MIT license; see `LICENSE.txt`)
patched minimally to compile on macOS (`target_vendor = "apple"`), tracked upstream in
<https://github.com/Smithay/client-toolkit/issues/476>.

## Changes vs upstream crates.io `smithay-client-toolkit` 0.21.1

1. `src/data_device_manager/data_offer.rs` (`receive`) and
   `src/primary_selection/offer.rs` (`PrimarySelectionOffer::receive`):
   use `rustix::pipe::pipe()` followed by `rustix::io::fcntl_setfd(..., FdFlags::CLOEXEC)`
   on `#[cfg(target_vendor = "apple")]` because `rustix` gates `pipe_with` / `PipeFlags`
   out on Apple targets (Darwin has no `pipe2` syscall). Linux and other Unix targets keep
   the exact original `pipe_with(PipeFlags::CLOEXEC)` call unchanged.
2. Omitted `examples/` and `[[example]]` targets from `Cargo.toml` to keep the vendored
   patch minimal.

Remove this directory and the `[patch.crates-io]` entry in the workspace `Cargo.toml`
once an upstream `smithay-client-toolkit` release includes Apple `pipe` support.
