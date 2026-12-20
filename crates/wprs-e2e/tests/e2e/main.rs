// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! In-process end-to-end integration test suite exercising the full
//! `RemoteApp <-> wprsd <-> Unix socket <-> wprsc <-> MockHost` pipeline.

#![cfg(not(miri))]

mod harness;
mod mock_host;
mod pipe_io;
#[cfg(test)]
mod protocol_fuzzer;
mod remote_app;
#[cfg(test)]
mod tests;
