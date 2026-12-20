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

//! Integration test exercising live runtime `dlopen("libpipewire-0.3.so.0")`
//! initialization, properties, thread loop, and context creation/teardown.

use std::env;
use std::path::Path;
use std::ptr;

use audiofwd::pipewire_abi::PipeWireLib;

const KNOWN_SYSTEM_PIPEWIRE_PATHS: &[&str] = &[
    "/usr/lib/x86_64-linux-gnu/libpipewire-0.3.so.0",
    "/usr/lib/aarch64-linux-gnu/libpipewire-0.3.so.0",
    "/usr/lib64/libpipewire-0.3.so.0",
    "/usr/lib/libpipewire-0.3.so.0",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg_attr(miri, ignore)]
    fn live_dlopen_pipewire_initializes_properties_and_context() {
        let host_has_libpipewire = KNOWN_SYSTEM_PIPEWIRE_PATHS
            .iter()
            .any(|path| Path::new(path).exists());

        let lib = match PipeWireLib::load() {
            Ok(lib) => lib,
            Err(err) => {
                let require_in_ci = cfg!(target_os = "linux") && env::var_os("CI").is_some();
                assert!(
                    !host_has_libpipewire && !require_in_ci,
                    "libpipewire-0.3.so.0 must load in Linux CI or when present on this host: {err:#}",
                );
                return;
            },
        };

        let version = lib.library_version();
        assert!(
            !version.is_empty(),
            "PipeWire library version string must not be empty",
        );

        // Exercise live pw_properties + pw_thread_loop + pw_context lifecycle
        // without requiring an active PipeWire user daemon socket.
        // SAFETY:
        // `lib` is a live `Arc<PipeWireLib>` after `pw_init(NULL, NULL)`. Every C
        // pointer is checked for null and destroyed in strict reverse creation order.
        unsafe {
            let props = (lib.pw_properties_new_string)(c"".as_ptr());
            assert!(!props.is_null(), "pw_properties_new_string returned null");
            assert!(
                (lib.pw_properties_set)(
                    props,
                    c"application.name".as_ptr(),
                    c"audiofwd-test".as_ptr(),
                ) >= 0
            );
            assert!(
                (lib.pw_properties_set)(props, c"priority.session".as_ptr(), c"0".as_ptr()) >= 0
            );

            let thread_loop =
                (lib.pw_thread_loop_new)(c"audiofwd-dlopen-test".as_ptr(), ptr::null());
            assert!(!thread_loop.is_null(), "pw_thread_loop_new returned null");

            let pw_loop = (lib.pw_thread_loop_get_loop)(thread_loop);
            assert!(!pw_loop.is_null(), "pw_thread_loop_get_loop returned null");

            // `pw_context_new` takes ownership of `props` even on failure.
            let context = (lib.pw_context_new)(pw_loop, props, 0);
            assert!(!context.is_null(), "pw_context_new returned null");

            (lib.pw_context_destroy)(context);
            (lib.pw_thread_loop_destroy)(thread_loop);
        }
    }
}
