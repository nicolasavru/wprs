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

//! Live `dlopen("libpipewire-0.3.so.0")` integration test.

use std::env;
use std::path::Path;
use std::ptr;

use wprs_shadow::pipewire_abi::PipeWireLib;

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
    fn dlopen_libpipewire_creates_and_destroys_loop_context_and_properties() {
        let host_has_libpipewire = KNOWN_SYSTEM_PIPEWIRE_PATHS
            .iter()
            .any(|path| Path::new(path).exists());
        let lib = match PipeWireLib::load() {
            Ok(lib) => lib,
            Err(err) => {
                assert!(
                    !host_has_libpipewire && env::var_os("CI").is_none(),
                    "libpipewire-0.3.so.0 must load in CI or when present on the host: {err:#}",
                );
                return;
            },
        };
        let version = lib.library_version();
        assert!(
            version.contains('.'),
            "unexpected PipeWire library version {version:?}"
        );

        // SAFETY:
        // `lib` owns the loaded `libpipewire-0.3.so.0` handle for the duration of
        // this test. All C strings are static NUL-terminated literals, and every
        // created PipeWire object is checked for null and destroyed in reverse
        // creation order before returning.
        unsafe {
            let props = (lib.pw_properties_new_string)(c"media.type=Video".as_ptr());
            assert!(!props.is_null(), "pw_properties_new_string returned null");
            assert!(
                (lib.pw_properties_set)(props, c"media.role".as_ptr(), c"Screen".as_ptr()) >= 0,
                "pw_properties_set failed"
            );
            (lib.pw_properties_free)(props);

            let thread_loop = (lib.pw_thread_loop_new)(c"wprs-shadow-test".as_ptr(), ptr::null());
            assert!(!thread_loop.is_null(), "pw_thread_loop_new returned null");

            let pw_loop = (lib.pw_thread_loop_get_loop)(thread_loop);
            assert!(!pw_loop.is_null(), "pw_thread_loop_get_loop returned null");

            let context = (lib.pw_context_new)(pw_loop, ptr::null_mut(), 0);
            assert!(!context.is_null(), "pw_context_new returned null");

            assert_eq!(
                (lib.pw_thread_loop_start)(thread_loop),
                0,
                "pw_thread_loop_start failed"
            );
            (lib.pw_thread_loop_lock)(thread_loop);
            (lib.pw_thread_loop_unlock)(thread_loop);
            (lib.pw_thread_loop_stop)(thread_loop);

            (lib.pw_context_destroy)(context);
            (lib.pw_thread_loop_destroy)(thread_loop);
        }
    }
}
