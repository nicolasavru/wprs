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

//! Client-side Wayland protocol bindings for `xdg-session-management-v1`.
//!
//! Generated via `wayland-scanner` from the official
//! `protocols/xdg-session-management-v1.xml` (v1) protocol definition.

// TODO(upstream): Replace this module and `protocols/xdg-session-management-v1.xml` with
// `wayland_protocols::xdg::session_management::v1` once `wayland-protocols`
// exposes `protocols/staging/xdg-session-management/xdg-session-management-v1.xml`
// (shipped in 0.32.13's crate tarball, but not yet wired into `src/xdg.rs`).

#[allow(
    dead_code,
    missing_docs,
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    unused_imports,
    unused_unsafe,
    unused_variables,
    clippy::all,
    clippy::pedantic
)]
mod generated {
    pub mod client {
        //! Client-side API of `xdg-session-management-v1`.
        use smithay_client_toolkit::reexports::client as wayland_client;
        use smithay_client_toolkit::reexports::protocols::xdg::shell::client::xdg_toplevel;
        use wayland_client::backend as wayland_backend;

        pub mod __interfaces {
            use smithay_client_toolkit::reexports::client as wayland_client;
            use smithay_client_toolkit::reexports::protocols::xdg::shell::client::__interfaces::XDG_TOPLEVEL_INTERFACE;
            use smithay_client_toolkit::reexports::protocols::xdg::shell::client::__interfaces::xdg_toplevel_interface;
            use wayland_client::backend as wayland_backend;
            wayland_scanner::generate_interfaces!("../../protocols/xdg-session-management-v1.xml");
        }
        use self::__interfaces::XDG_SESSION_MANAGER_V1_INTERFACE;
        use self::__interfaces::XDG_SESSION_V1_INTERFACE;
        use self::__interfaces::XDG_TOPLEVEL_SESSION_V1_INTERFACE;

        wayland_scanner::generate_client_code!("../../protocols/xdg-session-management-v1.xml");
    }

    #[cfg(test)]
    pub mod server {
        //! Test-only server-side API of `xdg-session-management-v1` for mock
        //! host Wayland compositor unit tests.
        use wayland_protocols::xdg::shell::server::xdg_toplevel;
        use wayland_server;
        use wayland_server::backend as wayland_backend;

        pub mod __interfaces {
            use wayland_protocols::xdg::shell::server::__interfaces::XDG_TOPLEVEL_INTERFACE;
            use wayland_protocols::xdg::shell::server::__interfaces::xdg_toplevel_interface;
            use wayland_server;
            use wayland_server::backend as wayland_backend;
            wayland_scanner::generate_interfaces!("../../protocols/xdg-session-management-v1.xml");
        }
        use self::__interfaces::XDG_SESSION_MANAGER_V1_INTERFACE;
        use self::__interfaces::XDG_SESSION_V1_INTERFACE;
        use self::__interfaces::XDG_TOPLEVEL_SESSION_V1_INTERFACE;

        wayland_scanner::generate_server_code!("../../protocols/xdg-session-management-v1.xml");
    }
}

pub use self::generated::client;
#[cfg(test)]
pub use self::generated::server;
