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

//! Standalone desktop shell forwarding bridge over Unix stream sockets.
//!
//! `shellfwdd` runs on a remote Linux host (standalone or under user systemd
//! socket activation), claims `org.freedesktop.Notifications` (and optionally
//! `org.kde.StatusNotifierWatcher` and `org.freedesktop.portal.Desktop` /
//! `org.freedesktop.portal.Settings`) on the remote session D-Bus, allocates
//! non-zero notification IDs immediately without stalling remote applications
//! on WAN RTT (or closes detached notifications immediately with reason `4`),
//! caches live remote `org.kde.StatusNotifierItem` / `com.canonical.dbusmenu`
//! state for instant reconnect replay, caches the last synced desktop
//! appearance, interface, and font-rendering settings across transient
//! disconnects (optionally updating an atomic per-session `FONTCONFIG_FILE`
//! overlay), and relays notifications, tray interactions, and theme updates to
//! a single active `shellfwd` client with clean client displacement and 0% idle
//! CPU while detached.
//!
//! `shellfwd` runs on the local workstation, connects over a forwarded Unix
//! socket (for example via SSH `-L`) with bounded exponential reconnect
//! backoff, queries the local `org.freedesktop.Notifications` daemon's
//! capabilities, translates remote notification IDs to local IDs, optionally
//! prepends a configured host prefix, optionally proxies remote tray items and
//! DBusMenus locally (`--tray`), optionally syncs local
//! `org.freedesktop.portal.Settings` desktop appearance and font rendering
//! (`--theme`), and relays interactions and signals back to `shellfwdd`.

#[cfg(not(loom))]
pub mod client;
#[cfg(not(loom))]
pub mod dbus;
pub mod fontconfig;
pub mod notifications;
pub mod protocol;
pub mod server;
pub mod systemd;
pub mod theme;
#[cfg(not(loom))]
pub mod theme_dbus;
pub mod time;
pub mod tray;
#[cfg(not(loom))]
pub mod tray_dbus;
