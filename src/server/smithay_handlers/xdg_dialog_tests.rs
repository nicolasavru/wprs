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

use super::*;

#[test]
fn test_xdg_dialog_registry_lifecycle_already_used_recreate_and_inert_after_toplevel_destroy() {
    let mut reg: XdgDialogRegistry<u32, &'static str> = XdgDialogRegistry::new();
    assert_eq!(reg.live_dialog_count(), 0);
    assert!(!reg.has_dialog_for_toplevel(&10));

    // Create a dialog for toplevel 10; duplicate creation is rejected.
    let h1 = reg
        .create(10, "tl-10")
        .expect("First dialog on toplevel 10 must succeed.");
    assert_eq!(reg.live_dialog_count(), 1);
    assert!(reg.has_dialog_for_toplevel(&10));
    assert_eq!(reg.target(h1), Some(&"tl-10"));
    assert_eq!(reg.create(10, "tl-10-dup"), None);

    // Explicit destroy removes the mapping (idempotent) and permits re-creation.
    assert_eq!(reg.destroy_dialog(h1), Some("tl-10"));
    assert_eq!(reg.destroy_dialog(h1), None);
    assert_eq!(reg.live_dialog_count(), 0);
    assert!(!reg.has_dialog_for_toplevel(&10));
    assert_eq!(reg.target(h1), None);

    let h2 = reg
        .create(10, "tl-10-second")
        .expect("Recreating dialog after destroy must succeed.");
    assert_ne!(h1, h2);
    assert_eq!(reg.live_dialog_count(), 1);

    // Destroying the toplevel detaches h2 so h2 becomes strictly inert even if
    // the client later reuses key 10 for a brand-new toplevel.
    assert_eq!(reg.on_toplevel_destroyed(&10), Some("tl-10-second"));
    assert_eq!(reg.on_toplevel_destroyed(&10), None);
    assert_eq!(reg.live_dialog_count(), 0);
    assert_eq!(reg.target(h2), None);

    let h3 = reg
        .create(10, "tl-10-reused")
        .expect("New toplevel reusing key 10 must be allowed to create a dialog.");
    assert_eq!(reg.live_dialog_count(), 1);

    // Late destroy on stale inert handle h2 must not affect h3.
    assert_eq!(reg.destroy_dialog(h2), None);
    assert_eq!(reg.live_dialog_count(), 1);
    assert_eq!(reg.target(h3), Some(&"tl-10-reused"));

    assert_eq!(reg.destroy_dialog(h3), Some("tl-10-reused"));
    assert_eq!(reg.live_dialog_count(), 0);
}
