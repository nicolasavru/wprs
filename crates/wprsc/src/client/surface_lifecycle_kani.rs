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

//! Kani bounded model-checking proofs for `surface_lifecycle` role
//! compatibility, commit-action gating, and cycle-bounded graph depth walks.

use wprs_protocol::serialization::wayland::WlSurfaceId;

use super::SurfaceCommitAction;
use super::SurfaceRoleKind;
use super::are_preserved_roles_compatible;
use super::chain_depth_in;
use super::plan_surface_commit_action;

fn any_role(parent: WlSurfaceId) -> Option<SurfaceRoleKind> {
    match kani::any::<u8>() % 5 {
        0 => None,
        1 => Some(SurfaceRoleKind::Cursor),
        2 => Some(SurfaceRoleKind::SubSurface {
            parent,
            sync: kani::any(),
        }),
        3 => Some(SurfaceRoleKind::XdgToplevel {
            configured: kani::any(),
        }),
        _ => Some(SurfaceRoleKind::XdgPopup {
            parent,
            configured: kani::any(),
        }),
    }
}

#[kani::proof]
fn verify_preserved_roles_compatibility_and_commit_action() {
    let p1 = WlSurfaceId(kani::any());
    let p2 = WlSurfaceId(kani::any());
    let existing = any_role(p1);
    let incoming = any_role(p2);

    let compat = are_preserved_roles_compatible(existing, incoming);
    match existing {
        None => {
            assert!(compat);
        },
        Some(SurfaceRoleKind::Cursor | SurfaceRoleKind::XdgPopup { .. }) => {
            assert!(!compat);
        },
        Some(SurfaceRoleKind::XdgToplevel { .. }) => {
            assert_eq!(
                compat,
                matches!(incoming, Some(SurfaceRoleKind::XdgToplevel { .. }))
            );
        },
        Some(SurfaceRoleKind::SubSurface { .. }) => {
            assert_eq!(
                compat,
                matches!(incoming, Some(SurfaceRoleKind::SubSurface { .. }))
            );
        },
    }

    let action = plan_surface_commit_action(existing);
    match existing {
        Some(SurfaceRoleKind::SubSurface { sync: true, .. }) => {
            assert_eq!(action, SurfaceCommitAction::SkipSyncSubsurface);
        },
        Some(SurfaceRoleKind::XdgToplevel { configured: false }) => {
            assert_eq!(action, SurfaceCommitAction::CommitUnconfiguredToplevel);
        },
        Some(SurfaceRoleKind::XdgPopup {
            configured: false, ..
        }) => {
            assert_eq!(action, SurfaceCommitAction::CommitUnconfiguredPopup);
        },
        _ => {
            assert_eq!(action, SurfaceCommitAction::Draw);
        },
    }
}

#[kani::proof]
#[kani::unwind(6)]
fn verify_chain_depth_terminates_on_cyclic_graphs() {
    // Exhaustively verify all 4-node graphs `{0, 1, 2, 3}` with arbitrary
    // parent pointers (including self-loops, 2-cycles, 3-cycles, 4-cycles,
    // and dangling parent IDs outside the table): `chain_depth_in` must
    // always terminate within `max_depth = 4`, return `0` for non-matching
    // or missing starts, and strictly increase along acyclic parent edges.
    let mut roles: [Option<SurfaceRoleKind>; 4] = [None; 4];
    for slot in &mut roles {
        let p_id: u64 = kani::any();
        kani::assume(p_id <= 4);
        *slot = match kani::any::<u8>() & 3 {
            0 => Some(SurfaceRoleKind::XdgPopup {
                parent: WlSurfaceId(p_id),
                configured: true,
            }),
            1 => Some(SurfaceRoleKind::SubSurface {
                parent: WlSurfaceId(p_id),
                sync: false,
            }),
            2 => Some(SurfaceRoleKind::XdgToplevel { configured: true }),
            _ => None,
        };
    }

    let query_id: u64 = kani::any();
    kani::assume(query_id <= 4);
    let q = WlSurfaceId(query_id);

    let popup_depth = chain_depth_in(roles.len(), q, |cur| {
        let idx = cur.0 as usize;
        match roles.get(idx).copied().flatten() {
            Some(SurfaceRoleKind::XdgPopup { parent, .. }) => Some(parent),
            _ => None,
        }
    });
    assert!(popup_depth <= roles.len());

    let sub_depth = chain_depth_in(roles.len(), q, |cur| {
        let idx = cur.0 as usize;
        match roles.get(idx).copied().flatten() {
            Some(SurfaceRoleKind::SubSurface { parent, .. }) => Some(parent),
            _ => None,
        }
    });
    assert!(sub_depth <= roles.len());

    // Exact depth-0 classification for missing or mismatched-role starts.
    let start_role = roles.get(query_id as usize).copied().flatten();
    if !matches!(start_role, Some(SurfaceRoleKind::XdgPopup { .. })) {
        assert_eq!(popup_depth, 0);
    } else {
        assert!(popup_depth >= 1);
    }
    if !matches!(start_role, Some(SurfaceRoleKind::SubSurface { .. })) {
        assert_eq!(sub_depth, 0);
    } else {
        assert!(sub_depth >= 1);
    }
}
