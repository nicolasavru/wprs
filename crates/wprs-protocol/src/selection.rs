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

//! Unified clipboard and primary selection state machine shared by `wprsd`
//! and `wprsc`.

use std::mem;

use crate::serialization::wayland::SelectionId;
use crate::serialization::wayland::SelectionKind;
use crate::serialization::wayland::SelectionMessage;
use crate::serialization::wayland::TransferId;

/// Maximum number of MIME types retained per selection or drag-and-drop offer.
pub const MAX_MIME_TYPES: usize = 256;

/// Maximum UTF-8 byte length of a single MIME type string.
pub const MAX_MIME_TYPE_LEN: usize = 256;

/// Returns `true` when `mime_type` is non-empty, within [`MAX_MIME_TYPE_LEN`],
/// and free of NUL or Unicode/ASCII control characters.
pub fn is_valid_mime_type(mime_type: &str) -> bool {
    !mime_type.is_empty()
        && mime_type.len() <= MAX_MIME_TYPE_LEN
        && !mime_type.chars().any(char::is_control)
}

/// Appends `mime_type` to `mime_types` when valid, unique, and below
/// [`MAX_MIME_TYPES`]. Returns `true` when inserted.
pub fn push_mime_type(mime_types: &mut Vec<String>, mime_type: String) -> bool {
    if !is_valid_mime_type(&mime_type)
        || mime_types.len() >= MAX_MIME_TYPES
        || mime_types.contains(&mime_type)
    {
        return false;
    }
    mime_types.push(mime_type);
    true
}

/// Filters, deduplicates, and caps `mime_types` using [`push_mime_type`].
pub fn sanitize_mime_types(mime_types: impl IntoIterator<Item = String>) -> Vec<String> {
    let mut out = Vec::new();
    for mime_type in mime_types {
        push_mime_type(&mut out, mime_type);
    }
    out
}

/// Echo-suppression marker MIME type appended to proxy selection sources
/// installed on a host compositor so our own offers are ignored when echoed
/// back by the compositor.
pub const SELECTION_ECHO_MARKER_MIME: &str = "_wprs_marker";

/// Returns `true` if `mime_types` contains [`SELECTION_ECHO_MARKER_MIME`].
pub fn is_echo_offer(mime_types: &[String]) -> bool {
    mime_types.iter().any(|m| m == SELECTION_ECHO_MARKER_MIME)
}

/// Returns `mime_types` with any existing marker deduplicated and one trailing
/// [`SELECTION_ECHO_MARKER_MIME`] appended.
pub fn with_echo_marker(mime_types: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(mime_types.len() + 1);
    out.extend(
        mime_types
            .iter()
            .filter(|m| m.as_str() != SELECTION_ECHO_MARKER_MIME)
            .cloned(),
    );
    out.push(SELECTION_ECHO_MARKER_MIME.to_string());
    out
}

/// Removes any [`SELECTION_ECHO_MARKER_MIME`] entries from an incoming offer.
pub fn strip_echo_marker(mut mime_types: Vec<String>) -> Vec<String> {
    mime_types.retain(|m| m != SELECTION_ECHO_MARKER_MIME);
    mime_types
}

/// Prefix for per-drag echo markers appended to host DnD sources so `wprsc` can
/// identify its own echoed remote drags on `wl_data_device.enter` and let
/// `wprsd` short-circuit same-host `wl_data_offer.receive` locally.
pub const DND_ECHO_MARKER_PREFIX: &str = "_wprs_dnd_";

/// Formats the per-drag echo marker MIME type for `source_id`.
pub fn dnd_echo_marker(source_id: u64) -> String {
    format!("{DND_ECHO_MARKER_PREFIX}{source_id}")
}

/// Parses a per-drag echo marker MIME type back into its `source_id`.
pub fn parse_dnd_echo_marker(mime: &str) -> Option<u64> {
    mime.strip_prefix(DND_ECHO_MARKER_PREFIX)?.parse().ok()
}

/// Returns `mime_types` with any existing `_wprs_dnd_*` entries stripped and
/// one trailing marker for `source_id` appended.
pub fn with_dnd_echo_marker(mime_types: &[String], source_id: u64) -> Vec<String> {
    let mut out = Vec::with_capacity(mime_types.len() + 1);
    out.extend(
        mime_types
            .iter()
            .filter(|m| !m.starts_with(DND_ECHO_MARKER_PREFIX))
            .cloned(),
    );
    out.push(dnd_echo_marker(source_id));
    out
}

/// Extracts the first valid `_wprs_dnd_<source_id>` marker (if any) and removes
/// all `_wprs_dnd_*` entries from `mime_types`.
///
/// Must run **before** [`sanitize_mime_types`] so a full [`MAX_MIME_TYPES`]
/// offer with a trailing marker never loses the marker to truncation.
pub fn extract_and_strip_dnd_echo_marker(mime_types: Vec<String>) -> (Vec<String>, Option<u64>) {
    let mut source_id = None;
    let mut cleaned = Vec::with_capacity(mime_types.len());
    for mime in mime_types {
        if mime.starts_with(DND_ECHO_MARKER_PREFIX) {
            if source_id.is_none() {
                source_id = parse_dnd_echo_marker(&mime);
            }
        } else {
            cleaned.push(mime);
        }
    }
    (cleaned, source_id)
}

/// Resolves the host Wayland input serial to pass to `set_selection`.
///
/// Prefers the mapped host `peer_serial` forwarded from `wprsd` when present,
/// falling back to the most recently observed input serial without consuming
/// it so repeated clipboard/primary selections within the same focus or click
/// remain valid.
pub fn resolve_selection_serial(
    kind: SelectionKind,
    peer_serial: Option<u32>,
    last_implicit_grab_serial: Option<u32>,
    last_mouse_down_serial: Option<u32>,
) -> Option<u32> {
    peer_serial.or(match kind {
        SelectionKind::Clipboard => last_implicit_grab_serial,
        SelectionKind::Primary => last_mouse_down_serial.or(last_implicit_grab_serial),
    })
}

/// Host compositor data-control protocol selected for background selection
/// synchronization without focus or input serials.
#[derive(Debug, Copy, Clone, Hash, Eq, PartialEq)]
pub enum DataControlProtocol {
    /// `ext_data_control_v1` (supports clipboard and primary selection).
    ExtV1,
    /// `zwlr_data_control_v1` v2 (supports clipboard and primary selection).
    WlrV2,
    /// `zwlr_data_control_v1` v1 (supports clipboard only; primary selection
    /// falls back to `zwp_primary_selection_device_v1`).
    WlrV1,
}

impl DataControlProtocol {
    /// Selects the highest-priority host data-control protocol from the
    /// advertised global versions of `ext_data_control_manager_v1` and
    /// `zwlr_data_control_manager_v1`.
    ///
    /// Priority: `ext_data_control_v1` > `zwlr_data_control_v1` v2 >
    /// `zwlr_data_control_v1` v1 > `None` (`wl_data_device` fallback).
    pub const fn select(ext_version: Option<u32>, wlr_version: Option<u32>) -> Option<Self> {
        if let Some(version) = ext_version
            && version >= 1
        {
            return Some(Self::ExtV1);
        }
        match wlr_version {
            Some(version) if version >= 2 => Some(Self::WlrV2),
            Some(1) => Some(Self::WlrV1),
            _ => None,
        }
    }

    /// Returns whether this data-control protocol manages `kind`.
    pub const fn handles(self, kind: SelectionKind) -> bool {
        match (self, kind) {
            (Self::ExtV1 | Self::WlrV2, SelectionKind::Clipboard | SelectionKind::Primary) => true,
            (Self::WlrV1, SelectionKind::Clipboard) => true,
            (Self::WlrV1, SelectionKind::Primary) => false,
        }
    }
}

/// Active host selection transport backend for a single [`SelectionKind`].
#[derive(Debug, Copy, Clone, Hash, Eq, PartialEq)]
pub enum HostSelectionBackend {
    DataControl(DataControlProtocol),
    DataDevice,
}

/// Resolves which host backend owns `kind` given the seat's active
/// (non-revoked) data-control protocol.
pub const fn active_selection_backend(
    active_data_control: Option<DataControlProtocol>,
    kind: SelectionKind,
) -> HostSelectionBackend {
    match active_data_control {
        Some(protocol) if protocol.handles(kind) => HostSelectionBackend::DataControl(protocol),
        _ => HostSelectionBackend::DataDevice,
    }
}

/// Active ownership of a single [`SelectionKind`] slot.
#[derive(Debug, Default, Clone, Eq, PartialEq, Hash)]
pub enum SelectionOwner<L, P> {
    #[default]
    Empty,
    /// Owned by the local Wayland side (remote apps on `wprsd`; host desktop
    /// apps on `wprsc`).
    Local {
        selection_id: SelectionId,
        mime_types: Vec<String>,
        handle: L,
    },
    /// Proxied from the remote peer (host desktop on `wprsd`; remote apps on
    /// `wprsc`).
    Peer {
        selection_id: SelectionId,
        mime_types: Vec<String>,
        handle: P,
    },
}

/// Result of installing a new local selection offer into a slot.
#[derive(Debug)]
pub enum SetLocalOutcome<L, P> {
    /// Offer contained [`SELECTION_ECHO_MARKER_MIME`] and was ignored to break
    /// echo loops.
    IgnoredEcho,
    /// Slot transitioned to [`SelectionOwner::Local`], returning the previous
    /// owner and any outbound [`SelectionMessage::Offer`] to send to the peer.
    Updated {
        previous: SelectionOwner<L, P>,
        outbound_offer: Option<SelectionMessage>,
    },
}

/// Result of clearing a local or active selection slot.
#[derive(Debug)]
pub enum ClearOutcome<L, P> {
    /// Slot did not match the clear precondition and was left untouched.
    Unchanged,
    /// Slot transitioned to [`SelectionOwner::Empty`], returning the previous
    /// owner and any outbound clear [`SelectionMessage::Offer`].
    Cleared {
        previous: SelectionOwner<L, P>,
        outbound_offer: Option<SelectionMessage>,
    },
}

/// Result of applying an incoming peer [`SelectionMessage::Offer`].
#[derive(Debug)]
pub enum ApplyPeerOutcome<L, P> {
    /// Peer offer was ignored because the session is locked.
    IgnoredLocked,
    /// Peer offer carried an older [`SelectionId`] than an already-applied peer
    /// offer or clear for this [`SelectionKind`] in the current connection.
    IgnoredStale,
    /// Peer sent an empty clear offer, but the slot was not peer-owned.
    NoChange,
    /// Backend could not materialize a proxy handle (for example, missing seat
    /// or unsupported primary-selection protocol).
    BackendUnavailable,
    /// Peer sent an empty clear offer and cleared the active peer-owned slot.
    ClearedPeer { previous: P },
    /// Peer offer replaced the slot, returning the previous owner for cleanup
    /// and an optional empty clear [`SelectionMessage::Offer`] when a prior
    /// [`SelectionOwner::Local`] selection was displaced (preventing split-brain
    /// `(Peer, Peer)` or `(Peer, Empty)` states when concurrent offers cross in
    /// flight).
    Applied {
        previous: SelectionOwner<L, P>,
        outbound_clear: Option<SelectionMessage>,
    },
}

/// Unified per-[`SelectionKind`] selection state machine shared by `wprsd` and
/// `wprsc`.
///
/// Generic over the local-side handle `L` (client source on `wprsd`; host offer
/// on `wprsc`) and peer-proxy handle `P` (`()` on `wprsd`; host proxy source on
/// `wprsc`), keeping protocol invariants testable in pure Rust and allowing
/// alternate host backends (such as data-control protocols) to plug directly
/// into the same state machine.
#[derive(Debug, Clone, Eq, PartialEq, Hash)]
pub struct SelectionCoordinator<L, P> {
    slots: [SelectionOwner<L, P>; 2],
    next_selection_id: u64,
    next_transfer_id: u64,
    last_peer_selection_id: [u64; 2],
    local_advertised: [bool; 2],
    pending_clear_resync: [bool; 2],
}

impl<L, P> Default for SelectionCoordinator<L, P> {
    fn default() -> Self {
        Self::new()
    }
}

impl<L, P> SelectionCoordinator<L, P> {
    pub fn new() -> Self {
        Self {
            slots: [SelectionOwner::Empty, SelectionOwner::Empty],
            next_selection_id: 1,
            next_transfer_id: 1,
            last_peer_selection_id: [0; 2],
            local_advertised: [false; 2],
            pending_clear_resync: [false; 2],
        }
    }

    pub fn allocate_selection_id(&mut self) -> SelectionId {
        let id = self.next_selection_id;
        self.next_selection_id = self
            .next_selection_id
            .checked_add(1)
            .expect("SelectionId counter overflowed u64");
        SelectionId(id)
    }

    pub fn allocate_transfer_id(&mut self) -> TransferId {
        let id = self.next_transfer_id;
        self.next_transfer_id = self
            .next_transfer_id
            .checked_add(1)
            .expect("TransferId counter overflowed u64");
        TransferId(id)
    }

    #[inline]
    pub fn slot(&self, kind: SelectionKind) -> &SelectionOwner<L, P> {
        &self.slots[kind.index()]
    }

    #[inline]
    pub fn slot_mut(&mut self, kind: SelectionKind) -> &mut SelectionOwner<L, P> {
        &mut self.slots[kind.index()]
    }

    /// Records a newly advertised local selection for `kind`.
    ///
    /// Offers carrying [`SELECTION_ECHO_MARKER_MIME`] are ignored without
    /// mutating the slot. When `suppressed` is `true` (for example, while the
    /// host session is locked), the local selection is retained for later
    /// resync without emitting an outbound [`SelectionMessage::Offer`].
    pub fn set_local(
        &mut self,
        kind: SelectionKind,
        mime_types: Vec<String>,
        serial: Option<u32>,
        handle: L,
        suppressed: bool,
    ) -> SetLocalOutcome<L, P> {
        if is_echo_offer(&mime_types) {
            return SetLocalOutcome::IgnoredEcho;
        }
        let mime_types = sanitize_mime_types(mime_types);
        let selection_id = self.allocate_selection_id();
        let idx = kind.index();
        self.local_advertised[idx] |= !suppressed;
        self.pending_clear_resync[idx] = false;
        let outbound_offer = (!suppressed).then(|| SelectionMessage::Offer {
            kind,
            selection_id,
            serial,
            mime_types: mime_types.clone(),
        });
        let previous = mem::replace(
            self.slot_mut(kind),
            SelectionOwner::Local {
                selection_id,
                mime_types,
                handle,
            },
        );
        SetLocalOutcome::Updated {
            previous,
            outbound_offer,
        }
    }

    /// Clears `kind` if and only if it is currently [`SelectionOwner::Local`]
    /// and `predicate` accepts the active local handle.
    pub fn clear_local_if(
        &mut self,
        kind: SelectionKind,
        suppressed: bool,
        predicate: impl FnOnce(&L) -> bool,
    ) -> ClearOutcome<L, P> {
        let should_clear = match self.slot(kind) {
            SelectionOwner::Local { handle, .. } => predicate(handle),
            SelectionOwner::Empty | SelectionOwner::Peer { .. } => false,
        };
        if !should_clear {
            return ClearOutcome::Unchanged;
        }
        let idx = kind.index();
        let selection_id = self.allocate_selection_id();
        let previous = mem::replace(self.slot_mut(kind), SelectionOwner::Empty);
        if suppressed {
            self.pending_clear_resync[idx] |= self.local_advertised[idx];
        } else {
            self.pending_clear_resync[idx] = false;
        }
        self.local_advertised[idx] = false;
        let outbound_offer = (!suppressed).then_some(SelectionMessage::Offer {
            kind,
            selection_id,
            serial: None,
            mime_types: Vec::new(),
        });
        ClearOutcome::Cleared {
            previous,
            outbound_offer,
        }
    }

    /// Clears `kind` if it is currently [`SelectionOwner::Local`].
    pub fn clear_local_if_owned(
        &mut self,
        kind: SelectionKind,
        suppressed: bool,
    ) -> ClearOutcome<L, P> {
        self.clear_local_if(kind, suppressed, |_| true)
    }

    /// Clears `kind` unconditionally when non-empty (both `Local` and `Peer`),
    /// used when a focused client explicitly requests `set_selection(None)`.
    pub fn clear_selection(
        &mut self,
        kind: SelectionKind,
        serial: Option<u32>,
        suppressed: bool,
    ) -> ClearOutcome<L, P> {
        if matches!(self.slot(kind), SelectionOwner::Empty) {
            return ClearOutcome::Unchanged;
        }
        let idx = kind.index();
        let selection_id = self.allocate_selection_id();
        let previous = mem::replace(self.slot_mut(kind), SelectionOwner::Empty);
        if suppressed {
            self.pending_clear_resync[idx] |= self.local_advertised[idx];
        } else {
            self.pending_clear_resync[idx] = false;
        }
        self.local_advertised[idx] = false;
        let outbound_offer = (!suppressed).then_some(SelectionMessage::Offer {
            kind,
            selection_id,
            serial,
            mime_types: Vec::new(),
        });
        ClearOutcome::Cleared {
            previous,
            outbound_offer,
        }
    }

    /// Applies an incoming peer [`SelectionMessage::Offer`].
    ///
    /// Rejects stale offers carrying a [`SelectionId`] lower than the highest
    /// peer [`SelectionId`] already processed for `kind` on this connection.
    /// Empty `mime_types` clears the slot only if it is currently peer-owned
    /// so a racing clear from the peer cannot clobber a newer local selection.
    pub fn apply_peer_offer(
        &mut self,
        kind: SelectionKind,
        selection_id: SelectionId,
        mime_types: Vec<String>,
        locked: bool,
        build_handle: impl FnOnce(&[String]) -> Option<P>,
    ) -> ApplyPeerOutcome<L, P> {
        let slot_idx = kind.index();
        if locked {
            if selection_id.0 != 0 {
                self.last_peer_selection_id[slot_idx] =
                    self.last_peer_selection_id[slot_idx].max(selection_id.0);
            }
            return ApplyPeerOutcome::IgnoredLocked;
        }
        if selection_id.0 != 0 && selection_id.0 < self.last_peer_selection_id[slot_idx] {
            return ApplyPeerOutcome::IgnoredStale;
        }
        let mime_types = sanitize_mime_types(strip_echo_marker(mime_types));
        if mime_types.is_empty() {
            self.last_peer_selection_id[slot_idx] =
                self.last_peer_selection_id[slot_idx].max(selection_id.0);
            if matches!(self.slot(kind), SelectionOwner::Peer { .. }) {
                let SelectionOwner::Peer { handle, .. } =
                    mem::replace(self.slot_mut(kind), SelectionOwner::Empty)
                else {
                    unreachable!("slot matched SelectionOwner::Peer");
                };
                return ApplyPeerOutcome::ClearedPeer { previous: handle };
            }
            return ApplyPeerOutcome::NoChange;
        }

        let Some(handle) = build_handle(&mime_types) else {
            return ApplyPeerOutcome::BackendUnavailable;
        };
        self.last_peer_selection_id[slot_idx] =
            self.last_peer_selection_id[slot_idx].max(selection_id.0);
        let previous = mem::replace(
            self.slot_mut(kind),
            SelectionOwner::Peer {
                selection_id,
                mime_types,
                handle,
            },
        );
        self.local_advertised[slot_idx] = false;
        self.pending_clear_resync[slot_idx] = false;
        let outbound_clear = matches!(previous, SelectionOwner::Local { .. }).then(|| {
            let clear_id = self.allocate_selection_id();
            SelectionMessage::Offer {
                kind,
                selection_id: clear_id,
                serial: None,
                mime_types: Vec::new(),
            }
        });
        ApplyPeerOutcome::Applied {
            previous,
            outbound_clear,
        }
    }

    /// Resets tracked peer [`SelectionId`] high-water marks and per-connection
    /// advertisement state on transport disconnect so a freshly connected peer
    /// starting at `SelectionId(1)` is accepted cleanly.
    pub fn reset_peer_generations(&mut self) {
        self.last_peer_selection_id = [0; 2];
        self.local_advertised = [false; 2];
        self.pending_clear_resync = [false; 2];
    }

    /// Clears every [`SelectionOwner::Peer`] slot across all [`SelectionKind`]s
    /// without disturbing [`SelectionOwner::Local`] slots.
    pub fn clear_all_peer(&mut self) -> Vec<(SelectionKind, P)> {
        let mut cleared = Vec::new();
        for kind in SelectionKind::ALL {
            if matches!(self.slot(kind), SelectionOwner::Peer { .. }) {
                let SelectionOwner::Peer { handle, .. } =
                    mem::replace(self.slot_mut(kind), SelectionOwner::Empty)
                else {
                    unreachable!("slot matched SelectionOwner::Peer");
                };
                cleared.push((kind, handle));
            }
        }
        cleared
    }

    /// Re-advertises every non-empty [`SelectionOwner::Local`] slot with a
    /// fresh monotonic [`SelectionId`] (and emits deferred clear offers for any
    /// previously advertised local slot cleared while suppressed), so pre-lock
    /// in-flight offers or stale read requests cannot survive across unlock.
    pub fn resync_local_offers(&mut self) -> Vec<SelectionMessage> {
        let mut offers = Vec::new();
        for kind in SelectionKind::ALL {
            let idx = kind.index();
            let needs_resync = matches!(
                self.slot(kind),
                SelectionOwner::Local { mime_types, .. } if !mime_types.is_empty()
            );
            if needs_resync {
                let fresh_id = self.allocate_selection_id();
                self.local_advertised[idx] = true;
                self.pending_clear_resync[idx] = false;
                let SelectionOwner::Local {
                    selection_id,
                    mime_types,
                    ..
                } = self.slot_mut(kind)
                else {
                    unreachable!("slot matched SelectionOwner::Local");
                };
                *selection_id = fresh_id;
                offers.push(SelectionMessage::Offer {
                    kind,
                    selection_id: fresh_id,
                    serial: None,
                    mime_types: mime_types.clone(),
                });
            } else if self.pending_clear_resync[idx] {
                self.pending_clear_resync[idx] = false;
                self.local_advertised[idx] = false;
                let clear_id = self.allocate_selection_id();
                offers.push(SelectionMessage::Offer {
                    kind,
                    selection_id: clear_id,
                    serial: None,
                    mime_types: Vec::new(),
                });
            }
        }
        offers
    }

    /// Validates an incoming peer [`SelectionMessage::Read`] against the active
    /// local selection for `kind`.
    ///
    /// Rejects reads when locked, when `kind` is not locally owned, when
    /// `selection_id` has been superseded, or when `mime_type` is not offered.
    pub fn local_handle_for_read(
        &self,
        kind: SelectionKind,
        selection_id: SelectionId,
        mime_type: &str,
        locked: bool,
    ) -> Option<&L> {
        if locked {
            return None;
        }
        match self.slot(kind) {
            SelectionOwner::Local {
                selection_id: active_id,
                mime_types,
                handle,
            } if *active_id == selection_id && mime_types.iter().any(|m| m == mime_type) => {
                Some(handle)
            },
            SelectionOwner::Empty | SelectionOwner::Local { .. } | SelectionOwner::Peer { .. } => {
                None
            },
        }
    }

    /// Returns `true` if `kind` currently holds a peer-proxied selection
    /// matching `selection_id` and advertising `mime_type` while unlocked.
    pub fn matches_peer_read(
        &self,
        kind: SelectionKind,
        selection_id: SelectionId,
        mime_type: &str,
        locked: bool,
    ) -> bool {
        if locked {
            return false;
        }
        matches!(
            self.slot(kind),
            SelectionOwner::Peer {
                selection_id: active_id,
                mime_types,
                ..
            } if *active_id == selection_id && mime_types.iter().any(|m| m == mime_type)
        )
    }

    /// Returns the active peer [`SelectionId`] if `kind` is currently
    /// peer-owned, unlocked, `predicate` matches the active peer handle, and
    /// `mime_type` is advertised.
    pub fn peer_read_selection_id(
        &self,
        kind: SelectionKind,
        mime_type: &str,
        locked: bool,
        predicate: impl FnOnce(&P) -> bool,
    ) -> Option<SelectionId> {
        if locked {
            return None;
        }
        match self.slot(kind) {
            SelectionOwner::Peer {
                selection_id,
                mime_types,
                handle,
            } if predicate(handle) && mime_types.iter().any(|m| m == mime_type) => {
                Some(*selection_id)
            },
            SelectionOwner::Empty | SelectionOwner::Local { .. } | SelectionOwner::Peer { .. } => {
                None
            },
        }
    }

    /// Removes and returns the active peer proxy handle for `kind` if and only
    /// if `predicate` matches it, preventing a stale cancellation event from
    /// clobbering a newer superseding proxy source.
    pub fn take_peer_if(
        &mut self,
        kind: SelectionKind,
        predicate: impl FnOnce(&P) -> bool,
    ) -> Option<P> {
        let matches = match self.slot(kind) {
            SelectionOwner::Peer { handle, .. } => predicate(handle),
            SelectionOwner::Empty | SelectionOwner::Local { .. } => false,
        };
        if !matches {
            return None;
        }
        let SelectionOwner::Peer { handle, .. } =
            mem::replace(self.slot_mut(kind), SelectionOwner::Empty)
        else {
            unreachable!("slot matched SelectionOwner::Peer");
        };
        Some(handle)
    }
}

#[cfg(kani)]
#[path = "selection_kani.rs"]
mod kani_proofs;

#[cfg(test)]
#[path = "selection_tests.rs"]
mod tests;
