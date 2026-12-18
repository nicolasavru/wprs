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
fn test_dnd_action_conversions_and_metadata() {
    assert_eq!(
        smithay_action_to_sctk(SmithayDndAction::None),
        SctkDndAction::empty()
    );
    assert_eq!(
        smithay_action_to_sctk(SmithayDndAction::Copy),
        SctkDndAction::Copy
    );
    assert_eq!(
        smithay_action_to_sctk(SmithayDndAction::Move),
        SctkDndAction::Move
    );
    assert_eq!(
        smithay_action_to_sctk(SmithayDndAction::Ask),
        SctkDndAction::Ask
    );

    assert_eq!(
        smithay_actions_to_sctk(&[SmithayDndAction::Copy, SmithayDndAction::Move]),
        SctkDndAction::Copy | SctkDndAction::Move
    );
    assert_eq!(
        smithay_actions_to_sctk(&[SmithayDndAction::None]),
        SctkDndAction::empty()
    );

    assert_eq!(
        sctk_single_action_to_smithay(SctkDndAction::empty()),
        SmithayDndAction::None
    );
    assert_eq!(
        sctk_single_action_to_smithay(SctkDndAction::Copy),
        SmithayDndAction::Copy
    );
    assert_eq!(
        sctk_single_action_to_smithay(SctkDndAction::Move),
        SmithayDndAction::Move
    );
    assert_eq!(
        sctk_single_action_to_smithay(SctkDndAction::Ask),
        SmithayDndAction::Ask
    );

    // v3 preserves exact action bitflags; v2 defaults to Copy.
    let meta_v3 = sctk_actions_to_source_metadata(
        vec!["text/plain".to_owned()],
        SctkDndAction::Copy | SctkDndAction::Ask,
        3,
    );
    assert_eq!(meta_v3.mime_types, vec!["text/plain"]);
    assert_eq!(
        meta_v3.dnd_actions.as_slice(),
        &[SmithayDndAction::Copy, SmithayDndAction::Ask]
    );

    let meta_v2 = sctk_actions_to_source_metadata(
        vec!["text/uri-list".to_owned()],
        SctkDndAction::empty(),
        2,
    );
    assert_eq!(meta_v2.dnd_actions.as_slice(), &[SmithayDndAction::Copy]);
}

#[test]
fn test_resolve_incoming_offer_response_explicit_and_validated_fallback() {
    // When Smithay's `XWmDnd::handle_status` does not call `Source::accepted`,
    // `validated == false` must reject even if `choose_action` passed `Copy`.
    assert_eq!(
        resolve_incoming_offer_response(None, false, SmithayDndAction::Copy, Some("text/plain")),
        (None, SctkDndAction::empty(), SctkDndAction::empty())
    );
    assert_eq!(
        resolve_incoming_offer_response(None, true, SmithayDndAction::Copy, Some("text/plain")),
        (
            Some("text/plain".to_owned()),
            SctkDndAction::Copy,
            SctkDndAction::Copy,
        )
    );
    assert_eq!(
        resolve_incoming_offer_response(None, true, SmithayDndAction::Move, Some("text/plain")),
        (
            Some("text/plain".to_owned()),
            SctkDndAction::Move,
            SctkDndAction::Move,
        )
    );
    assert_eq!(
        resolve_incoming_offer_response(None, true, SmithayDndAction::None, Some("text/plain")),
        (None, SctkDndAction::empty(), SctkDndAction::empty())
    );
    assert_eq!(
        resolve_incoming_offer_response(None, true, SmithayDndAction::Copy, None),
        (None, SctkDndAction::empty(), SctkDndAction::empty())
    );

    // Explicit `Source::accepted` takes precedence over `validated` fallback.
    assert_eq!(
        resolve_incoming_offer_response(
            Some(Some("text/html")),
            false,
            SmithayDndAction::Move,
            Some("text/plain"),
        ),
        (
            Some("text/html".to_owned()),
            SctkDndAction::Move,
            SctkDndAction::Move,
        )
    );
    assert_eq!(
        resolve_incoming_offer_response(
            Some(None),
            true,
            SmithayDndAction::Copy,
            Some("text/plain"),
        ),
        (None, SctkDndAction::empty(), SctkDndAction::empty())
    );
}

#[test]
fn test_effective_outgoing_action_and_start_actions() {
    // Rejecting MIME always forces None regardless of action or protocol version.
    assert_eq!(
        effective_outgoing_action(None, SmithayDndAction::Copy, 3),
        SmithayDndAction::None
    );
    assert_eq!(
        effective_outgoing_action(None, SmithayDndAction::Copy, 2),
        SmithayDndAction::None
    );
    // v3 uses the compositor-selected action; v2 defaults to Copy once accepted.
    assert_eq!(
        effective_outgoing_action(Some("text/plain"), SmithayDndAction::None, 3),
        SmithayDndAction::None
    );
    assert_eq!(
        effective_outgoing_action(Some("text/plain"), SmithayDndAction::Move, 3),
        SmithayDndAction::Move
    );
    assert_eq!(
        effective_outgoing_action(Some("text/plain"), SmithayDndAction::None, 2),
        SmithayDndAction::Copy
    );

    // Outgoing start actions wait for `XdndPosition` unless fallback is allowed.
    assert_eq!(resolve_outgoing_start_actions(&[], false), None);
    assert_eq!(
        resolve_outgoing_start_actions(&[], true),
        Some(SctkDndAction::Copy)
    );
    assert_eq!(
        resolve_outgoing_start_actions(&[SmithayDndAction::Copy, SmithayDndAction::Move], false),
        Some(SctkDndAction::Copy | SctkDndAction::Move)
    );
}

#[test]
fn test_can_finish_outer_offer_clamp_probe_and_leave_suppression() {
    assert!(!can_finish_outer_offer(2, SctkDndAction::Copy));
    assert!(!can_finish_outer_offer(3, SctkDndAction::empty()));
    assert!(!can_finish_outer_offer(3, SctkDndAction::Ask));
    assert!(!can_finish_outer_offer(
        3,
        SctkDndAction::Copy | SctkDndAction::Move
    ));
    assert!(can_finish_outer_offer(3, SctkDndAction::Copy));
    assert!(can_finish_outer_offer(3, SctkDndAction::Move));

    assert_eq!(
        clamp_probe_point((200.0, 150.0), (200, 150)),
        (199.0, 149.0).into()
    );
    assert_eq!(
        clamp_probe_point((-5.0, -2.0), (200, 150)),
        (0.0, 0.0).into()
    );
    assert_eq!(
        clamp_probe_point((42.5, 17.25), (200, 150)),
        (42.5, 17.25).into()
    );
    assert_eq!(clamp_probe_point((10.0, 10.0), (0, 0)), (0.0, 0.0).into());

    assert!(!should_suppress_leave_button_release(false));
    assert!(should_suppress_leave_button_release(true));
}

#[test]
fn test_outer_bridge_offer_data_lifecycle() {
    let offer = OuterBridgeOfferData::new();
    assert!(!offer.validated());

    offer.set_validated(true);
    assert!(offer.validated());

    offer.drop();
    assert!(offer.validated());

    offer.disable();
    assert!(!offer.validated());
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_outer_wayland_dnd_source_events_and_alive_state() {
    let (tx, rx) = channel::channel();
    let metadata = sctk_actions_to_source_metadata(
        vec!["text/plain".to_owned(), "text/uri-list".to_owned()],
        SctkDndAction::Copy,
        3,
    );
    let source = OuterWaylandDndSource::new(7, metadata, tx);
    assert!(source.alive());
    assert_eq!(source.first_mime_type().as_deref(), Some("text/plain"));

    source.update_source_actions(SctkDndAction::Copy | SctkDndAction::Move);
    let updated = source.metadata().unwrap();
    assert_eq!(
        updated.dnd_actions.as_slice(),
        &[SmithayDndAction::Copy, SmithayDndAction::Move]
    );

    source.accepted(Some("text/uri-list".to_owned()));
    source.choose_action(SmithayDndAction::Move);
    source.drop_performed();
    source.finished();
    assert!(!source.alive());

    let mut received = Vec::new();
    while let Ok(ev) = rx.try_recv() {
        received.push(ev);
    }
    assert_eq!(received.len(), 4);
    assert!(matches!(
        &received[0],
        OuterSourceEvent::Accepted {
            offer_id: 7,
            mime_type: Some(m),
        } if m == "text/uri-list"
    ));
    assert!(matches!(
        &received[1],
        OuterSourceEvent::ChooseAction {
            offer_id: 7,
            action: SmithayDndAction::Move,
        }
    ));
    assert!(matches!(
        &received[2],
        OuterSourceEvent::DropPerformed { offer_id: 7 }
    ));
    assert!(matches!(
        &received[3],
        OuterSourceEvent::Finished { offer_id: 7 }
    ));
}

#[cfg(not(miri))]
mod wire {
    use std::ffi::OsStr;
    use std::io::Read;
    use std::io::Write;
    use std::os::fd::AsFd;
    use std::os::unix::net::UnixStream;
    use std::process::Stdio;
    use std::sync::Arc;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;
    use std::thread;
    use std::time::Duration;
    use std::time::Instant;

    use smithay::backend::input::ButtonState;
    use smithay::backend::input::InputTime;
    use smithay::desktop::WindowSurfaceType;
    use smithay::input::dnd::DnDGrab;
    use smithay::input::dnd::DndAction as SmithayDndAction;
    use smithay::input::dnd::Source;
    use smithay::input::dnd::SourceMetadata;
    use smithay::input::pointer::ButtonEvent;
    use smithay::input::pointer::Focus;
    use smithay::input::pointer::GrabStartData;
    use smithay::reexports::calloop::EventLoop;
    use smithay::xwayland::X11Wm;
    use smithay::xwayland::XWayland;
    use smithay::xwayland::XWaylandEvent;
    use smithay::reexports::wayland_protocols::xdg::decoration::zv1::server::zxdg_decoration_manager_v1 as outer_deco_mgr;
    use smithay::reexports::wayland_protocols::xdg::decoration::zv1::server::zxdg_decoration_manager_v1::ZxdgDecorationManagerV1 as OuterDecoManager;
    use smithay::reexports::wayland_protocols::xdg::decoration::zv1::server::zxdg_toplevel_decoration_v1 as outer_deco;
    use smithay::reexports::wayland_protocols::xdg::decoration::zv1::server::zxdg_toplevel_decoration_v1::ZxdgToplevelDecorationV1 as OuterToplevelDecoration;
    use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_popup as outer_xdg_popup;
    use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_popup::XdgPopup as OuterXdgPopup;
    use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_positioner::XdgPositioner as OuterXdgPositioner;
    use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_surface as outer_xdg_surface;
    use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_surface::XdgSurface as OuterXdgSurface;
    use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_toplevel as outer_xdg_toplevel;
    use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_toplevel::XdgToplevel as OuterXdgToplevel;
    use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_wm_base as outer_xdg_wm_base;
    use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_wm_base::XdgWmBase as OuterXdgWmBase;
    use smithay::reexports::wayland_server::Client as ServerClient;
    use smithay::reexports::wayland_server::DataInit;
    use smithay::reexports::wayland_server::Dispatch as ServerDispatch;
    use smithay::reexports::wayland_server::Display;
    use smithay::reexports::wayland_server::DisplayHandle;
    use smithay::reexports::wayland_server::GlobalDispatch;
    use smithay::reexports::wayland_server::New;
    use smithay::reexports::wayland_server::Resource;
    use smithay::reexports::wayland_server::backend::ClientData;
    use smithay::reexports::wayland_server::backend::ClientId as ServerClientId;
    use smithay::reexports::wayland_server::backend::DisconnectReason;
    use smithay::reexports::wayland_server::protocol::wl_buffer::WlBuffer as OuterWlBuffer;
    use smithay::reexports::wayland_server::protocol::wl_callback::WlCallback as OuterWlCallback;
    use smithay::reexports::wayland_server::protocol::wl_compositor as outer_compositor;
    use smithay::reexports::wayland_server::protocol::wl_compositor::WlCompositor as OuterWlCompositor;
    use smithay::reexports::wayland_server::protocol::wl_data_device as outer_dd;
    use smithay::reexports::wayland_server::protocol::wl_data_device::WlDataDevice as OuterWlDataDevice;
    use smithay::reexports::wayland_server::protocol::wl_data_device_manager as outer_ddm;
    use smithay::reexports::wayland_server::protocol::wl_data_device_manager::DndAction as ServerDndAction;
    use smithay::reexports::wayland_server::protocol::wl_data_device_manager::WlDataDeviceManager as OuterWlDataDeviceManager;
    use smithay::reexports::wayland_server::protocol::wl_data_offer as outer_do;
    use smithay::reexports::wayland_server::protocol::wl_data_offer::WlDataOffer as OuterWlDataOffer;
    use smithay::reexports::wayland_server::protocol::wl_data_source as outer_ds;
    use smithay::reexports::wayland_server::protocol::wl_data_source::WlDataSource as OuterWlDataSource;
    use smithay::reexports::wayland_server::protocol::wl_fixes as outer_fixes;
    use smithay::reexports::wayland_server::protocol::wl_fixes::WlFixes as OuterWlFixes;
    use smithay::reexports::wayland_server::protocol::wl_keyboard::WlKeyboard as OuterWlKeyboard;
    use smithay::reexports::wayland_server::protocol::wl_output::WlOutput as OuterWlOutput;
    use smithay::reexports::wayland_server::protocol::wl_pointer as outer_pointer;
    use smithay::reexports::wayland_server::protocol::wl_pointer::WlPointer as OuterWlPointer;
    use smithay::reexports::wayland_server::protocol::wl_region::WlRegion as OuterWlRegion;
    use smithay::reexports::wayland_server::protocol::wl_seat as outer_seat;
    use smithay::reexports::wayland_server::protocol::wl_seat::WlSeat as OuterWlSeat;
    use smithay::reexports::wayland_server::protocol::wl_shm as outer_shm;
    use smithay::reexports::wayland_server::protocol::wl_shm::WlShm as OuterWlShm;
    use smithay::reexports::wayland_server::protocol::wl_shm_pool as outer_shm_pool;
    use smithay::reexports::wayland_server::protocol::wl_shm_pool::WlShmPool as OuterWlShmPool;
    use smithay::reexports::wayland_server::protocol::wl_subcompositor as outer_subcompositor;
    use smithay::reexports::wayland_server::protocol::wl_subcompositor::WlSubcompositor as OuterWlSubcompositor;
    use smithay::reexports::wayland_server::protocol::wl_subsurface::WlSubsurface as OuterWlSubsurface;
    use smithay::reexports::wayland_server::protocol::wl_surface as outer_surface;
    use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface as OuterWlSurface;
    use smithay::utils::IsAlive;
    use smithay::utils::SERIAL_COUNTER;
    use smithay_client_toolkit::reexports::client::Connection;
    use smithay_client_toolkit::reexports::client::Dispatch as ClientDispatch;
    use smithay_client_toolkit::reexports::client::EventQueue;
    use smithay_client_toolkit::reexports::client::Proxy;
    use smithay_client_toolkit::reexports::client::QueueHandle;
    use smithay_client_toolkit::reexports::client::globals::GlobalList;
    use smithay_client_toolkit::reexports::client::globals::registry_queue_init;
    use smithay_client_toolkit::reexports::client::protocol::wl_callback;
    use smithay_client_toolkit::reexports::client::protocol::wl_compositor::WlCompositor as InnerWlCompositor;
    use smithay_client_toolkit::reexports::client::protocol::wl_registry;
    use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface as InnerWlSurface;
    use smithay_client_toolkit::seat::pointer::BTN_LEFT;
    use smithay_client_toolkit::shell::WaylandSurface;
    use x11rb::CURRENT_TIME;
    use x11rb::connection::Connection as X11Connection;
    use x11rb::protocol::Event as X11Event;
    use x11rb::protocol::xproto::Atom;
    use x11rb::protocol::xproto::AtomEnum;
    use x11rb::protocol::xproto::ClientMessageEvent;
    use x11rb::protocol::xproto::ConnectionExt as X11ConnectionExt;
    use x11rb::protocol::xproto::CreateWindowAux;
    use x11rb::protocol::xproto::EventMask;
    use x11rb::protocol::xproto::MapState;
    use x11rb::protocol::xproto::PropMode;
    use x11rb::protocol::xproto::Property;
    use x11rb::protocol::xproto::SELECTION_NOTIFY_EVENT;
    use x11rb::protocol::xproto::SelectionNotifyEvent;
    use x11rb::protocol::xproto::WindowClass;
    use x11rb::rust_connection::RustConnection;
    use x11rb::wrapper::ConnectionExt as X11WrapperExt;

    use super::*;
    use crate::pipe_pump;
    use crate::serialization::wayland::Mode as SerMode;
    use crate::serialization::wayland::OutputInfo;
    use crate::serialization::wayland::Subpixel as SerSubpixel;
    use crate::serialization::wayland::Transform as SerTransform;
    use crate::xwayland_xdg_shell::WprsState;
    use crate::xwayland_xdg_shell::XWaylandSurface;
    use crate::xwayland_xdg_shell::compositor::DecorationBehavior;
    use crate::xwayland_xdg_shell::compositor::TestXWaylandClientData;
    use crate::xwayland_xdg_shell::decoration::MotifDecorationPolicy;

    struct DummyClientData;
    impl ClientData for DummyClientData {
        fn initialized(&self, _client_id: ServerClientId) {}
        fn disconnected(&self, _client_id: ServerClientId, _reason: DisconnectReason) {}
    }

    #[derive(Debug, Clone, Eq, PartialEq)]
    enum OuterEvent {
        SourceOffer(u32, String),
        SourceSetActions(u32, ServerDndAction),
        SourceDestroy(u32),
        StartDrag {
            source_id: Option<u32>,
            origin_id: u32,
            icon_id: Option<u32>,
            serial: u32,
        },
        OfferAccept(u32, Option<String>),
        OfferSetActions(u32, ServerDndAction, ServerDndAction),
        OfferReceive(u32, String),
        OfferFinish(u32),
        OfferDestroy(u32),
        DecoSetMode(outer_deco::Mode),
        FixesDestroyRegistry(u32),
        FixesDestroy,
    }

    #[derive(Default)]
    struct OuterDndHost {
        events: Vec<OuterEvent>,
        data_device: Option<OuterWlDataDevice>,
        pointer: Option<OuterWlPointer>,
        surfaces: Vec<OuterWlSurface>,
        toplevel_surfaces: Vec<(OuterWlSurface, OuterXdgSurface, OuterXdgToplevel)>,
        toplevel_decorations: Vec<OuterToplevelDecoration>,
        sources: Vec<OuterWlDataSource>,
        pending_callbacks: Vec<OuterWlCallback>,
        offer_receive_payloads: Vec<(String, Vec<u8>)>,
        next_configure_serial: u32,
    }

    impl GlobalDispatch<OuterWlShm, ()> for OuterDndHost {
        fn bind(
            _state: &mut Self,
            _dh: &DisplayHandle,
            _client: &ServerClient,
            resource: New<OuterWlShm>,
            _global_data: &(),
            data_init: &mut DataInit<'_, Self>,
        ) {
            let shm = data_init.init(resource, ());
            shm.format(outer_shm::Format::Argb8888);
            shm.format(outer_shm::Format::Xrgb8888);
        }
    }

    impl ServerDispatch<OuterWlShm, ()> for OuterDndHost {
        fn request(
            _state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlShm,
            request: outer_shm::Request,
            _data: &(),
            _dh: &DisplayHandle,
            data_init: &mut DataInit<'_, Self>,
        ) {
            if let outer_shm::Request::CreatePool { id, .. } = request {
                data_init.init(id, ());
            }
        }
    }

    impl ServerDispatch<OuterWlShmPool, ()> for OuterDndHost {
        fn request(
            _state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlShmPool,
            request: outer_shm_pool::Request,
            _data: &(),
            _dh: &DisplayHandle,
            data_init: &mut DataInit<'_, Self>,
        ) {
            if let outer_shm_pool::Request::CreateBuffer { id, .. } = request {
                data_init.init(id, ());
            }
        }
    }

    impl ServerDispatch<OuterWlBuffer, ()> for OuterDndHost {
        fn request(
            _state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlBuffer,
            _request: <OuterWlBuffer as Resource>::Request,
            _data: &(),
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
        }
    }

    impl GlobalDispatch<OuterWlCompositor, ()> for OuterDndHost {
        fn bind(
            _state: &mut Self,
            _dh: &DisplayHandle,
            _client: &ServerClient,
            resource: New<OuterWlCompositor>,
            _global_data: &(),
            data_init: &mut DataInit<'_, Self>,
        ) {
            data_init.init(resource, ());
        }
    }

    impl ServerDispatch<OuterWlCompositor, ()> for OuterDndHost {
        fn request(
            state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlCompositor,
            request: outer_compositor::Request,
            _data: &(),
            _dh: &DisplayHandle,
            data_init: &mut DataInit<'_, Self>,
        ) {
            match request {
                outer_compositor::Request::CreateSurface { id } => {
                    let surf = data_init.init(id, ());
                    state.surfaces.push(surf);
                },
                outer_compositor::Request::CreateRegion { id } => {
                    data_init.init(id, ());
                },
                _ => {},
            }
        }
    }

    impl ServerDispatch<OuterWlRegion, ()> for OuterDndHost {
        fn request(
            _state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlRegion,
            _request: <OuterWlRegion as Resource>::Request,
            _data: &(),
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
        }
    }

    impl ServerDispatch<OuterWlSurface, ()> for OuterDndHost {
        fn request(
            state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlSurface,
            request: outer_surface::Request,
            _data: &(),
            _dh: &DisplayHandle,
            data_init: &mut DataInit<'_, Self>,
        ) {
            if let outer_surface::Request::Frame { callback } = request {
                let cb = data_init.init(callback, ());
                state.pending_callbacks.push(cb);
            }
        }
    }

    impl ServerDispatch<OuterWlCallback, ()> for OuterDndHost {
        fn request(
            _state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlCallback,
            _request: <OuterWlCallback as Resource>::Request,
            _data: &(),
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
        }
    }

    impl GlobalDispatch<OuterWlSubcompositor, ()> for OuterDndHost {
        fn bind(
            _state: &mut Self,
            _dh: &DisplayHandle,
            _client: &ServerClient,
            resource: New<OuterWlSubcompositor>,
            _global_data: &(),
            data_init: &mut DataInit<'_, Self>,
        ) {
            data_init.init(resource, ());
        }
    }

    impl ServerDispatch<OuterWlSubcompositor, ()> for OuterDndHost {
        fn request(
            _state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlSubcompositor,
            request: outer_subcompositor::Request,
            _data: &(),
            _dh: &DisplayHandle,
            data_init: &mut DataInit<'_, Self>,
        ) {
            if let outer_subcompositor::Request::GetSubsurface { id, .. } = request {
                data_init.init(id, ());
            }
        }
    }

    impl ServerDispatch<OuterWlSubsurface, ()> for OuterDndHost {
        fn request(
            _state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlSubsurface,
            _request: <OuterWlSubsurface as Resource>::Request,
            _data: &(),
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
        }
    }

    impl GlobalDispatch<OuterXdgWmBase, ()> for OuterDndHost {
        fn bind(
            _state: &mut Self,
            _dh: &DisplayHandle,
            _client: &ServerClient,
            resource: New<OuterXdgWmBase>,
            _global_data: &(),
            data_init: &mut DataInit<'_, Self>,
        ) {
            data_init.init(resource, ());
        }
    }

    impl ServerDispatch<OuterXdgWmBase, ()> for OuterDndHost {
        fn request(
            _state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterXdgWmBase,
            request: outer_xdg_wm_base::Request,
            _data: &(),
            _dh: &DisplayHandle,
            data_init: &mut DataInit<'_, Self>,
        ) {
            match request {
                outer_xdg_wm_base::Request::CreatePositioner { id } => {
                    data_init.init(id, ());
                },
                outer_xdg_wm_base::Request::GetXdgSurface { id, surface } => {
                    data_init.init(id, surface);
                },
                _ => {},
            }
        }
    }

    impl ServerDispatch<OuterXdgPositioner, ()> for OuterDndHost {
        fn request(
            _state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterXdgPositioner,
            _request: <OuterXdgPositioner as Resource>::Request,
            _data: &(),
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
        }
    }

    impl ServerDispatch<OuterXdgSurface, OuterWlSurface> for OuterDndHost {
        fn request(
            state: &mut Self,
            _client: &ServerClient,
            resource: &OuterXdgSurface,
            request: outer_xdg_surface::Request,
            wl_surface: &OuterWlSurface,
            _dh: &DisplayHandle,
            data_init: &mut DataInit<'_, Self>,
        ) {
            match request {
                outer_xdg_surface::Request::GetToplevel { id } => {
                    let toplevel = data_init.init(id, resource.clone());
                    state.next_configure_serial += 1;
                    let serial = state.next_configure_serial;
                    toplevel.configure(0, 0, Vec::new());
                    resource.configure(serial);
                    state
                        .toplevel_surfaces
                        .push((wl_surface.clone(), resource.clone(), toplevel));
                },
                outer_xdg_surface::Request::GetPopup { id, .. } => {
                    let popup = data_init.init(id, ());
                    state.next_configure_serial += 1;
                    let serial = state.next_configure_serial;
                    popup.configure(0, 0, 32, 32);
                    resource.configure(serial);
                },
                _ => {},
            }
        }
    }

    impl ServerDispatch<OuterXdgToplevel, OuterXdgSurface> for OuterDndHost {
        fn request(
            _state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterXdgToplevel,
            _request: outer_xdg_toplevel::Request,
            _data: &OuterXdgSurface,
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
        }
    }

    impl ServerDispatch<OuterXdgPopup, ()> for OuterDndHost {
        fn request(
            _state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterXdgPopup,
            _request: outer_xdg_popup::Request,
            _data: &(),
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
        }
    }

    impl GlobalDispatch<OuterDecoManager, ()> for OuterDndHost {
        fn bind(
            _state: &mut Self,
            _dh: &DisplayHandle,
            _client: &ServerClient,
            resource: New<OuterDecoManager>,
            _global_data: &(),
            data_init: &mut DataInit<'_, Self>,
        ) {
            data_init.init(resource, ());
        }
    }

    impl ServerDispatch<OuterDecoManager, ()> for OuterDndHost {
        fn request(
            state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterDecoManager,
            request: outer_deco_mgr::Request,
            _data: &(),
            _dh: &DisplayHandle,
            data_init: &mut DataInit<'_, Self>,
        ) {
            if let outer_deco_mgr::Request::GetToplevelDecoration { id, toplevel } = request {
                let xdg_surface = toplevel.data::<OuterXdgSurface>().cloned();
                let deco = data_init.init(id, (toplevel, xdg_surface));
                state.toplevel_decorations.push(deco);
            }
        }
    }

    impl ServerDispatch<OuterToplevelDecoration, (OuterXdgToplevel, Option<OuterXdgSurface>)>
        for OuterDndHost
    {
        fn request(
            state: &mut Self,
            _client: &ServerClient,
            resource: &OuterToplevelDecoration,
            request: outer_deco::Request,
            (toplevel, xdg_surface): &(OuterXdgToplevel, Option<OuterXdgSurface>),
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
            if let outer_deco::Request::SetMode {
                mode: smithay::reexports::wayland_server::WEnum::Value(mode),
            } = request
            {
                state.events.push(OuterEvent::DecoSetMode(mode));
                resource.configure(mode);
                if let Some(xdg_surface) = xdg_surface {
                    state.next_configure_serial += 1;
                    let serial = state.next_configure_serial;
                    toplevel.configure(0, 0, Vec::new());
                    xdg_surface.configure(serial);
                }
            }
        }
    }

    impl GlobalDispatch<OuterWlDataDeviceManager, ()> for OuterDndHost {
        fn bind(
            _state: &mut Self,
            _dh: &DisplayHandle,
            _client: &ServerClient,
            resource: New<OuterWlDataDeviceManager>,
            _global_data: &(),
            data_init: &mut DataInit<'_, Self>,
        ) {
            data_init.init(resource, ());
        }
    }

    impl ServerDispatch<OuterWlDataDeviceManager, ()> for OuterDndHost {
        fn request(
            state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlDataDeviceManager,
            request: outer_ddm::Request,
            _data: &(),
            _dh: &DisplayHandle,
            data_init: &mut DataInit<'_, Self>,
        ) {
            match request {
                outer_ddm::Request::CreateDataSource { id } => {
                    let src = data_init.init(id, ());
                    state.sources.push(src);
                },
                outer_ddm::Request::GetDataDevice { id, .. } => {
                    let dev = data_init.init(id, ());
                    state.data_device = Some(dev);
                },
                _ => {},
            }
        }
    }

    impl ServerDispatch<OuterWlDataDevice, ()> for OuterDndHost {
        fn request(
            state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlDataDevice,
            request: outer_dd::Request,
            _data: &(),
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
            if let outer_dd::Request::StartDrag {
                source,
                origin,
                icon,
                serial,
            } = request
            {
                state.events.push(OuterEvent::StartDrag {
                    source_id: source.map(|s| s.id().protocol_id()),
                    origin_id: origin.id().protocol_id(),
                    icon_id: icon.map(|i| i.id().protocol_id()),
                    serial,
                });
            }
        }
    }

    impl ServerDispatch<OuterWlDataSource, ()> for OuterDndHost {
        fn request(
            state: &mut Self,
            _client: &ServerClient,
            resource: &OuterWlDataSource,
            request: outer_ds::Request,
            _data: &(),
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
            let pid = resource.id().protocol_id();
            match request {
                outer_ds::Request::Offer { mime_type } => {
                    state.events.push(OuterEvent::SourceOffer(pid, mime_type));
                },
                outer_ds::Request::SetActions { dnd_actions } => {
                    let actions = dnd_actions.into_result().unwrap_or(ServerDndAction::None);
                    state
                        .events
                        .push(OuterEvent::SourceSetActions(pid, actions));
                },
                outer_ds::Request::Destroy => {
                    state.events.push(OuterEvent::SourceDestroy(pid));
                },
                _ => {},
            }
        }
    }

    impl ServerDispatch<OuterWlDataOffer, ()> for OuterDndHost {
        fn request(
            state: &mut Self,
            _client: &ServerClient,
            resource: &OuterWlDataOffer,
            request: outer_do::Request,
            _data: &(),
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
            let pid = resource.id().protocol_id();
            match request {
                outer_do::Request::Accept { mime_type, .. } => {
                    state.events.push(OuterEvent::OfferAccept(pid, mime_type));
                },
                outer_do::Request::SetActions {
                    dnd_actions,
                    preferred_action,
                } => {
                    state.events.push(OuterEvent::OfferSetActions(
                        pid,
                        dnd_actions.into_result().unwrap_or(ServerDndAction::None),
                        preferred_action
                            .into_result()
                            .unwrap_or(ServerDndAction::None),
                    ));
                },
                outer_do::Request::Receive { mime_type, fd } => {
                    state
                        .events
                        .push(OuterEvent::OfferReceive(pid, mime_type.clone()));
                    if let Some((_, payload)) = state
                        .offer_receive_payloads
                        .iter()
                        .find(|(m, _)| *m == mime_type)
                        .cloned()
                    {
                        thread::spawn(move || {
                            let mut file = std::fs::File::from(fd);
                            let _ = file.write_all(&payload);
                        });
                    }
                },
                outer_do::Request::Finish => {
                    state.events.push(OuterEvent::OfferFinish(pid));
                },
                outer_do::Request::Destroy => {
                    state.events.push(OuterEvent::OfferDestroy(pid));
                },
                _ => {},
            }
        }
    }

    impl GlobalDispatch<OuterWlSeat, ()> for OuterDndHost {
        fn bind(
            _state: &mut Self,
            _dh: &DisplayHandle,
            _client: &ServerClient,
            resource: New<OuterWlSeat>,
            _global_data: &(),
            data_init: &mut DataInit<'_, Self>,
        ) {
            let seat = data_init.init(resource, ());
            seat.name("outer-seat".to_owned());
            seat.capabilities(outer_seat::Capability::Pointer);
        }
    }

    impl ServerDispatch<OuterWlSeat, ()> for OuterDndHost {
        fn request(
            state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlSeat,
            request: outer_seat::Request,
            _data: &(),
            _dh: &DisplayHandle,
            data_init: &mut DataInit<'_, Self>,
        ) {
            match request {
                outer_seat::Request::GetPointer { id } => {
                    state.pointer = Some(data_init.init(id, ()));
                },
                outer_seat::Request::GetKeyboard { id } => {
                    data_init.init(id, ());
                },
                _ => {},
            }
        }
    }

    impl ServerDispatch<OuterWlKeyboard, ()> for OuterDndHost {
        fn request(
            _state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlKeyboard,
            _request: <OuterWlKeyboard as Resource>::Request,
            _data: &(),
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
        }
    }

    impl ServerDispatch<OuterWlPointer, ()> for OuterDndHost {
        fn request(
            _state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlPointer,
            _request: outer_pointer::Request,
            _data: &(),
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
        }
    }

    impl GlobalDispatch<OuterWlOutput, ()> for OuterDndHost {
        fn bind(
            _state: &mut Self,
            _dh: &DisplayHandle,
            _client: &ServerClient,
            resource: New<OuterWlOutput>,
            _global_data: &(),
            data_init: &mut DataInit<'_, Self>,
        ) {
            let out = data_init.init(resource, ());
            out.done();
        }
    }

    impl ServerDispatch<OuterWlOutput, ()> for OuterDndHost {
        fn request(
            _state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlOutput,
            _request: <OuterWlOutput as Resource>::Request,
            _data: &(),
            _dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
        }
    }

    impl GlobalDispatch<OuterWlFixes, ()> for OuterDndHost {
        fn bind(
            _state: &mut Self,
            _dh: &DisplayHandle,
            _client: &ServerClient,
            resource: New<OuterWlFixes>,
            _global_data: &(),
            data_init: &mut DataInit<'_, Self>,
        ) {
            data_init.init(resource, ());
        }
    }

    impl ServerDispatch<OuterWlFixes, ()> for OuterDndHost {
        fn request(
            state: &mut Self,
            _client: &ServerClient,
            _resource: &OuterWlFixes,
            request: outer_fixes::Request,
            _data: &(),
            dh: &DisplayHandle,
            _data_init: &mut DataInit<'_, Self>,
        ) {
            match request {
                outer_fixes::Request::DestroyRegistry { registry } => {
                    state.events.push(OuterEvent::FixesDestroyRegistry(
                        registry.id().protocol_id(),
                    ));
                    dh.backend_handle()
                        .destroy_object::<Self>(&registry.id())
                        .expect("destroy_object(registry) must succeed");
                },
                outer_fixes::Request::Destroy => {
                    state.events.push(OuterEvent::FixesDestroy);
                },
                _ => {},
            }
        }
    }

    #[derive(Default)]
    struct InnerClientState {
        compositor: Option<InnerWlCompositor>,
    }

    impl ClientDispatch<wl_registry::WlRegistry, ()> for InnerClientState {
        fn event(
            state: &mut Self,
            registry: &wl_registry::WlRegistry,
            event: wl_registry::Event,
            _data: &(),
            _conn: &Connection,
            qh: &QueueHandle<Self>,
        ) {
            if let wl_registry::Event::Global {
                name,
                interface,
                version,
            } = event
                && interface == "wl_compositor"
            {
                state.compositor = Some(registry.bind(name, version.min(6), qh, ()));
            }
        }
    }

    impl ClientDispatch<wl_callback::WlCallback, Arc<AtomicBool>> for InnerClientState {
        fn event(
            _state: &mut Self,
            _proxy: &wl_callback::WlCallback,
            event: wl_callback::Event,
            done: &Arc<AtomicBool>,
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
            if matches!(event, wl_callback::Event::Done { .. }) {
                done.store(true, Ordering::Release);
            }
        }
    }

    impl ClientDispatch<InnerWlCompositor, ()> for InnerClientState {
        fn event(
            _state: &mut Self,
            _proxy: &InnerWlCompositor,
            _event: <InnerWlCompositor as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    impl ClientDispatch<InnerWlSurface, ()> for InnerClientState {
        fn event(
            _state: &mut Self,
            _proxy: &InnerWlSurface,
            _event: <InnerWlSurface as Proxy>::Event,
            _data: &(),
            _conn: &Connection,
            _qh: &QueueHandle<Self>,
        ) {
        }
    }

    #[derive(Debug, Default)]
    struct MockInnerSourceState {
        alive: bool,
        metadata: SourceMetadata,
        accepted_log: Vec<Option<String>>,
        action_log: Vec<SmithayDndAction>,
        send_payload: Vec<u8>,
        send_mimes: Vec<String>,
        dropped_count: usize,
        cancelled_count: usize,
        finished_count: usize,
    }

    #[derive(Debug, Clone)]
    struct MockInnerX11Source {
        state: Arc<Mutex<MockInnerSourceState>>,
    }

    impl MockInnerX11Source {
        fn new(mime_types: Vec<String>, send_payload: Vec<u8>) -> Self {
            Self {
                state: Arc::new(Mutex::new(MockInnerSourceState {
                    alive: true,
                    metadata: SourceMetadata {
                        mime_types,
                        ..SourceMetadata::default()
                    },
                    send_payload,
                    ..MockInnerSourceState::default()
                })),
            }
        }

        fn set_actions(&self, actions: &[SmithayDndAction]) {
            let mut state = self.state.lock().unwrap();
            state.metadata.dnd_actions.clear();
            for &action in actions {
                state.metadata.dnd_actions.push(action);
            }
        }
    }

    impl IsAlive for MockInnerX11Source {
        fn alive(&self) -> bool {
            self.state.lock().unwrap().alive
        }
    }

    impl Source for MockInnerX11Source {
        fn metadata(&self) -> Option<SourceMetadata> {
            Some(self.state.lock().unwrap().metadata.clone())
        }

        fn accepted(&self, mime_type: Option<String>) {
            self.state.lock().unwrap().accepted_log.push(mime_type);
        }

        fn choose_action(&self, action: SmithayDndAction) {
            self.state.lock().unwrap().action_log.push(action);
        }

        fn send(&self, mime_type: &str, fd: OwnedFd) {
            let payload = {
                let mut state = self.state.lock().unwrap();
                state.send_mimes.push(mime_type.to_owned());
                state.send_payload.clone()
            };
            thread::spawn(move || {
                let mut file = std::fs::File::from(fd);
                let _ = file.write_all(&payload);
            });
        }

        fn drop_performed(&self) {
            self.state.lock().unwrap().dropped_count += 1;
        }

        fn cancel(&self) {
            let mut state = self.state.lock().unwrap();
            state.alive = false;
            state.cancelled_count += 1;
        }

        fn finished(&self) {
            let mut state = self.state.lock().unwrap();
            state.alive = false;
            state.finished_count += 1;
        }
    }

    fn init_outer_globals(
        mut outer_display: Display<OuterDndHost>,
        mut outer_host: OuterDndHost,
        outer_conn: &Connection,
    ) -> (
        Display<OuterDndHost>,
        OuterDndHost,
        GlobalList,
        EventQueue<WprsState>,
    ) {
        let done = Arc::new(AtomicBool::new(false));
        let done_bg = Arc::clone(&done);
        let bg = thread::spawn(move || {
            while !done_bg.load(Ordering::Acquire) {
                outer_display.dispatch_clients(&mut outer_host).unwrap();
                outer_display.flush_clients().unwrap();
                thread::sleep(Duration::from_millis(1));
            }
            outer_display.dispatch_clients(&mut outer_host).unwrap();
            outer_display.flush_clients().unwrap();
            (outer_display, outer_host)
        });

        let (globals, outer_queue) = registry_queue_init::<WprsState>(outer_conn).unwrap();
        done.store(true, Ordering::Release);
        let (outer_display, outer_host) = bg.join().unwrap();
        (outer_display, outer_host, globals, outer_queue)
    }

    struct DndHarnessInner {
        outer_display: Display<OuterDndHost>,
        outer_host: OuterDndHost,
        outer_server_client: ServerClient,
        outer_conn: Connection,
        outer_queue: EventQueue<WprsState>,
        inner_display: Display<WprsState>,
        inner_clients: Vec<(Connection, InnerWlSurface)>,
        event_loop: EventLoop<'static, WprsState>,
        state: WprsState,
    }

    struct DndHarness {
        inner: Option<DndHarnessInner>,
    }

    impl std::ops::Deref for DndHarness {
        type Target = DndHarnessInner;

        fn deref(&self) -> &Self::Target {
            self.inner.as_ref().expect("DndHarness active")
        }
    }

    impl std::ops::DerefMut for DndHarness {
        fn deref_mut(&mut self) -> &mut Self::Target {
            self.inner.as_mut().expect("DndHarness active")
        }
    }

    impl Drop for DndHarness {
        fn drop(&mut self) {
            if let Some(mut inner) = self.inner.take() {
                // Close inner client sockets and dispatch EOF before `inner_display`
                // drops so Smithay clears `PrivateSurfaceData`'s self-referential
                // `children` entries instead of leaking `WlSurface`s under LSan.
                inner.inner_clients.clear();
                let _ = inner.inner_display.dispatch_clients(&mut inner.state);
                // Flush and read any pending `wl_display.delete_id` replies on
                // `outer_conn` so SCTK's `DataOfferData` (which holds a strong
                // `WlDataOffer` -> `InnerBackend` reference until `delete_id`)
                // is removed from the client object table before drop.
                inner.sync_outer();
                if let Some(guard) = inner.outer_conn.prepare_read() {
                    let _ = guard.read();
                }
                let _ = inner.outer_queue.dispatch_pending(&mut inner.state);
            }
        }
    }

    impl DndHarness {
        fn into_inner(mut self) -> DndHarnessInner {
            self.inner.take().expect("DndHarness active")
        }

        fn new() -> Self {
            let outer_display: Display<OuterDndHost> = Display::new().unwrap();
            let mut odh = outer_display.handle();
            odh.create_global::<OuterDndHost, OuterWlShm, _>(1, ());
            odh.create_global::<OuterDndHost, OuterWlCompositor, _>(6, ());
            odh.create_global::<OuterDndHost, OuterWlSubcompositor, _>(1, ());
            odh.create_global::<OuterDndHost, OuterXdgWmBase, _>(5, ());
            odh.create_global::<OuterDndHost, OuterDecoManager, _>(1, ());
            odh.create_global::<OuterDndHost, OuterWlDataDeviceManager, _>(3, ());
            odh.create_global::<OuterDndHost, OuterWlSeat, _>(7, ());
            odh.create_global::<OuterDndHost, OuterWlFixes, _>(1, ());

            let (outer_srv_sock, outer_cli_sock) = UnixStream::pair().unwrap();
            let outer_server_client = odh
                .insert_client(outer_srv_sock, Arc::new(DummyClientData))
                .unwrap();
            let outer_host = OuterDndHost::default();

            let outer_conn = Connection::from_socket(outer_cli_sock).unwrap();
            let (outer_display, outer_host, globals, outer_queue) =
                init_outer_globals(outer_display, outer_host, &outer_conn);

            let inner_display: Display<WprsState> = Display::new().unwrap();
            let event_loop: EventLoop<WprsState> = EventLoop::try_new().unwrap();
            let state = WprsState::new_for_test(
                inner_display.handle(),
                globals,
                outer_queue.handle(),
                outer_conn.clone(),
                event_loop.handle(),
                DecorationBehavior::Auto,
            )
            .unwrap();

            let mut h = Self {
                inner: Some(DndHarnessInner {
                    outer_display,
                    outer_host,
                    outer_server_client,
                    outer_conn,
                    outer_queue,
                    inner_display,
                    inner_clients: Vec::new(),
                    event_loop,
                    state,
                }),
            };
            h.sync_outer();
            h.sync_outer();
            h
        }
    }

    impl DndHarnessInner {
        fn sync_outer(&mut self) {
            self.inner_display
                .dispatch_clients(&mut self.state)
                .unwrap();
            self.inner_display.flush_clients().unwrap();
            self.outer_conn.flush().unwrap();
            self.outer_display
                .dispatch_clients(&mut self.outer_host)
                .unwrap();
            for cb in self.outer_host.pending_callbacks.drain(..) {
                cb.done(0);
            }
            self.outer_display.flush_clients().unwrap();
            if let Some(guard) = self.outer_conn.prepare_read() {
                let _ = guard.read();
            }
            self.outer_queue.dispatch_pending(&mut self.state).unwrap();
            self.event_loop
                .dispatch(Some(Duration::from_millis(2)), &mut self.state)
                .unwrap();
            self.inner_display
                .dispatch_clients(&mut self.state)
                .unwrap();
            self.inner_display.flush_clients().unwrap();
            self.outer_conn.flush().unwrap();
            self.outer_display
                .dispatch_clients(&mut self.outer_host)
                .unwrap();
            for cb in self.outer_host.pending_callbacks.drain(..) {
                cb.done(0);
            }
            self.outer_display.flush_clients().unwrap();
        }

        fn register_test_surface(&mut self) -> (CompositorObjectId, u32) {
            let (inner_srv_sock, inner_cli_sock) = UnixStream::pair().unwrap();
            let inner_server_client = self
                .inner_display
                .handle()
                .insert_client(inner_srv_sock, Arc::new(TestXWaylandClientData::default()))
                .unwrap();
            let inner_conn = Connection::from_socket(inner_cli_sock).unwrap();
            let mut inner_queue: EventQueue<InnerClientState> = inner_conn.new_event_queue();
            let inner_qh = inner_queue.handle();
            let _reg = inner_conn.display().get_registry(&inner_qh, ());
            let mut inner_data = InnerClientState::default();

            let roundtrip = |inner_display: &mut Display<WprsState>,
                             state: &mut WprsState,
                             inner_conn: &Connection,
                             inner_queue: &mut EventQueue<InnerClientState>,
                             inner_qh: &QueueHandle<InnerClientState>,
                             inner_data: &mut InnerClientState| {
                let done = Arc::new(AtomicBool::new(false));
                let _cb = inner_conn.display().sync(inner_qh, Arc::clone(&done));
                inner_conn.flush().unwrap();
                inner_display.dispatch_clients(state).unwrap();
                inner_display.flush_clients().unwrap();
                while !done.load(Ordering::Acquire) {
                    inner_queue.blocking_dispatch(inner_data).unwrap();
                }
            };

            roundtrip(
                &mut self.inner_display,
                &mut self.state,
                &inner_conn,
                &mut inner_queue,
                &inner_qh,
                &mut inner_data,
            );
            let inner_surface = inner_data
                .compositor
                .as_ref()
                .unwrap()
                .create_surface(&inner_qh, ());
            inner_surface.commit();
            roundtrip(
                &mut self.inner_display,
                &mut self.state,
                &inner_conn,
                &mut inner_queue,
                &inner_qh,
                &mut inner_data,
            );

            let comp_wl_surface: OuterWlSurface = inner_server_client
                .object_from_protocol_id(&self.state.dh, inner_surface.id().protocol_id())
                .unwrap();
            let comp_id = comp_wl_surface.id();
            let xws = {
                let outer = self.state.outer.as_ref().unwrap();
                XWaylandSurface::new(
                    &comp_wl_surface,
                    &outer.client_state.compositor_state,
                    &outer.client_state.qh,
                    &mut self.state.surface_bimap,
                )
                .unwrap()
            };
            let outer_proto_id = xws.wl_surface().id().protocol_id();
            self.state.surfaces.insert(comp_id.clone(), xws);
            self.inner_clients.push((inner_conn, inner_surface));
            self.sync_outer();
            (comp_id, outer_proto_id)
        }

        fn install_mock_x11_drag(&mut self, source: MockInnerX11Source) {
            let pointer = self.state.compositor_state.seat.get_pointer().unwrap();
            let serial = SERIAL_COUNTER.next_serial();
            self.state.compositor_state.pressed_buttons.insert(BTN_LEFT);
            pointer.button(
                &mut self.state,
                &ButtonEvent {
                    time: InputTime::from_millis(10),
                    button: BTN_LEFT,
                    serial,
                    state: ButtonState::Pressed,
                },
            );
            let start_data = GrabStartData {
                focus: None,
                button: BTN_LEFT,
                location: (50.0, 60.0).into(),
            };
            let grab = DnDGrab::new_pointer(
                &self.state.compositor_state.dh,
                start_data,
                source,
                self.state.compositor_state.seat.clone(),
            );
            pointer.set_grab(&mut self.state, grab, serial, Focus::Keep);
            assert!(self.state.is_inner_x11_dnd_grab_active());
        }
    }

    #[test]
    fn test_xwayland_dnd_outgoing_lifecycle_and_pipe_relay_wire() {
        let mut h = DndHarness::new();
        let (comp_id, outer_origin_id) = h.register_test_surface();
        let seat = h.state.client_state().unwrap().seat_objects[0].seat.clone();
        h.state.client_state_mut().unwrap().last_pointer_press = Some((seat, 777));
        h.state
            .client_state_mut()
            .unwrap()
            .last_pointer_press_surface = Some(comp_id);

        // 96 KiB payload (>64 KiB Linux pipe buffer) exercises backpressured PipePump relay.
        let payload: Vec<u8> = (0..(96 * 1024)).map(|i| (i % 251) as u8).collect();
        let mock_source = MockInnerX11Source::new(
            vec!["text/plain".to_owned(), "text/uri-list".to_owned()],
            payload.clone(),
        );
        h.install_mock_x11_drag(mock_source.clone());

        // First motion while `dnd_actions` is still empty (before XdndPosition):
        // OuterBridge captures the source in pending state without starting
        // an actionless outer drag yet.
        assert!(h.state.on_inner_dnd_probe_motion(
            (55.0, 65.0).into(),
            SERIAL_COUNTER.next_serial(),
            InputTime::from_millis(20),
        ));
        h.sync_outer();
        assert!(!h.state.has_active_outer_drag());
        assert!(
            !h.outer_host
                .events
                .iter()
                .any(|e| matches!(e, OuterEvent::StartDrag { .. }))
        );

        // Once XdndPosition populates actions, next probe motion starts outer drag.
        mock_source.set_actions(&[SmithayDndAction::Copy, SmithayDndAction::Move]);
        assert!(h.state.on_inner_dnd_probe_motion(
            (60.0, 70.0).into(),
            SERIAL_COUNTER.next_serial(),
            InputTime::from_millis(30),
        ));
        h.sync_outer();
        assert!(h.state.has_active_outer_drag());

        let outer_source = h
            .outer_host
            .sources
            .last()
            .cloned()
            .expect("outer wl_data_source must be created");
        let outer_source_pid = outer_source.id().protocol_id();
        assert!(h.outer_host.events.contains(&OuterEvent::SourceOffer(
            outer_source_pid,
            "text/plain".to_owned(),
        )));
        assert!(h.outer_host.events.contains(&OuterEvent::SourceOffer(
            outer_source_pid,
            "text/uri-list".to_owned(),
        )));
        assert!(h.outer_host.events.contains(&OuterEvent::SourceSetActions(
            outer_source_pid,
            ServerDndAction::Copy | ServerDndAction::Move,
        )));
        assert!(h.outer_host.events.contains(&OuterEvent::StartDrag {
            source_id: Some(outer_source_pid),
            origin_id: outer_origin_id,
            icon_id: None,
            serial: 777,
        }));

        // Outer wl_data_source.action(Copy) before target(Some) stays None,
        // then target(Some("text/plain")) activates Copy, target(None) resets
        // to None, and re-accept + Move switches to Move.
        outer_source.action(ServerDndAction::Copy);
        h.sync_outer();
        assert!(mock_source.state.lock().unwrap().action_log.is_empty());

        outer_source.target(Some("text/plain".to_owned()));
        h.sync_outer();
        assert_eq!(
            mock_source.state.lock().unwrap().accepted_log,
            vec![Some("text/plain".to_owned())]
        );
        assert_eq!(
            mock_source.state.lock().unwrap().action_log,
            vec![SmithayDndAction::Copy]
        );

        outer_source.target(None);
        h.sync_outer();
        assert_eq!(
            mock_source.state.lock().unwrap().action_log,
            vec![SmithayDndAction::Copy, SmithayDndAction::None]
        );

        outer_source.target(Some("text/plain".to_owned()));
        outer_source.action(ServerDndAction::Move);
        h.sync_outer();
        assert_eq!(
            mock_source.state.lock().unwrap().action_log,
            vec![
                SmithayDndAction::Copy,
                SmithayDndAction::None,
                SmithayDndAction::Copy,
                SmithayDndAction::Move,
            ]
        );

        // Drop performed: releases inner BTN_LEFT & DnDGrab while keeping source alive.
        outer_source.dnd_drop_performed();
        h.sync_outer();
        assert!(!h.state.is_inner_x11_dnd_grab_active());
        assert!(!h.state.compositor_state.pressed_buttons.contains(&BTN_LEFT));
        assert!(mock_source.alive());
        assert!(mock_source.state.lock().unwrap().dropped_count >= 1);
        assert_eq!(mock_source.state.lock().unwrap().cancelled_count, 0);

        // Send request relays 96 KiB payload asynchronously via PipePump.
        let (read_fd, write_fd) = pipe_pump::create_nonblocking_read_pipe().unwrap();
        let reader_thread = thread::spawn(move || {
            let mut file = std::fs::File::from(read_fd);
            let mut out = Vec::new();
            let mut buf = [0u8; 4096];
            loop {
                match file.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => out.extend_from_slice(&buf[..n]),
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(1));
                    },
                    Err(err) => panic!("pipe read failed: {err}"),
                }
            }
            out
        });
        outer_source.send("text/plain".to_owned(), write_fd.as_fd());
        drop(write_fd);
        for _ in 0..200 {
            h.sync_outer();
            if h.state.pipe_pump.is_empty() && reader_thread.is_finished() {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }
        let transferred = reader_thread.join().unwrap();
        assert_eq!(transferred, payload);
        assert_eq!(
            mock_source.state.lock().unwrap().send_mimes,
            vec!["text/plain".to_owned()]
        );

        // dnd_finished completes inner source and destroys outer wl_data_source.
        h.outer_host.events.clear();
        outer_source.dnd_finished();
        h.sync_outer();
        assert!(!h.state.has_active_outer_drag());
        assert!(!mock_source.alive());
        assert_eq!(mock_source.state.lock().unwrap().finished_count, 1);
        assert!(
            h.outer_host
                .events
                .contains(&OuterEvent::SourceDestroy(outer_source_pid))
        );
        assert!(h.outer_conn.protocol_error().is_none());
    }

    #[test]
    fn test_xwayland_dnd_outgoing_cancel_missing_serial_and_teardown_order_wire() {
        let mut h = DndHarness::new();
        let (comp_id, _) = h.register_test_surface();

        // 1. Missing `last_pointer_press`: fails gracefully without panicking,
        //    cancels inner source, and releases inner DnDGrab on next loop turn.
        let src_no_serial = MockInnerX11Source::new(vec!["text/plain".to_owned()], Vec::new());
        src_no_serial.set_actions(&[SmithayDndAction::Copy]);
        h.install_mock_x11_drag(src_no_serial.clone());
        assert!(h.state.on_inner_dnd_probe_motion(
            (40.0, 40.0).into(),
            SERIAL_COUNTER.next_serial(),
            InputTime::from_millis(10),
        ));
        h.sync_outer();
        assert!(!h.state.has_active_outer_drag());
        assert!(!h.state.is_inner_x11_dnd_grab_active());
        assert!(src_no_serial.state.lock().unwrap().cancelled_count >= 1);

        // 2. Outer `wl_data_source.cancelled` cancels active drag cleanly.
        let seat = h.state.client_state().unwrap().seat_objects[0].seat.clone();
        h.state.client_state_mut().unwrap().last_pointer_press = Some((seat.clone(), 888));
        h.state
            .client_state_mut()
            .unwrap()
            .last_pointer_press_surface = Some(comp_id.clone());
        let src_cancel = MockInnerX11Source::new(vec!["text/plain".to_owned()], Vec::new());
        src_cancel.set_actions(&[SmithayDndAction::Copy]);
        h.install_mock_x11_drag(src_cancel.clone());
        assert!(h.state.on_inner_dnd_probe_motion(
            (45.0, 45.0).into(),
            SERIAL_COUNTER.next_serial(),
            InputTime::from_millis(20),
        ));
        h.sync_outer();
        assert!(h.state.has_active_outer_drag());
        let outer_src_1 = h.outer_host.sources.last().cloned().unwrap();
        let outer_src_1_pid = outer_src_1.id().protocol_id();
        h.outer_host.events.clear();

        outer_src_1.cancelled();
        h.sync_outer();
        assert!(!h.state.has_active_outer_drag());
        assert!(!h.state.is_inner_x11_dnd_grab_active());
        assert!(src_cancel.state.lock().unwrap().cancelled_count >= 1);
        assert!(
            h.outer_host
                .events
                .contains(&OuterEvent::SourceDestroy(outer_src_1_pid))
        );

        // 3. Dropping `WprsState` mid-drag destroys outer `wl_data_source`
        //    strictly BEFORE `wl_fixes.destroy_registry` and `wl_fixes.destroy`.
        h.state.client_state_mut().unwrap().last_pointer_press = Some((seat, 999));
        h.state
            .client_state_mut()
            .unwrap()
            .last_pointer_press_surface = Some(comp_id);
        let src_drop = MockInnerX11Source::new(vec!["text/plain".to_owned()], Vec::new());
        src_drop.set_actions(&[SmithayDndAction::Copy]);
        h.install_mock_x11_drag(src_drop.clone());
        assert!(h.state.on_inner_dnd_probe_motion(
            (50.0, 50.0).into(),
            SERIAL_COUNTER.next_serial(),
            InputTime::from_millis(30),
        ));
        h.sync_outer();
        assert!(h.state.has_active_outer_drag());
        let outer_src_2_pid = h.outer_host.sources.last().unwrap().id().protocol_id();
        let outer_registry_pid = h
            .state
            .client_state()
            .unwrap()
            .registry_state
            .registry()
            .id()
            .protocol_id();
        h.outer_host.events.clear();

        let DndHarnessInner {
            mut outer_display,
            mut outer_host,
            outer_conn,
            mut inner_display,
            inner_clients,
            event_loop,
            state,
            ..
        } = h.into_inner();
        drop(state);
        outer_display.dispatch_clients(&mut outer_host).unwrap();
        outer_display.flush_clients().unwrap();

        let src_d = outer_host
            .events
            .iter()
            .position(|e| *e == OuterEvent::SourceDestroy(outer_src_2_pid))
            .expect("wl_data_source.destroy must fire on WprsState::drop");
        let reg_d = outer_host
            .events
            .iter()
            .position(|e| *e == OuterEvent::FixesDestroyRegistry(outer_registry_pid))
            .expect("wl_fixes.destroy_registry must fire on WprsState::drop");
        let fixes_d = outer_host
            .events
            .iter()
            .position(|e| *e == OuterEvent::FixesDestroy)
            .expect("wl_fixes.destroy must fire on WprsState::drop");
        assert!(
            src_d < reg_d && reg_d < fixes_d,
            "Outer wl_data_source.destroy must precede wl_fixes teardown: {:?}",
            outer_host.events
        );
        assert!(src_drop.state.lock().unwrap().cancelled_count >= 1);
        assert!(outer_conn.protocol_error().is_none());

        // Tear down inner clients and dispatch EOF so Smithay releases
        // `PrivateSurfaceData`'s self-cycle before `inner_display` drops.
        drop(inner_clients);
        let (_outer_display, _outer_host, cleanup_globals, cleanup_queue) =
            init_outer_globals(outer_display, outer_host, &outer_conn);
        let mut cleanup_state = WprsState::new_for_test(
            inner_display.handle(),
            cleanup_globals,
            cleanup_queue.handle(),
            outer_conn,
            event_loop.handle(),
            DecorationBehavior::Auto,
        )
        .unwrap();
        let _ = inner_display.dispatch_clients(&mut cleanup_state);
        drop(cleanup_state);
    }

    #[test]
    fn test_xwayland_dnd_incoming_unmapped_surface_rejects_cleanly_wire() {
        let mut h = DndHarness::new();
        let (_, outer_proto_id) = h.register_test_surface();
        let outer_surface = h
            .outer_host
            .surfaces
            .iter()
            .find(|s| s.id().protocol_id() == outer_proto_id)
            .cloned()
            .expect("outer wl_surface must exist");
        let data_device = h
            .outer_host
            .data_device
            .clone()
            .expect("outer wl_data_device must exist");

        // Send a host drag offer onto a surface that has no associated X11Surface
        // (e.g., frame subsurface or unassociated surface): must reject cleanly.
        let dh = h.outer_display.handle();
        let offer = h
            .outer_server_client
            .create_resource::<OuterWlDataOffer, _, OuterDndHost>(&dh, 3, ())
            .unwrap();
        let offer_pid = offer.id().protocol_id();
        data_device.data_offer(&offer);
        offer.offer("text/plain".to_owned());
        offer.source_actions(ServerDndAction::Copy | ServerDndAction::Move);
        data_device.enter(123, &outer_surface, 12.0, 24.0, Some(&offer));
        h.sync_outer();

        assert!(
            h.outer_host
                .events
                .contains(&OuterEvent::OfferAccept(offer_pid, None))
        );
        assert!(h.outer_host.events.contains(&OuterEvent::OfferSetActions(
            offer_pid,
            ServerDndAction::None,
            ServerDndAction::None,
        )));

        data_device.leave();
        h.sync_outer();
        assert!(
            h.outer_host
                .events
                .contains(&OuterEvent::OfferDestroy(offer_pid))
        );
        assert!(h.outer_conn.protocol_error().is_none());
    }

    #[test]
    fn test_xwayland_dnd_leave_suppression_surface_and_seat_cleanup_wire() {
        let mut h = DndHarness::new();
        let (comp_id, outer_origin_id) = h.register_test_surface();
        let outer_surface = h
            .outer_host
            .surfaces
            .iter()
            .find(|s| s.id().protocol_id() == outer_origin_id)
            .cloned()
            .expect("outer wl_surface must exist");
        let pointer = h
            .outer_host
            .pointer
            .clone()
            .expect("outer wl_pointer must exist");

        let seat = h.state.client_state().unwrap().seat_objects[0].seat.clone();
        h.state.client_state_mut().unwrap().last_pointer_press = Some((seat.clone(), 555));
        h.state
            .client_state_mut()
            .unwrap()
            .last_pointer_press_surface = Some(comp_id.clone());

        // Start an outgoing drag from X11.
        let src = MockInnerX11Source::new(vec!["text/plain".to_owned()], Vec::new());
        src.set_actions(&[SmithayDndAction::Copy]);
        h.install_mock_x11_drag(src.clone());
        assert!(h.state.on_inner_dnd_probe_motion(
            (30.0, 30.0).into(),
            SERIAL_COUNTER.next_serial(),
            InputTime::from_millis(10),
        ));
        h.sync_outer();
        assert!(h.state.has_active_outer_drag());
        assert!(h.state.compositor_state.pressed_buttons.contains(&BTN_LEFT));

        // Host sends `wl_pointer.enter` then `wl_pointer.leave` upon `start_drag`:
        // `BTN_LEFT` and inner `DnDGrab` must stay active instead of aborting the drag.
        pointer.enter(1, &outer_surface, 30.0, 30.0);
        pointer.frame();
        pointer.leave(2, &outer_surface);
        pointer.frame();
        h.sync_outer();
        assert!(h.state.has_active_outer_drag());
        assert!(h.state.is_inner_x11_dnd_grab_active());
        assert!(h.state.compositor_state.pressed_buttons.contains(&BTN_LEFT));

        // Removing the origin surface mid-drag cancels the inner source,
        // releases the inner grab, and destroys the outer `wl_data_source`.
        let outer_src_pid = h.outer_host.sources.last().unwrap().id().protocol_id();
        h.outer_host.events.clear();
        h.state.remove_surface(&comp_id);
        h.sync_outer();
        assert!(!h.state.has_active_outer_drag());
        assert!(!h.state.is_inner_x11_dnd_grab_active());
        assert!(!h.state.compositor_state.pressed_buttons.contains(&BTN_LEFT));
        assert!(src.state.lock().unwrap().cancelled_count >= 1);
        assert!(
            h.outer_host
                .events
                .contains(&OuterEvent::SourceDestroy(outer_src_pid))
        );

        // Seat removal mid-drag also cleans up outgoing state cleanly.
        let (comp_id_2, _) = h.register_test_surface();
        h.state.client_state_mut().unwrap().last_pointer_press = Some((seat.clone(), 556));
        h.state
            .client_state_mut()
            .unwrap()
            .last_pointer_press_surface = Some(comp_id_2);
        let src_2 = MockInnerX11Source::new(vec!["text/plain".to_owned()], Vec::new());
        src_2.set_actions(&[SmithayDndAction::Copy]);
        h.install_mock_x11_drag(src_2.clone());
        assert!(h.state.on_inner_dnd_probe_motion(
            (35.0, 35.0).into(),
            SERIAL_COUNTER.next_serial(),
            InputTime::from_millis(20),
        ));
        h.sync_outer();
        assert!(h.state.has_active_outer_drag());
        let outer_src_2_pid = h.outer_host.sources.last().unwrap().id().protocol_id();
        h.outer_host.events.clear();
        h.state.on_dnd_seat_removed(&seat);
        h.sync_outer();
        assert!(!h.state.has_active_outer_drag());
        assert!(!h.state.is_inner_x11_dnd_grab_active());
        assert!(src_2.state.lock().unwrap().cancelled_count >= 1);
        assert!(
            h.outer_host
                .events
                .contains(&OuterEvent::SourceDestroy(outer_src_2_pid))
        );
        assert!(h.outer_conn.protocol_error().is_none());
    }

    fn intern_atom(conn: &RustConnection, name: &[u8]) -> Atom {
        conn.intern_atom(false, name).unwrap().reply().unwrap().atom
    }

    fn drain_x11_events(conn: &RustConnection, out: &mut Vec<X11Event>) {
        while let Some(ev) = conn.poll_for_event().unwrap() {
            out.push(ev);
        }
    }

    fn wait_for<F>(h: &mut DndHarness, timeout: Duration, mut pred: F) -> bool
    where
        F: FnMut(&mut DndHarness) -> bool,
    {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            h.sync_outer();
            if pred(h) {
                return true;
            }
            thread::sleep(Duration::from_millis(2));
        }
        false
    }

    #[test]
    fn test_xwayland_motif_hints_and_bidirectional_xdnd_live_xwayland() {
        let mut h = DndHarness::new();

        let (xwayland, xw_client) = match XWayland::spawn(
            &h.inner_display.handle(),
            None,
            [] as [(&OsStr, &OsStr); 0],
            [] as [&OsStr; 0],
            false,
            Stdio::null(),
            Stdio::null(),
            |_| {},
        ) {
            Ok(pair) => pair,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return;
            },
            Err(err) => panic!("failed to spawn Xwayland: {err}"),
        };

        let xw_client_id = xw_client.id();
        let ready_display: Arc<Mutex<Option<u32>>> = Arc::new(Mutex::new(None));
        let ready_display_cb = Arc::clone(&ready_display);
        let xw_token = h
            .event_loop
            .handle()
            .insert_source(xwayland, move |event, _, data| match event {
                XWaylandEvent::Ready {
                    x11_socket,
                    display_number,
                } => {
                    let wm = X11Wm::start_wm(
                        data.event_loop_handle.clone(),
                        &data.compositor_state.dh,
                        x11_socket,
                        xw_client.clone(),
                    )
                    .expect("failed to attach X11Wm");
                    data.compositor_state.xwm = Some(wm);
                    *ready_display_cb.lock().unwrap() = Some(display_number);
                },
                XWaylandEvent::Error => {
                    let _ = data.compositor_state.xwm.take();
                },
            })
            .unwrap();
        h.state.registration_tokens.push(xw_token);

        h.state.compositor_state.new_output(OutputInfo {
            id: 1,
            model: "test".to_owned(),
            make: "test".to_owned(),
            location: (0, 0).into(),
            physical_size: (320, 180).into(),
            subpixel: SerSubpixel::Unknown,
            transform: SerTransform::Normal,
            scale_factor: 1,
            mode: SerMode {
                dimensions: (1280, 720).into(),
                refresh_rate: 60_000,
                current: true,
                preferred: true,
            },
            logical_position: Some((0, 0).into()),
            logical_size: Some((1280, 720).into()),
            name: Some("TEST-1".to_owned()),
            description: Some("Test output".to_owned()),
        });

        assert!(
            wait_for(&mut h, Duration::from_secs(5), |_| {
                ready_display.lock().unwrap().is_some()
            }),
            "Xwayland did not become ready within timeout"
        );
        let display_num = ready_display.lock().unwrap().unwrap();
        let (xconn, screen_num) = RustConnection::connect(Some(&format!(":{display_num}")))
            .expect("failed to connect x11rb client to Xwayland");
        let root = xconn.setup().roots[screen_num].root;

        let atom_motif = intern_atom(&xconn, b"_MOTIF_WM_HINTS");
        let atom_wm_type = intern_atom(&xconn, b"_NET_WM_WINDOW_TYPE");
        let atom_wm_type_dnd = intern_atom(&xconn, b"_NET_WM_WINDOW_TYPE_DND");
        let atom_xdnd_aware = intern_atom(&xconn, b"XdndAware");
        let atom_xdnd_enter = intern_atom(&xconn, b"XdndEnter");
        let atom_xdnd_position = intern_atom(&xconn, b"XdndPosition");
        let atom_xdnd_status = intern_atom(&xconn, b"XdndStatus");
        let atom_xdnd_drop = intern_atom(&xconn, b"XdndDrop");
        let atom_xdnd_finished = intern_atom(&xconn, b"XdndFinished");
        let atom_xdnd_selection = intern_atom(&xconn, b"XdndSelection");
        let atom_xdnd_action_copy = intern_atom(&xconn, b"XdndActionCopy");
        let atom_text = intern_atom(&xconn, b"TEXT");
        let atom_text_plain = intern_atom(&xconn, b"text/plain");
        let atom_target_prop = intern_atom(&xconn, b"WPRS_TEST_DND_PROP");
        let atom_incr = intern_atom(&xconn, b"INCR");

        // --- Part 1: `_MOTIF_WM_HINTS` initial borderless + dynamic transitions ---
        let win = xconn.generate_id().unwrap();
        xconn
            .create_window(
                x11rb::COPY_DEPTH_FROM_PARENT,
                win,
                root,
                100,
                100,
                240,
                180,
                0,
                WindowClass::INPUT_OUTPUT,
                0,
                &CreateWindowAux::new().event_mask(
                    EventMask::STRUCTURE_NOTIFY
                        | EventMask::PROPERTY_CHANGE
                        | EventMask::POINTER_MOTION
                        | EventMask::BUTTON_PRESS
                        | EventMask::BUTTON_RELEASE,
                ),
            )
            .unwrap();
        // Initial `_MOTIF_WM_HINTS`: flags=MWM_HINTS_DECORATIONS (2), decorations=0 (borderless).
        xconn
            .change_property32(
                PropMode::REPLACE,
                win,
                atom_motif,
                atom_motif,
                &[2, 0, 0, 0, 0],
            )
            .unwrap();
        xconn
            .change_property32(
                PropMode::REPLACE,
                win,
                atom_xdnd_aware,
                AtomEnum::ATOM,
                &[5],
            )
            .unwrap();
        xconn.map_window(win).unwrap();
        xconn.flush().unwrap();

        assert!(
            wait_for(&mut h, Duration::from_secs(5), |h| {
                !h.outer_host.toplevel_surfaces.is_empty()
                    && h.outer_host
                        .events
                        .contains(&OuterEvent::DecoSetMode(outer_deco::Mode::ClientSide))
            }),
            "borderless X11 window should request ClientSide decoration: {:?}",
            h.outer_host.events
        );
        let toplevel_outer_surface = h.outer_host.toplevel_surfaces[0].0.clone();

        // Dynamically switch to decorated (`MWM_DECOR_ALL = 1`).
        h.outer_host.events.clear();
        xconn
            .change_property32(
                PropMode::REPLACE,
                win,
                atom_motif,
                atom_motif,
                &[2, 0, 1, 0, 0],
            )
            .unwrap();
        xconn.flush().unwrap();
        assert!(
            wait_for(&mut h, Duration::from_secs(5), |h| {
                h.outer_host
                    .events
                    .contains(&OuterEvent::DecoSetMode(outer_deco::Mode::ServerSide))
            }),
            "decorated X11 window should switch to ServerSide: {:?}",
            h.outer_host.events
        );

        // Dynamically switch to all-except-title (`MWM_DECOR_ALL | MWM_DECOR_TITLE = 1 | 8 = 9`):
        // border-only titleless window must request ClientSide while keeping resize capability.
        h.outer_host.events.clear();
        xconn
            .change_property32(
                PropMode::REPLACE,
                win,
                atom_motif,
                atom_motif,
                &[2, 0, 9, 0, 0],
            )
            .unwrap();
        xconn.flush().unwrap();
        assert!(
            wait_for(&mut h, Duration::from_secs(5), |h| {
                h.outer_host
                    .events
                    .contains(&OuterEvent::DecoSetMode(outer_deco::Mode::ClientSide))
            }),
            "all-except-title X11 window should switch to ClientSide: {:?}",
            h.outer_host.events
        );
        {
            let x11 = h
                .state
                .surfaces
                .values()
                .find_map(|s| s.x11_surface.as_ref().filter(|x| x.window_id() == win))
                .expect("mapped X11Surface must exist");
            let policy = MotifDecorationPolicy::for_x11_surface(x11);
            assert!(!policy.wants_wm_decorations);
            assert!(policy.resizable);
        }

        // Dynamically switch back to `MWM_DECOR_BORDER | MWM_DECOR_TITLE` (`2 | 8 = 10`).
        h.outer_host.events.clear();
        xconn
            .change_property32(
                PropMode::REPLACE,
                win,
                atom_motif,
                atom_motif,
                &[2, 0, 10, 0, 0],
            )
            .unwrap();
        xconn.flush().unwrap();
        assert!(
            wait_for(&mut h, Duration::from_secs(5), |h| {
                h.outer_host
                    .events
                    .contains(&OuterEvent::DecoSetMode(outer_deco::Mode::ServerSide))
            }),
            "title+border X11 window should switch back to ServerSide: {:?}",
            h.outer_host.events
        );

        // --- Part 2: Live Wayland -> X11 XDND (reject -> accept -> drop -> 96 KiB INCR -> finish) ---
        let mut xevents = Vec::new();
        drain_x11_events(&xconn, &mut xevents);
        xevents.clear();

        let wl_to_x11_payload: Vec<u8> = (0..(96 * 1024)).map(|i| ((i * 7) % 251) as u8).collect();
        h.outer_host
            .offer_receive_payloads
            .push(("text/plain".to_owned(), wl_to_x11_payload.clone()));
        let data_device = h.outer_host.data_device.clone().unwrap();
        let dh = h.outer_display.handle();
        let offer = h
            .outer_server_client
            .create_resource::<OuterWlDataOffer, _, OuterDndHost>(&dh, 3, ())
            .unwrap();
        let offer_pid = offer.id().protocol_id();
        h.outer_host.events.clear();

        data_device.data_offer(&offer);
        offer.offer("text/plain".to_owned());
        offer.source_actions(ServerDndAction::Copy | ServerDndAction::Move);
        data_device.enter(101, &toplevel_outer_surface, 40.0, 40.0, Some(&offer));

        let mut xdnd_source_win = None;
        assert!(
            wait_for(&mut h, Duration::from_secs(5), |_| {
                drain_x11_events(&xconn, &mut xevents);
                let saw_enter = xevents.iter().any(
                    |ev| matches!(ev, X11Event::ClientMessage(msg) if msg.type_ == atom_xdnd_enter),
                );
                let pos_src = xevents.iter().find_map(|ev| match ev {
                    X11Event::ClientMessage(msg) if msg.type_ == atom_xdnd_position => {
                        Some(msg.data.as_data32()[0])
                    },
                    _ => None,
                });
                if saw_enter && let Some(src) = pos_src {
                    xdnd_source_win = Some(src);
                    true
                } else {
                    false
                }
            }),
            "X11 target did not receive XdndEnter + XdndPosition"
        );
        let xdnd_source_win = xdnd_source_win.unwrap();
        xevents.clear();

        // First reply: X11 target REJECTS drop (`accept = 0, action = 0`).
        xconn
            .send_event(
                false,
                xdnd_source_win,
                EventMask::NO_EVENT,
                ClientMessageEvent::new(32, xdnd_source_win, atom_xdnd_status, [win, 0, 0, 0, 0]),
            )
            .unwrap();
        xconn.flush().unwrap();
        assert!(
            wait_for(&mut h, Duration::from_secs(5), |h| {
                h.outer_host
                    .events
                    .contains(&OuterEvent::OfferAccept(offer_pid, None))
                    && h.outer_host.events.contains(&OuterEvent::OfferSetActions(
                        offer_pid,
                        ServerDndAction::None,
                        ServerDndAction::None,
                    ))
            }),
            "rejected XdndStatus must reject outer wl_data_offer: {:?}",
            h.outer_host.events
        );

        // Motion + second reply: X11 target ACCEPTS drop with `XdndActionCopy`.
        h.outer_host.events.clear();
        data_device.motion(50, 55.0, 60.0);
        assert!(
            wait_for(&mut h, Duration::from_secs(5), |_| {
                drain_x11_events(&xconn, &mut xevents);
                xevents.iter().any(|ev| {
                    matches!(ev, X11Event::ClientMessage(msg) if msg.type_ == atom_xdnd_position)
                })
            }),
            "X11 target did not receive second XdndPosition"
        );
        xevents.clear();
        xconn
            .send_event(
                false,
                xdnd_source_win,
                EventMask::NO_EVENT,
                ClientMessageEvent::new(
                    32,
                    xdnd_source_win,
                    atom_xdnd_status,
                    [win, 1, 0, 0, atom_xdnd_action_copy],
                ),
            )
            .unwrap();
        xconn.flush().unwrap();
        assert!(
            wait_for(&mut h, Duration::from_secs(5), |h| {
                h.outer_host.events.contains(&OuterEvent::OfferAccept(
                    offer_pid,
                    Some("text/plain".to_owned()),
                )) && h.outer_host.events.contains(&OuterEvent::OfferSetActions(
                    offer_pid,
                    ServerDndAction::Copy,
                    ServerDndAction::Copy,
                ))
            }),
            "accepted XdndStatus must accept outer wl_data_offer with Copy: {:?}",
            h.outer_host.events
        );

        // Outer compositor selects Copy and drops.
        h.outer_host.events.clear();
        offer.action(ServerDndAction::Copy);
        data_device.drop();
        let mut drop_ts = None;
        assert!(
            wait_for(&mut h, Duration::from_secs(5), |_| {
                drain_x11_events(&xconn, &mut xevents);
                drop_ts = xevents.iter().find_map(|ev| match ev {
                    X11Event::ClientMessage(msg) if msg.type_ == atom_xdnd_drop => {
                        Some(msg.data.as_data32()[2])
                    },
                    _ => None,
                });
                drop_ts.is_some()
            }),
            "X11 target did not receive XdndDrop"
        );
        xevents.clear();

        // X11 target converts `XdndSelection` -> `text/plain` and reads 96 KiB (INCR).
        xconn
            .convert_selection(
                win,
                atom_xdnd_selection,
                atom_text_plain,
                atom_target_prop,
                drop_ts.unwrap(),
            )
            .unwrap();
        xconn.flush().unwrap();

        let mut received_bytes = Vec::new();
        let mut in_incr = false;
        let mut transfer_done = false;
        assert!(
            wait_for(&mut h, Duration::from_secs(5), |_| {
                while let Some(ev) = xconn.poll_for_event().unwrap() {
                    match ev {
                        X11Event::SelectionNotify(notify)
                            if notify.property == atom_target_prop =>
                        {
                            let reply = xconn
                                .get_property(
                                    true,
                                    win,
                                    atom_target_prop,
                                    AtomEnum::ANY,
                                    0,
                                    0x1fff_ffff,
                                )
                                .unwrap()
                                .reply()
                                .unwrap();
                            if reply.type_ == atom_incr {
                                in_incr = true;
                            } else {
                                received_bytes.extend_from_slice(&reply.value);
                                transfer_done = true;
                            }
                        },
                        X11Event::PropertyNotify(prop)
                            if in_incr
                                && prop.window == win
                                && prop.atom == atom_target_prop
                                && prop.state == Property::NEW_VALUE =>
                        {
                            let reply = xconn
                                .get_property(
                                    true,
                                    win,
                                    atom_target_prop,
                                    AtomEnum::ANY,
                                    0,
                                    0x1fff_ffff,
                                )
                                .unwrap()
                                .reply()
                                .unwrap();
                            if reply.value.is_empty() {
                                transfer_done = true;
                            } else {
                                received_bytes.extend_from_slice(&reply.value);
                            }
                        },
                        _ => {},
                    }
                }
                transfer_done
            }),
            "X11 target did not complete Wayland->X11 XDND transfer (received {} bytes)",
            received_bytes.len()
        );
        assert_eq!(received_bytes, wl_to_x11_payload);

        // X11 target sends `XdndFinished` -> outer host receives `OfferFinish` + `OfferDestroy`.
        xconn
            .send_event(
                false,
                xdnd_source_win,
                EventMask::NO_EVENT,
                ClientMessageEvent::new(
                    32,
                    xdnd_source_win,
                    atom_xdnd_finished,
                    [win, 1, atom_xdnd_action_copy, 0, 0],
                ),
            )
            .unwrap();
        xconn.flush().unwrap();
        assert!(
            wait_for(&mut h, Duration::from_secs(5), |h| {
                h.outer_host
                    .events
                    .contains(&OuterEvent::OfferFinish(offer_pid))
                    && h.outer_host
                        .events
                        .contains(&OuterEvent::OfferDestroy(offer_pid))
            }),
            "XdndFinished must finish and destroy outer wl_data_offer: {:?}",
            h.outer_host.events
        );

        // Follow-up enter/leave with a second offer must not trigger any protocol error.
        let offer_2 = h
            .outer_server_client
            .create_resource::<OuterWlDataOffer, _, OuterDndHost>(&dh, 3, ())
            .unwrap();
        data_device.data_offer(&offer_2);
        offer_2.offer("text/plain".to_owned());
        offer_2.source_actions(ServerDndAction::Copy);
        data_device.enter(102, &toplevel_outer_surface, 40.0, 40.0, Some(&offer_2));
        h.sync_outer();
        data_device.leave();
        h.sync_outer();
        assert!(h.outer_conn.protocol_error().is_none());

        // --- Part 3: Live X11 -> Wayland XDND + `X11Surface::surface_under` drag-icon filter ---
        let outer_pointer = h.outer_host.pointer.clone().unwrap();
        outer_pointer.enter(201, &toplevel_outer_surface, 40.0, 40.0);
        outer_pointer.frame();
        outer_pointer.button(202, 100, BTN_LEFT, outer_pointer::ButtonState::Pressed);
        outer_pointer.frame();
        assert!(
            wait_for(&mut h, Duration::from_secs(5), |h| {
                h.state.compositor_state.pressed_buttons.contains(&BTN_LEFT)
                    && h.state
                        .client_state()
                        .is_some_and(|cs| cs.last_pointer_press.is_some())
            }),
            "outer pointer press was not recorded"
        );

        // X11 client acquires `XdndSelection` -> Smithay installs XWM `DnDGrab`.
        xconn
            .set_selection_owner(win, atom_xdnd_selection, CURRENT_TIME)
            .unwrap();
        xconn.flush().unwrap();
        assert!(
            wait_for(&mut h, Duration::from_secs(5), |h| {
                h.state.is_inner_x11_dnd_grab_active()
            }),
            "XWM did not activate DnDGrab on XdndSelection acquisition"
        );

        // Map an untyped override-redirect window during active XDND (e.g., legacy X11 drag icon):
        // `X11Surface::surface_under` must return None and `x11_surface_accepts_input` false.
        let or_icon_win = xconn.generate_id().unwrap();
        xconn
            .create_window(
                x11rb::COPY_DEPTH_FROM_PARENT,
                or_icon_win,
                root,
                120,
                120,
                24,
                24,
                0,
                WindowClass::INPUT_OUTPUT,
                0,
                &CreateWindowAux::new().override_redirect(1),
            )
            .unwrap();
        xconn.map_window(or_icon_win).unwrap();
        // Also map a `_NET_WM_WINDOW_TYPE_DND` icon window.
        let typed_icon_win = xconn.generate_id().unwrap();
        xconn
            .create_window(
                x11rb::COPY_DEPTH_FROM_PARENT,
                typed_icon_win,
                root,
                140,
                140,
                24,
                24,
                0,
                WindowClass::INPUT_OUTPUT,
                0,
                &CreateWindowAux::new().override_redirect(1),
            )
            .unwrap();
        xconn
            .change_property32(
                PropMode::REPLACE,
                typed_icon_win,
                atom_wm_type,
                AtomEnum::ATOM,
                &[atom_wm_type_dnd],
            )
            .unwrap();
        xconn.map_window(typed_icon_win).unwrap();
        xconn.flush().unwrap();

        assert!(
            wait_for(&mut h, Duration::from_secs(5), |h| {
                let has_or = h.state.surfaces.values().any(|s| {
                    s.x11_surface
                        .as_ref()
                        .is_some_and(|x| x.window_id() == or_icon_win)
                });
                let has_typed = h.state.surfaces.values().any(|s| {
                    s.x11_surface
                        .as_ref()
                        .is_some_and(|x| x.window_id() == typed_icon_win)
                });
                has_or && has_typed
            }),
            "override-redirect drag icon windows did not associate"
        );
        for icon_id in [or_icon_win, typed_icon_win] {
            let icon_x11 = h
                .state
                .surfaces
                .values()
                .find_map(|s| s.x11_surface.as_ref().filter(|x| x.window_id() == icon_id))
                .unwrap();
            assert!(
                icon_x11
                    .surface_under((5.0, 5.0).into(), (0, 0), WindowSurfaceType::TOPLEVEL)
                    .is_none(),
                "X11Surface::surface_under must return None for OR window {icon_id} during XDND"
            );
            assert!(
                !x11_surface_accepts_input(icon_x11, (5.0, 5.0)),
                "x11_surface_accepts_input must reject OR drag icon {icon_id}"
            );
        }

        // Motion drives `OuterBridge` capture of Smithay's `XwmDndSource`.
        outer_pointer.motion(110, 45.0, 45.0);
        outer_pointer.frame();
        h.sync_outer();

        // Locate Smithay's mapped `"Smithay XDND proxy"` window under root.
        let mut proxy_win = None;
        assert!(
            wait_for(&mut h, Duration::from_secs(5), |_| {
                let tree = xconn.query_tree(root).unwrap().reply().unwrap();
                for &child in tree.children.iter().rev() {
                    if child == win || child == or_icon_win || child == typed_icon_win {
                        continue;
                    }
                    let Ok(attrs) = xconn.get_window_attributes(child).unwrap().reply() else {
                        continue;
                    };
                    if attrs.map_state != MapState::VIEWABLE {
                        continue;
                    }
                    if let Ok(prop) = xconn
                        .get_property(false, child, atom_xdnd_aware, AtomEnum::ANY, 0, 1)
                        .unwrap()
                        .reply()
                        && prop.type_ == u32::from(AtomEnum::ATOM)
                    {
                        proxy_win = Some(child);
                        return true;
                    }
                }
                false
            }),
            "could not locate mapped Smithay XDND proxy window"
        );
        let proxy_win = proxy_win.unwrap();

        // X11 source sends `XdndEnter` + `XdndPosition(Copy)` to the proxy window.
        h.outer_host.events.clear();
        xconn
            .send_event(
                false,
                proxy_win,
                EventMask::NO_EVENT,
                ClientMessageEvent::new(
                    32,
                    proxy_win,
                    atom_xdnd_enter,
                    [win, 5 << 24, atom_text_plain, 0, 0],
                ),
            )
            .unwrap();
        xconn
            .send_event(
                false,
                proxy_win,
                EventMask::NO_EVENT,
                ClientMessageEvent::new(
                    32,
                    proxy_win,
                    atom_xdnd_position,
                    [
                        win,
                        0,
                        (145 << 16) | 145,
                        CURRENT_TIME,
                        atom_xdnd_action_copy,
                    ],
                ),
            )
            .unwrap();
        xconn.flush().unwrap();

        assert!(
            wait_for(&mut h, Duration::from_secs(5), |h| {
                h.state.has_active_outer_drag()
                    && h.outer_host
                        .events
                        .iter()
                        .any(|e| matches!(e, OuterEvent::StartDrag { .. }))
            }),
            "X11->Wayland drag did not trigger outer wl_data_device.start_drag: {:?}",
            h.outer_host.events
        );
        let outer_source = h.outer_host.sources.last().cloned().unwrap();
        let outer_source_pid = outer_source.id().protocol_id();
        assert!(h.outer_host.events.contains(&OuterEvent::StartDrag {
            source_id: Some(outer_source_pid),
            origin_id: toplevel_outer_surface.id().protocol_id(),
            icon_id: None,
            serial: 202,
        }));

        // Outer compositor sends `wl_pointer.leave` upon `start_drag`: must NOT cancel drag.
        outer_pointer.leave(203, &toplevel_outer_surface);
        outer_pointer.frame();
        h.sync_outer();
        assert!(h.state.has_active_outer_drag());
        assert!(h.state.compositor_state.pressed_buttons.contains(&BTN_LEFT));

        // Outer target accepts `text/plain` + `Copy`: nudge + XdndPosition yields `XdndStatus(1, Copy)`.
        drain_x11_events(&xconn, &mut xevents);
        xevents.clear();
        outer_source.action(ServerDndAction::Copy);
        outer_source.target(Some("text/plain".to_owned()));
        h.sync_outer();

        // Standard X11 drag source sends `XdndPosition` upon motion nudge.
        xconn
            .send_event(
                false,
                proxy_win,
                EventMask::NO_EVENT,
                ClientMessageEvent::new(
                    32,
                    proxy_win,
                    atom_xdnd_position,
                    [
                        win,
                        0,
                        (146 << 16) | 145,
                        CURRENT_TIME,
                        atom_xdnd_action_copy,
                    ],
                ),
            )
            .unwrap();
        xconn.flush().unwrap();
        assert!(
            wait_for(&mut h, Duration::from_secs(5), |_| {
                drain_x11_events(&xconn, &mut xevents);
                xevents.iter().any(|ev| {
                    if let X11Event::ClientMessage(msg) = ev
                        && msg.type_ == atom_xdnd_status
                    {
                        let d = msg.data.as_data32();
                        (d[1] & 1) != 0 && d[4] == atom_xdnd_action_copy
                    } else {
                        false
                    }
                })
            }),
            "X11 source did not receive accepted XdndStatus(Copy): {xevents:?}"
        );
        xevents.clear();

        // Outer target drops -> X11 source sends `XdndDrop` -> outer sends `send("text/plain", fd)`
        // -> X11 answers `SelectionRequest` with 32 KiB payload -> outer reads exact bytes.
        outer_source.dnd_drop_performed();
        h.sync_outer();
        assert!(!h.state.is_inner_x11_dnd_grab_active());
        xconn
            .send_event(
                false,
                proxy_win,
                EventMask::NO_EVENT,
                ClientMessageEvent::new(
                    32,
                    proxy_win,
                    atom_xdnd_drop,
                    [win, 0, CURRENT_TIME, 0, 0],
                ),
            )
            .unwrap();
        xconn.flush().unwrap();
        h.sync_outer();

        let x11_to_wl_payload: Vec<u8> = (0..(32 * 1024)).map(|i| ((i * 13) % 241) as u8).collect();
        let (read_fd, write_fd) = pipe_pump::create_nonblocking_read_pipe().unwrap();
        let reader_thread = thread::spawn(move || {
            let mut file = std::fs::File::from(read_fd);
            let mut out = Vec::new();
            let mut buf = [0u8; 4096];
            loop {
                match file.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => out.extend_from_slice(&buf[..n]),
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(1));
                    },
                    Err(err) => panic!("pipe read failed: {err}"),
                }
            }
            out
        });
        outer_source.send("text/plain".to_owned(), write_fd.as_fd());
        drop(write_fd);

        let mut answered_request = false;
        let mut seen_xevents = Vec::new();
        assert!(
            wait_for(&mut h, Duration::from_secs(5), |h| {
                while let Some(ev) = xconn.poll_for_event().unwrap() {
                    if let X11Event::SelectionRequest(req) = &ev
                        && req.selection == atom_xdnd_selection
                        && (req.target == atom_text || req.target == atom_text_plain)
                    {
                        xconn
                            .change_property8(
                                PropMode::REPLACE,
                                req.requestor,
                                req.property,
                                req.target,
                                &x11_to_wl_payload,
                            )
                            .unwrap();
                        xconn
                            .send_event(
                                false,
                                req.requestor,
                                EventMask::NO_EVENT,
                                SelectionNotifyEvent {
                                    response_type: SELECTION_NOTIFY_EVENT,
                                    sequence: 0,
                                    time: req.time,
                                    requestor: req.requestor,
                                    selection: req.selection,
                                    target: req.target,
                                    property: req.property,
                                },
                            )
                            .unwrap();
                        xconn.flush().unwrap();
                        answered_request = true;
                    }
                    seen_xevents.push(ev);
                }
                answered_request && h.state.pipe_pump.is_empty() && reader_thread.is_finished()
            }),
            "X11->Wayland SelectionRequest transfer did not complete: answered={answered_request} pipe_empty={} reader_done={} active_outer={} seen={seen_xevents:?}",
            h.state.pipe_pump.is_empty(),
            reader_thread.is_finished(),
            h.state.has_active_outer_drag()
        );
        assert_eq!(reader_thread.join().unwrap(), x11_to_wl_payload);

        // Outer target finishes -> X11 receives `XdndFinished(1, Copy)` and outer destroys source.
        h.outer_host.events.clear();
        xevents.clear();
        outer_source.dnd_finished();
        assert!(
            wait_for(&mut h, Duration::from_secs(5), |h| {
                drain_x11_events(&xconn, &mut xevents);
                let got_x11_finished = xevents.iter().any(|ev| {
                    if let X11Event::ClientMessage(msg) = ev
                        && msg.type_ == atom_xdnd_finished
                    {
                        let d = msg.data.as_data32();
                        (d[1] & 1) != 0 && d[2] == atom_xdnd_action_copy
                    } else {
                        false
                    }
                });
                got_x11_finished
                    && h.outer_host
                        .events
                        .contains(&OuterEvent::SourceDestroy(outer_source_pid))
            }),
            "X11 source did not receive XdndFinished or outer source was not destroyed"
        );

        // --- Part 4: Live X11 -> X11 intra-Xwayland drag (proxy unmap / remap / local drop) ---
        // Clear previous `XdndSelection` ownership so a fresh `SetSelectionOwner` triggers Xfixes.
        xconn
            .set_selection_owner(x11rb::NONE, atom_xdnd_selection, CURRENT_TIME)
            .unwrap();
        xconn.flush().unwrap();
        h.sync_outer();

        outer_pointer.enter(301, &toplevel_outer_surface, 40.0, 40.0);
        outer_pointer.frame();
        outer_pointer.button(302, 200, BTN_LEFT, outer_pointer::ButtonState::Pressed);
        outer_pointer.frame();
        assert!(
            wait_for(&mut h, Duration::from_secs(5), |h| {
                h.state.compositor_state.pressed_buttons.contains(&BTN_LEFT)
            }),
            "second outer pointer press was not recorded"
        );

        xconn
            .set_selection_owner(win, atom_xdnd_selection, CURRENT_TIME)
            .unwrap();
        xconn.flush().unwrap();
        assert!(
            wait_for(&mut h, Duration::from_secs(5), |h| {
                h.state.is_inner_x11_dnd_grab_active()
            }),
            "XWM did not activate second DnDGrab"
        );
        outer_pointer.motion(210, 45.0, 45.0);
        outer_pointer.frame();
        h.sync_outer();

        let mut proxy_win_2 = None;
        assert!(
            wait_for(&mut h, Duration::from_secs(5), |_| {
                let tree = xconn.query_tree(root).unwrap().reply().unwrap();
                for &child in tree.children.iter().rev() {
                    if child == win || child == or_icon_win || child == typed_icon_win {
                        continue;
                    }
                    let Ok(attrs) = xconn.get_window_attributes(child).unwrap().reply() else {
                        continue;
                    };
                    if attrs.map_state != MapState::VIEWABLE {
                        continue;
                    }
                    if let Ok(prop) = xconn
                        .get_property(false, child, atom_xdnd_aware, AtomEnum::ANY, 0, 1)
                        .unwrap()
                        .reply()
                        && prop.type_ == u32::from(AtomEnum::ATOM)
                    {
                        proxy_win_2 = Some(child);
                        return true;
                    }
                }
                false
            }),
            "could not locate second mapped Smithay XDND proxy window"
        );
        let proxy_win_2 = proxy_win_2.unwrap();

        h.outer_host.events.clear();
        xconn
            .send_event(
                false,
                proxy_win_2,
                EventMask::NO_EVENT,
                ClientMessageEvent::new(
                    32,
                    proxy_win_2,
                    atom_xdnd_enter,
                    [win, 5 << 24, atom_text_plain, 0, 0],
                ),
            )
            .unwrap();
        xconn
            .send_event(
                false,
                proxy_win_2,
                EventMask::NO_EVENT,
                ClientMessageEvent::new(
                    32,
                    proxy_win_2,
                    atom_xdnd_position,
                    [
                        win,
                        0,
                        (145 << 16) | 145,
                        CURRENT_TIME,
                        atom_xdnd_action_copy,
                    ],
                ),
            )
            .unwrap();
        xconn.flush().unwrap();
        assert!(
            wait_for(&mut h, Duration::from_secs(5), |h| {
                h.state.has_active_outer_drag()
            }),
            "second X11 drag did not start outer drag"
        );
        let outer_source_2 = h.outer_host.sources.last().cloned().unwrap();
        let outer_source_2_pid = outer_source_2.id().protocol_id();

        // Entering our own X11 window unmaps Smithay's proxy window so X11 talks natively.
        let local_offer_1 = h
            .outer_server_client
            .create_resource::<OuterWlDataOffer, _, OuterDndHost>(&dh, 3, ())
            .unwrap();
        let local_offer_1_pid = local_offer_1.id().protocol_id();
        h.outer_host.events.clear();
        data_device.data_offer(&local_offer_1);
        local_offer_1.offer("text/plain".to_owned());
        local_offer_1.source_actions(ServerDndAction::Copy);
        data_device.enter(
            303,
            &toplevel_outer_surface,
            48.0,
            48.0,
            Some(&local_offer_1),
        );
        assert!(
            wait_for(&mut h, Duration::from_secs(5), |h| {
                let unmapped = xconn
                    .get_window_attributes(proxy_win_2)
                    .unwrap()
                    .reply()
                    .is_ok_and(|a| a.map_state == MapState::UNMAPPED);
                unmapped
                    && h.outer_host.events.contains(&OuterEvent::OfferAccept(
                        local_offer_1_pid,
                        Some("text/plain".to_owned()),
                    ))
            }),
            "entering X11 surface during X11 drag must unmap Smithay XDND proxy"
        );

        // Leaving our X11 window remaps Smithay's proxy window for outer Wayland targets.
        data_device.leave();
        assert!(
            wait_for(&mut h, Duration::from_secs(5), |_| {
                xconn
                    .get_window_attributes(proxy_win_2)
                    .unwrap()
                    .reply()
                    .is_ok_and(|a| a.map_state == MapState::VIEWABLE)
            }),
            "leaving X11 surface during X11 drag must remap Smithay XDND proxy"
        );

        // Re-entering and dropping locally unmaps proxy, releases BTN_LEFT/grab,
        // and finishes outer offer + source cleanly.
        let local_offer_2 = h
            .outer_server_client
            .create_resource::<OuterWlDataOffer, _, OuterDndHost>(&dh, 3, ())
            .unwrap();
        let local_offer_2_pid = local_offer_2.id().protocol_id();
        h.outer_host.events.clear();
        data_device.data_offer(&local_offer_2);
        local_offer_2.offer("text/plain".to_owned());
        local_offer_2.source_actions(ServerDndAction::Copy);
        data_device.enter(
            304,
            &toplevel_outer_surface,
            52.0,
            52.0,
            Some(&local_offer_2),
        );
        local_offer_2.action(ServerDndAction::Copy);
        assert!(
            wait_for(&mut h, Duration::from_secs(5), |_| {
                xconn
                    .get_window_attributes(proxy_win_2)
                    .unwrap()
                    .reply()
                    .is_ok_and(|a| a.map_state == MapState::UNMAPPED)
            }),
            "re-entering X11 surface must unmap proxy again"
        );
        // Simulate outer compositor sending `dnd_drop_performed` before `data_device.drop`
        // (verifying order-independence on self-drags!).
        outer_source_2.dnd_drop_performed();
        data_device.drop();
        assert!(
            wait_for(&mut h, Duration::from_secs(5), |h| {
                !h.state.is_inner_x11_dnd_grab_active()
                    && !h.state.compositor_state.pressed_buttons.contains(&BTN_LEFT)
                    && h.outer_host
                        .events
                        .contains(&OuterEvent::OfferFinish(local_offer_2_pid))
                    && h.outer_host
                        .events
                        .contains(&OuterEvent::OfferDestroy(local_offer_2_pid))
            }),
            "local X11->X11 drop must release grab and finish outer offer: {:?}",
            h.outer_host.events
        );
        outer_source_2.dnd_finished();
        assert!(
            wait_for(&mut h, Duration::from_secs(5), |h| {
                !h.state.has_active_outer_drag()
                    && h.outer_host
                        .events
                        .contains(&OuterEvent::SourceDestroy(outer_source_2_pid))
            }),
            "outer dnd_finished must clean up outgoing X11->X11 drag"
        );

        let _ = xconn.destroy_window(typed_icon_win);
        let _ = xconn.destroy_window(or_icon_win);
        let _ = xconn.destroy_window(win);
        let _ = xconn.flush();
        drop(xconn);
        // Shut down Xwayland and dispatch EOF on `inner_display` so Smithay
        // releases every Xwayland `WlSurface` before the harness drops.
        for token in std::mem::take(&mut h.state.registration_tokens) {
            h.event_loop.handle().remove(token);
        }
        assert!(
            wait_for(&mut h, Duration::from_secs(5), |h| {
                h.inner_display
                    .handle()
                    .backend_handle()
                    .get_client_data(xw_client_id.clone())
                    .is_err()
            }),
            "Xwayland client must disconnect after teardown"
        );
        assert!(h.outer_conn.protocol_error().is_none());
    }
}
