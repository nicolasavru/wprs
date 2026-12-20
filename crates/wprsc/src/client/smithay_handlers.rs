// Copyright 2024 Google LLC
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

/// Handlers for events from smithay client toolkit.
use std::os::fd::OwnedFd;
use std::time::Instant;

use smithay_client_toolkit::reexports::protocols::wp::primary_selection::zv1::client::zwp_primary_selection_device_v1::ZwpPrimarySelectionDeviceV1;
use smithay_client_toolkit::reexports::protocols::wp::primary_selection::zv1::client::zwp_primary_selection_source_v1::ZwpPrimarySelectionSourceV1;
use smithay_client_toolkit::reexports::protocols::wp::viewporter::client::wp_viewport;
use smithay_client_toolkit::reexports::protocols::wp::viewporter::client::wp_viewport::WpViewport;
use smithay_client_toolkit::reexports::protocols::wp::viewporter::client::wp_viewporter::WpViewporter;
use smithay_client_toolkit::compositor::CompositorHandler;
use smithay_client_toolkit::compositor::SurfaceData;
use smithay_client_toolkit::data_device_manager::data_device::DataDeviceHandler;
use smithay_client_toolkit::data_device_manager::data_offer::DataOfferHandler;
use smithay_client_toolkit::data_device_manager::data_offer::DragOffer;
use smithay_client_toolkit::data_device_manager::data_source::DataSourceHandler;
use smithay_client_toolkit::data_device_manager::WritePipe;
use smithay_client_toolkit::dmabuf::DmabufFeedback;
use smithay_client_toolkit::dmabuf::DmabufHandler;
use smithay_client_toolkit::dmabuf::DmabufState;
use smithay_client_toolkit::output::OutputData;
use smithay_client_toolkit::output::OutputHandler;
use smithay_client_toolkit::output::OutputState;
use smithay_client_toolkit::primary_selection::device::PrimarySelectionDeviceHandler;
use smithay_client_toolkit::primary_selection::selection::PrimarySelectionSourceHandler;
use smithay_client_toolkit::reexports::client::protocol::wl_buffer;
use smithay_client_toolkit::reexports::client::protocol::wl_buffer::WlBuffer;
use smithay_client_toolkit::reexports::client::protocol::wl_callback;
use smithay_client_toolkit::reexports::client::protocol::wl_callback::WlCallback;
use smithay_client_toolkit::reexports::client::protocol::wl_data_device::WlDataDevice;
use smithay_client_toolkit::reexports::client::protocol::wl_data_device_manager::DndAction;
use smithay_client_toolkit::reexports::client::protocol::wl_data_source::WlDataSource;
use smithay_client_toolkit::reexports::client::protocol::wl_keyboard::WlKeyboard;
use smithay_client_toolkit::reexports::client::protocol::wl_output::Transform;
use smithay_client_toolkit::reexports::client::protocol::wl_output::WlOutput;
use smithay_client_toolkit::reexports::client::protocol::wl_pointer::WlPointer;
use smithay_client_toolkit::reexports::client::protocol::wl_seat::WlSeat;
use smithay_client_toolkit::reexports::client::protocol::wl_subcompositor::Event as WlSubcompositorEvent;
use smithay_client_toolkit::reexports::client::protocol::wl_subcompositor::WlSubcompositor;
use smithay_client_toolkit::reexports::client::protocol::wl_subsurface::Event as WlSubsurfaceEvent;
use smithay_client_toolkit::reexports::client::protocol::wl_subsurface::WlSubsurface;
use smithay_client_toolkit::reexports::client::protocol::wl_surface::WlSurface;
use smithay_client_toolkit::reexports::client::Connection;
use smithay_client_toolkit::reexports::client::Dispatch;
use smithay_client_toolkit::reexports::client::Proxy;
use smithay_client_toolkit::reexports::client::QueueHandle;
use smithay_client_toolkit::reexports::client::WEnum;
use smithay_client_toolkit::reexports::csd_frame::WindowState as CsdWindowState;
use smithay_client_toolkit::reexports::protocols::ext::background_effect::v1::client::ext_background_effect_manager_v1;
use smithay_client_toolkit::reexports::protocols::ext::background_effect::v1::client::ext_background_effect_manager_v1::ExtBackgroundEffectManagerV1;
use smithay_client_toolkit::reexports::protocols::ext::background_effect::v1::client::ext_background_effect_surface_v1::ExtBackgroundEffectSurfaceV1;
use smithay_client_toolkit::reexports::protocols::wp::color_management::v1::client::wp_color_management_output_v1;
use smithay_client_toolkit::reexports::protocols::wp::color_management::v1::client::wp_color_management_output_v1::WpColorManagementOutputV1;
use smithay_client_toolkit::reexports::protocols::wp::color_management::v1::client::wp_color_management_surface_v1::WpColorManagementSurfaceV1;
use smithay_client_toolkit::reexports::protocols::wp::color_management::v1::client::wp_color_manager_v1;
use smithay_client_toolkit::reexports::protocols::wp::color_management::v1::client::wp_color_manager_v1::WpColorManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::color_management::v1::client::wp_image_description_creator_params_v1::WpImageDescriptionCreatorParamsV1;
use smithay_client_toolkit::reexports::protocols::wp::color_management::v1::client::wp_image_description_info_v1;
use smithay_client_toolkit::reexports::protocols::wp::color_management::v1::client::wp_image_description_info_v1::WpImageDescriptionInfoV1;
use smithay_client_toolkit::reexports::protocols::wp::color_management::v1::client::wp_image_description_v1;
use smithay_client_toolkit::reexports::protocols::wp::color_management::v1::client::wp_image_description_v1::WpImageDescriptionV1;
use smithay_client_toolkit::reexports::protocols::wp::color_representation::v1::client::wp_color_representation_manager_v1;
use smithay_client_toolkit::reexports::protocols::wp::color_representation::v1::client::wp_color_representation_manager_v1::WpColorRepresentationManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::color_representation::v1::client::wp_color_representation_surface_v1::WpColorRepresentationSurfaceV1;
use smithay_client_toolkit::reexports::protocols::ext::data_control::v1::client::ext_data_control_manager_v1::ExtDataControlManagerV1;
use smithay_client_toolkit::reexports::protocols::ext::idle_notify::v1::client::ext_idle_notifier_v1::ExtIdleNotifierV1;
use smithay_client_toolkit::reexports::protocols::wp::alpha_modifier::v1::client::wp_alpha_modifier_surface_v1::WpAlphaModifierSurfaceV1;
use smithay_client_toolkit::reexports::protocols::wp::alpha_modifier::v1::client::wp_alpha_modifier_v1::WpAlphaModifierV1;
use smithay_client_toolkit::reexports::protocols::wp::commit_timing::v1::client::wp_commit_timer_v1::WpCommitTimerV1;
use smithay_client_toolkit::reexports::protocols::wp::commit_timing::v1::client::wp_commit_timing_manager_v1::WpCommitTimingManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::content_type::v1::client::wp_content_type_manager_v1::WpContentTypeManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::content_type::v1::client::wp_content_type_v1::WpContentTypeV1;
use smithay_client_toolkit::reexports::protocols::wp::fifo::v1::client::wp_fifo_manager_v1::WpFifoManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::fifo::v1::client::wp_fifo_v1::WpFifoV1;
use smithay_client_toolkit::reexports::protocols::wp::fractional_scale::v1::client::wp_fractional_scale_manager_v1::WpFractionalScaleManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::fractional_scale::v1::client::wp_fractional_scale_v1;
use smithay_client_toolkit::reexports::protocols::wp::fractional_scale::v1::client::wp_fractional_scale_v1::WpFractionalScaleV1;
use smithay_client_toolkit::reexports::protocols::wp::idle_inhibit::zv1::client::zwp_idle_inhibit_manager_v1::ZwpIdleInhibitManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::idle_inhibit::zv1::client::zwp_idle_inhibitor_v1::ZwpIdleInhibitorV1;
use smithay_client_toolkit::reexports::protocols::wp::keyboard_shortcuts_inhibit::zv1::client::zwp_keyboard_shortcuts_inhibit_manager_v1::ZwpKeyboardShortcutsInhibitManagerV1;
#[cfg(target_os = "linux")]
use smithay_client_toolkit::reexports::protocols::wp::linux_dmabuf::zv1::client::zwp_linux_buffer_params_v1;
use smithay_client_toolkit::reexports::protocols::wp::linux_dmabuf::zv1::client::zwp_linux_buffer_params_v1::ZwpLinuxBufferParamsV1;
use smithay_client_toolkit::reexports::protocols::wp::linux_dmabuf::zv1::client::zwp_linux_dmabuf_feedback_v1::ZwpLinuxDmabufFeedbackV1;
#[cfg(target_os = "linux")]
use smithay_client_toolkit::reexports::protocols::wp::linux_dmabuf::zv1::client::zwp_linux_dmabuf_v1;
#[cfg(target_os = "linux")]
use smithay_client_toolkit::reexports::protocols::wp::linux_dmabuf::zv1::client::zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1;
use smithay_client_toolkit::reexports::protocols::wp::linux_drm_syncobj::v1::client::wp_linux_drm_syncobj_manager_v1::WpLinuxDrmSyncobjManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::linux_drm_syncobj::v1::client::wp_linux_drm_syncobj_surface_v1::WpLinuxDrmSyncobjSurfaceV1;
use smithay_client_toolkit::reexports::protocols::wp::linux_drm_syncobj::v1::client::wp_linux_drm_syncobj_timeline_v1::WpLinuxDrmSyncobjTimelineV1;
use smithay_client_toolkit::reexports::protocols::wp::pointer_constraints::zv1::client::zwp_pointer_constraints_v1::ZwpPointerConstraintsV1;
use smithay_client_toolkit::reexports::protocols::wp::pointer_gestures::zv1::client::zwp_pointer_gestures_v1::ZwpPointerGesturesV1;
use smithay_client_toolkit::reexports::protocols::wp::pointer_warp::v1::client::wp_pointer_warp_v1::WpPointerWarpV1;
use smithay_client_toolkit::reexports::protocols::wp::presentation_time::client::wp_presentation;
use smithay_client_toolkit::reexports::protocols::wp::presentation_time::client::wp_presentation::WpPresentation;
use smithay_client_toolkit::reexports::protocols::wp::presentation_time::client::wp_presentation_feedback;
use smithay_client_toolkit::reexports::protocols::wp::presentation_time::client::wp_presentation_feedback::WpPresentationFeedback;
use smithay_client_toolkit::reexports::protocols::wp::relative_pointer::zv1::client::zwp_relative_pointer_manager_v1::ZwpRelativePointerManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::single_pixel_buffer::v1::client::wp_single_pixel_buffer_manager_v1::WpSinglePixelBufferManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::tablet::zv2::client::zwp_tablet_manager_v2::ZwpTabletManagerV2;
use smithay_client_toolkit::reexports::protocols::wp::tearing_control::v1::client::wp_tearing_control_manager_v1::WpTearingControlManagerV1;
use smithay_client_toolkit::reexports::protocols::wp::tearing_control::v1::client::wp_tearing_control_v1::WpTearingControlV1;
use smithay_client_toolkit::reexports::protocols::wp::text_input::zv3::client::zwp_text_input_manager_v3::ZwpTextInputManagerV3;
use smithay_client_toolkit::reexports::protocols::xdg::activation::v1::client::xdg_activation_token_v1;
use smithay_client_toolkit::reexports::protocols::xdg::activation::v1::client::xdg_activation_token_v1::XdgActivationTokenV1;
use smithay_client_toolkit::reexports::protocols::xdg::activation::v1::client::xdg_activation_v1::XdgActivationV1;
use smithay_client_toolkit::reexports::protocols::xdg::decoration::zv1::client::zxdg_toplevel_decoration_v1;
use smithay_client_toolkit::reexports::protocols::xdg::decoration::zv1::client::zxdg_toplevel_decoration_v1::ZxdgToplevelDecorationV1;
use smithay_client_toolkit::reexports::protocols::xdg::dialog::v1::client::xdg_dialog_v1::XdgDialogV1;
use smithay_client_toolkit::reexports::protocols::xdg::system_bell::v1::client::xdg_system_bell_v1::XdgSystemBellV1;
use smithay_client_toolkit::reexports::protocols::xdg::toplevel_drag::v1::client::xdg_toplevel_drag_manager_v1::XdgToplevelDragManagerV1;
use smithay_client_toolkit::reexports::protocols::xdg::toplevel_drag::v1::client::xdg_toplevel_drag_v1::XdgToplevelDragV1;
use smithay_client_toolkit::reexports::protocols::xdg::toplevel_icon::v1::client::xdg_toplevel_icon_manager_v1;
use smithay_client_toolkit::reexports::protocols::xdg::toplevel_icon::v1::client::xdg_toplevel_icon_manager_v1::XdgToplevelIconManagerV1;
use smithay_client_toolkit::reexports::protocols::xdg::toplevel_icon::v1::client::xdg_toplevel_icon_v1::XdgToplevelIconV1;
use smithay_client_toolkit::reexports::protocols::xdg::toplevel_tag::v1::client::xdg_toplevel_tag_manager_v1::XdgToplevelTagManagerV1;
use smithay_client_toolkit::reexports::protocols_wlr::data_control::v1::client::zwlr_data_control_manager_v1::ZwlrDataControlManagerV1;
use smithay_client_toolkit::registry::ProvidesRegistryState;
use smithay_client_toolkit::registry::RegistryState;
use smithay_client_toolkit::registry_handlers;
use smithay_client_toolkit::seat::keyboard::KeyEvent;
use smithay_client_toolkit::seat::keyboard::KeyboardHandler;
use smithay_client_toolkit::seat::keyboard::Keymap;
use smithay_client_toolkit::seat::keyboard::Keysym;
use smithay_client_toolkit::seat::keyboard::Modifiers;
use smithay_client_toolkit::seat::keyboard::RawModifiers;
use smithay_client_toolkit::seat::keyboard::RepeatInfo;
use smithay_client_toolkit::seat::pointer::PointerEvent;
use smithay_client_toolkit::seat::pointer::PointerEventKind;
use smithay_client_toolkit::seat::pointer::PointerHandler;
use smithay_client_toolkit::seat::pointer::ThemeSpec;
use smithay_client_toolkit::seat::Capability;
use smithay_client_toolkit::seat::SeatHandler;
use smithay_client_toolkit::seat::SeatState;
use smithay_client_toolkit::shell::xdg::popup;
use smithay_client_toolkit::shell::xdg::window::Window;
use smithay_client_toolkit::shell::xdg::window::WindowConfigure;
use smithay_client_toolkit::shell::xdg::window::WindowHandler;
use smithay_client_toolkit::shell::WaylandSurface;
use smithay_client_toolkit::shm::Shm;
use smithay_client_toolkit::shm::ShmHandler;
use tracing::Span;
use wayland_protocols_experimental::session_management::v1::client::xx_session_manager_v1::XxSessionManagerV1;
use wayland_protocols_experimental::session_management::v1::client::xx_session_v1;
use wayland_protocols_experimental::session_management::v1::client::xx_session_v1::XxSessionV1;
use wayland_protocols_experimental::session_management::v1::client::xx_toplevel_session_v1;
use wayland_protocols_experimental::session_management::v1::client::xx_toplevel_session_v1::XxToplevelSessionV1;

use crate::client::ActivationTokenData;
use crate::client::HostAlphaModifierManager;
use crate::client::HostBackgroundEffectManager;
use crate::client::HostColorManagementManager;
use crate::client::HostColorRepresentationManager;
use crate::client::HostImageDescriptionInfoData;
use crate::client::HostImageDescriptionTarget;
use crate::client::HostCommitTimingManager;
use crate::client::HostDataControlDevice;
use crate::client::HostFifoManager;
use crate::client::HostIdleInhibitManager;
use crate::client::HostIdleNotifier;
use crate::client::HostKeyboardShortcutsInhibitManager;
use crate::client::HostPointer;
use crate::client::HostPointerConstraintsManager;
use crate::client::HostPointerGesturesManager;
use crate::client::HostPointerWarpManager;
use crate::client::HostPresentation;
use crate::client::HostPresentationFeedbackData;
use crate::client::HostRelativePointerManager;
use crate::client::HostSelectionOffer;
use crate::client::HostSessionProxyRef;
use crate::client::HostSystemBell;
use crate::client::HostTabletManager;
use crate::client::HostTearingControlManager;
use crate::client::HostTextInputManager;
use crate::client::HostToplevelSessionProxyRef;
use crate::client::HostToplevelTagManager;
use crate::client::HostTouch;
use crate::client::HostXdgSessionManager;
use crate::client::HostXdgToplevelDragManager;
use crate::client::HostXdgToplevelSessionData;
use crate::client::HostXdgWmDialog;
use crate::client::IconShmBufferData;
use crate::client::InitialOutputSyncData;
use crate::client::PlainFallbackCursor;
use crate::client::RemoteClient;
use crate::client::Role;
use crate::client::SinglePixelBufferData;
use crate::client::SurfaceFlushContext;
use crate::client::WprsClientState;
use crate::client::draw_surface_with_border;
use crate::client::pointer_coalescer::PointerCoalesceContext;
use crate::client::server_handlers::is_resize_edge_cursor;
use crate::client::subsurface;
use crate::client::sync_and_commit_toplevel_border_if_changed;
use crate::client::ungrab_chord::KeyPressOutcome;
use crate::client::window_border::BorderSyncContext;
use crate::client::xdg_shell::HostToplevelDecorationData;
use crate::client::xdg_shell::should_retry_post_restore_fullscreen;
use crate::local_dmabuf::DmabufV3SyncData;
#[cfg(target_os = "linux")]
use crate::local_dmabuf::HostDmabufParamsData;
#[cfg(target_os = "linux")]
use crate::local_dmabuf::HostDmabufParamsFactoryData;
use crate::local_dmabuf::HostSyncobjManager;
use crate::local_dmabuf::host_caps_from_dmabuf_feedback;
use crate::local_dmabuf::host_caps_from_v3_modifiers;
use crate::local_dmabuf::surface_feedback_from_dmabuf_feedback;
use crate::proto_conv::FromSctk;
use crate::proto_conv::OutputInfoExt;
use crate::proto_conv::PointerEventExt;
use crate::proto_conv::PopupConfigureExt;
use crate::proto_conv::ToplevelConfigureExt;
use crate::xdg_session_protocol::client::xdg_session_manager_v1::XdgSessionManagerV1;
use crate::xdg_session_protocol::client::xdg_session_v1;
use crate::xdg_session_protocol::client::xdg_session_v1::XdgSessionV1;
use crate::xdg_session_protocol::client::xdg_toplevel_session_v1;
use crate::xdg_session_protocol::client::xdg_toplevel_session_v1::XdgToplevelSessionV1;
use wprs_protocol::args;
use wprs_protocol::constants::WAN_CONSTRAINED_MIN_RTT;
use wprs_protocol::file_dnd;
use wprs_protocol::prelude::*;
use wprs_protocol::selection;
use wprs_protocol::selection::HostSelectionBackend;
use wprs_protocol::serialization::ClientId;
use wprs_protocol::serialization::Event;
use wprs_protocol::serialization::SendType;
use wprs_protocol::serialization::wayland;
use wprs_protocol::serialization::wayland::ClientSurface;
use wprs_protocol::serialization::wayland::CursorImage;
use wprs_protocol::serialization::wayland::CursorImageStatus;
use wprs_protocol::serialization::wayland::CursorShape;
use wprs_protocol::serialization::wayland::DataDestinationEvent;
use wprs_protocol::serialization::wayland::DataEvent;
use wprs_protocol::serialization::wayland::DataSourceEvent;
use wprs_protocol::serialization::wayland::DragEnter;
use wprs_protocol::serialization::wayland::KeyInner;
use wprs_protocol::serialization::wayland::KeyState;
use wprs_protocol::serialization::wayland::KeyboardEvent;
use wprs_protocol::serialization::wayland::MAX_ACTIVATION_TOKEN_LEN;
use wprs_protocol::serialization::wayland::Output;
use wprs_protocol::serialization::wayland::OutputEvent;
use wprs_protocol::serialization::wayland::OutputInfo;
use wprs_protocol::serialization::wayland::PointerConstraintEvent;
use wprs_protocol::serialization::wayland::RawModifiers as SerRawModifiers;
use wprs_protocol::serialization::wayland::RepeatInfo as SerRepeatInfo;
use wprs_protocol::serialization::wayland::SelectionKind;
use wprs_protocol::serialization::wayland::SurfaceEvent;
use wprs_protocol::serialization::wayland::SurfaceEventPayload::OutputsChanged;
use wprs_protocol::serialization::wayland::SurfaceEventPayload::PreferredFractionalScale;
use wprs_protocol::serialization::wayland::WlSurfaceId;
use wprs_protocol::serialization::wayland::sanitize_activation_token;
use wprs_protocol::serialization::xdg_shell::DecorationMode;
use wprs_protocol::serialization::xdg_shell::PopupConfigure;
use wprs_protocol::serialization::xdg_shell::PopupEvent;
use wprs_protocol::serialization::xdg_shell::ToplevelClose;
use wprs_protocol::serialization::xdg_shell::ToplevelConfigure;
use wprs_protocol::serialization::xdg_shell::ToplevelEvent;
use wprs_protocol::time::BootTime;

impl WprsClientState {
    pub(crate) fn send_surface_outputs(&self, surface: &WlSurface) {
        let Some(&ClientSurface {
            client: client_id,
            surface: surface_id,
        }) = self.object_bimap.get_by_right(&surface.id())
        else {
            return;
        };
        if self.is_surface_detached(client_id, surface_id) {
            return;
        }
        let outputs = surface.data::<SurfaceData<()>>().map(SurfaceData::outputs);

        if let Some(outputs) = outputs {
            let outputs = outputs
                .filter_map(|output| {
                    output.data::<OutputData>().map(|data| Output {
                        id: data.with_output_info(|info| info.id),
                    })
                })
                .collect();

            self.serializer
                .writer()
                .send(SendType::Object(Event::Surface(SurfaceEvent {
                    surface_id,
                    payload: OutputsChanged(outputs),
                })));
        }
    }
}

fn commit_children_and_draw(
    client: &mut RemoteClient,
    surface_id: WlSurfaceId,
    flush_ctx: SurfaceFlushContext<'_>,
    border_ctx: &BorderSyncContext<'_>,
) {
    let any_child_attached =
        match subsurface::commit_sync_children(surface_id, &mut client.surfaces, flush_ctx) {
            Ok(attached) => attached,
            Err(err) => {
                Err::<(), _>(err).log_and_ignore(loc!());
                false
            },
        };
    draw_surface_with_border(
        &mut client.surfaces,
        surface_id,
        flush_ctx,
        any_child_attached,
        border_ctx,
    )
    .map(|_| ())
    .log_and_ignore(loc!());
}

impl CompositorHandler for WprsClientState {
    #[instrument(skip(self, _conn, _qh, surface), level = "debug")]
    fn scale_factor_changed(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        surface: &WlSurface,
        new_factor: i32,
    ) {
        if new_factor < 1 {
            return;
        }
        // Refresh SCTK `ThemedPointer` cursor buffer scale when the host
        // compositor moves the themed cursor surface across mixed-DPI outputs.
        let themed_cursor_pointer = self.input.seat_objects.iter().find_map(|seat_obj| {
            let host_ptr = seat_obj.pointer.as_ref()?;
            (host_ptr.themed_cursor_surface() == Some(surface)).then(|| host_ptr.pointer().clone())
        });
        if let Some(pointer) = themed_cursor_pointer {
            self.apply_current_cursor_image(Some(&pointer))
                .log_and_ignore(loc!());
            return;
        }
        let Some(&ClientSurface {
            client: client_id,
            surface: surface_id,
        }) = self.object_bimap.get_by_right(&surface.id())
        else {
            return;
        };
        let is_detached = self.is_surface_detached(client_id, surface_id);
        let Some(remote_surface) = self
            .remote_display
            .clients
            .get_mut(&client_id)
            .and_then(|client| client.surfaces.get_mut(&surface_id))
        else {
            return;
        };
        if remote_surface.last_preferred_buffer_scale == Some(new_factor) {
            return;
        }
        remote_surface.last_preferred_buffer_scale = Some(new_factor);
        if !is_detached {
            self.serializer
                .writer()
                .send(SendType::Object(Event::Surface(SurfaceEvent {
                    surface_id,
                    payload:
                        wprs_protocol::serialization::wayland::SurfaceEventPayload::PreferredBufferScale(
                            new_factor,
                        ),
                })));
        }
    }

    #[instrument(skip(self, _conn, _qh, surface), level = "debug")]
    fn transform_changed(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        surface: &WlSurface,
        new_transform: Transform,
    ) {
        let Some(&ClientSurface {
            client: client_id,
            surface: surface_id,
        }) = self.object_bimap.get_by_right(&surface.id())
        else {
            return;
        };
        let wire_transform =
            wprs_protocol::serialization::wayland::Transform::from_sctk(new_transform);
        let is_detached = self.is_surface_detached(client_id, surface_id);
        let Some(remote_surface) = self
            .remote_display
            .clients
            .get_mut(&client_id)
            .and_then(|client| client.surfaces.get_mut(&surface_id))
        else {
            return;
        };
        if remote_surface.last_preferred_buffer_transform == Some(wire_transform) {
            return;
        }
        remote_surface.last_preferred_buffer_transform = Some(wire_transform);
        if !is_detached {
            self.serializer
                .writer()
                .send(SendType::Object(Event::Surface(SurfaceEvent {
                    surface_id,
                    payload:
                        wprs_protocol::serialization::wayland::SurfaceEventPayload::PreferredBufferTransform(
                            wire_transform,
                        ),
                })));
        }
    }

    #[instrument(skip(self, _conn, qh, _time), level = "debug")]
    fn frame(
        &mut self,
        _conn: &Connection,
        qh: &QueueHandle<Self>,
        surface: &WlSurface,
        _time: u32,
    ) {
        let Some(&ClientSurface {
            client: client_id,
            surface: surface_id,
        }) = self.object_bimap.get_by_right(&surface.id())
        else {
            return;
        };
        let is_detached = self.is_surface_detached(client_id, surface_id);
        let flush_ctx = SurfaceFlushContext::from_globals(&self.globals, qh);
        let Some(client) = self.remote_display.clients.get_mut(&client_id) else {
            return;
        };

        let sync_outcome = if !is_detached {
            match subsurface::commit_dirty_sync_children(
                surface_id,
                &mut client.surfaces,
                flush_ctx,
            ) {
                Ok(outcome) => outcome,
                Err(err) => {
                    Err::<(), _>(err).log_and_ignore(loc!());
                    subsurface::SyncCommitOutcome::default()
                },
            }
        } else {
            subsurface::SyncCommitOutcome::default()
        };

        let (should_draw, pause_transition) = {
            let Ok(surface) = client.surface(&surface_id) else {
                return;
            };
            surface.frame_callback_completed = true;
            let pause_transition = surface.pause_tracker.on_frame_done();
            if is_detached {
                return;
            }
            let is_sync = matches!(&surface.role, Some(Role::SubSurface(sub)) if sub.sync);
            let should_draw = !is_sync
                && (surface.has_dirty_buffer()
                    || surface.has_pending_attrs()
                    || sync_outcome.any_committed);
            (should_draw, pause_transition)
        };
        let mut committed = false;
        if should_draw {
            let border_ctx = self.globals.border_sync_context(
                self.resolved_border_color,
                self.border_width.get(),
                qh,
            );
            draw_surface_with_border(
                &mut client.surfaces,
                surface_id,
                flush_ctx,
                sync_outcome.any_attached,
                &border_ctx,
            )
            .map(|_| ())
            .log_and_ignore(loc!());
            committed = true;
        }
        if committed {
            self.flush_committed_pointer_constraints_for_tree(client_id, surface_id);
        }
        if let Some(paused) = pause_transition {
            self.send_surface_paused(surface_id, paused);
        }
    }

    fn surface_enter(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        surface: &WlSurface,
        _output: &WlOutput,
    ) {
        self.send_surface_outputs(surface);
    }

    fn surface_leave(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        surface: &WlSurface,
        _output: &WlOutput,
    ) {
        self.send_surface_outputs(surface);
    }
}

impl OutputHandler for WprsClientState {
    fn output_state(&mut self) -> &mut OutputState {
        &mut self.globals.output_state
    }

    #[instrument(skip(self, _conn, qh), level = "debug")]
    fn new_output(&mut self, _conn: &Connection, qh: &QueueHandle<Self>, output: WlOutput) {
        let Some(output_info) = self
            .output_state()
            .info(&output)
            .and_then(OutputInfo::try_from_sctk)
        else {
            warn!("Ignoring new_output with missing SCTK OutputInfo or modes.");
            return;
        };
        let output_id = output_info.id;
        if let Some(pres) = self.globals.presentation.as_ref() {
            pres.reset_probe_throttle();
        }
        self.on_color_management_output_added(output_id, &output, qh);
        self.serializer
            .writer()
            .send(SendType::Object(Event::Output(Box::new(OutputEvent::New(
                output_info,
            )))));
        self.reconcile_client_fullscreen_outputs(None);
    }

    #[instrument(skip(self, _conn, _qh), level = "debug")]
    fn update_output(&mut self, _conn: &Connection, _qh: &QueueHandle<Self>, output: WlOutput) {
        let Some(output_info) = self
            .output_state()
            .info(&output)
            .and_then(OutputInfo::try_from_sctk)
        else {
            warn!("Ignoring update_output with missing SCTK OutputInfo or modes.");
            return;
        };
        if let Some(pres) = self.globals.presentation.as_ref() {
            pres.reset_probe_throttle();
        }
        self.serializer
            .writer()
            .send(SendType::Object(Event::Output(Box::new(
                OutputEvent::Update(output_info),
            ))));
        self.reconcile_client_fullscreen_outputs(None);
    }

    #[instrument(skip(self, _conn, _qh), level = "debug")]
    fn output_destroyed(&mut self, _conn: &Connection, _qh: &QueueHandle<Self>, output: WlOutput) {
        let Some(output_info) = self
            .output_state()
            .info(&output)
            .and_then(OutputInfo::try_from_sctk)
        else {
            return;
        };
        let destroyed_id = output_info.id;
        self.on_color_management_output_removed(destroyed_id);
        self.serializer
            .writer()
            .send(SendType::Object(Event::Output(Box::new(
                OutputEvent::Destroy(output_info),
            ))));
        self.reconcile_client_fullscreen_outputs(Some(destroyed_id));
    }
}

impl WindowHandler for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn request_close(&mut self, _conn: &Connection, _qh: &QueueHandle<Self>, window: &Window) {
        let Some(&ClientSurface {
            client: client_id,
            surface: surface_id,
        }) = self.object_bimap.get_by_right(&window.wl_surface().id())
        else {
            return;
        };
        if self.is_surface_detached(client_id, surface_id) {
            if let Some(toplevel) = self
                .remote_display
                .clients
                .get_mut(&client_id)
                .and_then(|client| client.surfaces.get_mut(&surface_id))
                .and_then(|surface| surface.role.as_mut())
                .and_then(Role::as_xdg_toplevel_mut)
            {
                toplevel.pending_close = true;
            }
            return;
        }

        self.serializer
            .writer()
            .send(SendType::Object(Event::Toplevel(ToplevelEvent::Close(
                ToplevelClose { surface_id },
            ))));
    }

    #[instrument(skip_all, level = "debug")]
    fn configure(
        &mut self,
        _conn: &Connection,
        qh: &QueueHandle<Self>,
        window: &Window,
        configure: WindowConfigure,
        serial: u32,
    ) {
        let Some(&ClientSurface {
            client: client_id,
            surface: surface_id,
        }) = self.object_bimap.get_by_right(&window.wl_surface().id())
        else {
            return;
        };
        let border_ctx = self.globals.border_sync_context(
            self.resolved_border_color,
            self.border_width.get(),
            qh,
        );
        let is_detached = self.is_surface_detached(client_id, surface_id);

        let Some(client) = self.remote_display.clients.get_mut(&client_id) else {
            return;
        };
        let is_suspended = configure.state.contains(CsdWindowState::SUSPENDED);
        let is_resizing = configure.is_resizing();
        let now = Instant::now();
        let mut wire_configure =
            ToplevelConfigure::from_sctk_configure(&surface_id, configure, serial);
        let client_fullscreen = self.client_fullscreen;
        let (was_configured, session_restored, configure_to_send, arm_timer, pause_transition) = {
            let Ok(surface) = client.surface(&surface_id) else {
                return;
            };
            let Some(toplevel) = surface.role.as_mut().and_then(Role::as_xdg_toplevel_mut) else {
                return;
            };
            if let Some(mode) = toplevel.pending_host_decoration_mode() {
                wire_configure.decoration_mode = mode;
            }
            toplevel.record_host_configure(wire_configure, is_suspended);
            if is_detached {
                sync_and_commit_toplevel_border_if_changed(client, surface_id, &border_ctx);
                return;
            }
            let session_restored = std::mem::take(&mut toplevel.pending_session_restored);
            wire_configure.session_restored = session_restored;
            let was_configured = std::mem::replace(&mut toplevel.configured, true);
            let was_pending = toplevel.resize_pacer.pending_deadline().is_some();
            if should_retry_post_restore_fullscreen(
                client_fullscreen,
                session_restored,
                was_configured,
                wire_configure.state.is_fullscreen(),
                toplevel.fullscreen,
                toplevel.post_restore_fullscreen_retried,
            ) {
                toplevel.post_restore_fullscreen_retried = true;
                toplevel.on_fullscreen_request(true);
                toplevel.local_window.set_fullscreen(None);
            }
            let configure_to_send = toplevel.resize_pacer.on_configure(
                wire_configure,
                is_resizing,
                !was_configured,
                now,
            );
            let arm_timer = (!was_pending)
                .then(|| toplevel.resize_pacer.pending_deadline())
                .flatten();
            let pause_transition = surface.pause_tracker.on_suspended(is_suspended);
            (
                was_configured,
                session_restored,
                configure_to_send,
                arm_timer,
                pause_transition,
            )
        };
        if !was_configured {
            let flush_ctx = SurfaceFlushContext::from_globals(&self.globals, qh);
            commit_children_and_draw(client, surface_id, flush_ctx, &border_ctx);
            self.flush_committed_pointer_constraints_for_tree(client_id, surface_id);
        } else {
            sync_and_commit_toplevel_border_if_changed(client, surface_id, &border_ctx);
        }
        if !was_configured && !session_restored && client_fullscreen {
            self.reconcile_client_fullscreen_outputs(None);
        }

        // Send `Paused(true)` before `Configure(Suspended)` so `wprsd` is
        // already paused if the remote app reacts to `Suspended`, and send
        // `Configure` before `Paused(false)` so the remote app sees the
        // un-suspended configure before its held frame callbacks fire.
        if pause_transition == Some(true) {
            self.send_surface_paused(surface_id, true);
        }
        if let Some(configure) = configure_to_send {
            self.serializer
                .writer()
                .send(SendType::Object(Event::Toplevel(ToplevelEvent::Configure(
                    configure,
                ))));
        } else if let Some((generation, deadline)) = arm_timer {
            self.arm_resize_pacer_timer(client_id, surface_id, generation, deadline, now);
        }
        if pause_transition == Some(false) {
            self.send_surface_paused(surface_id, false);
        }
    }
}

impl popup::PopupHandler for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn configure(
        &mut self,
        _conn: &Connection,
        qh: &QueueHandle<Self>,
        popup: &popup::Popup,
        configure: popup::PopupConfigure,
    ) {
        let Some(&ClientSurface {
            client: client_id,
            surface: surface_id,
        }) = self.object_bimap.get_by_right(&popup.wl_surface().id())
        else {
            return;
        };

        let Some(client) = self.remote_display.clients.get_mut(&client_id) else {
            return;
        };
        let Ok(surface) = client.surface(&surface_id) else {
            return;
        };
        let Some(remote_popup) = surface.role.as_mut().and_then(Role::as_xdg_popup_mut) else {
            return;
        };
        let border_ctx = self.globals.border_sync_context(
            self.resolved_border_color,
            self.border_width.get(),
            qh,
        );
        if !std::mem::replace(&mut remote_popup.configured, true) {
            let flush_ctx = SurfaceFlushContext::from_globals(&self.globals, qh);
            commit_children_and_draw(client, surface_id, flush_ctx, &border_ctx);
            self.flush_committed_pointer_constraints_for_tree(client_id, surface_id);
        }

        self.serializer
            .writer()
            .send(SendType::Object(Event::Popup(PopupEvent::Configure(
                PopupConfigure::from_sctk_configure(&surface_id, configure),
            ))));
    }

    #[instrument(skip_all, level = "debug")]
    fn done(&mut self, _conn: &Connection, _qh: &QueueHandle<Self>, popup: &popup::Popup) {
        let Some(&ClientSurface {
            surface: surface_id,
            ..
        }) = self.object_bimap.get_by_right(&popup.wl_surface().id())
        else {
            return;
        };
        self.serializer
            .writer()
            .send(SendType::Object(Event::Popup(PopupEvent::Done(surface_id))));
    }
}

impl SeatHandler for WprsClientState {
    fn seat_state(&mut self) -> &mut SeatState {
        &mut self.globals.seat_state
    }

    fn new_seat(&mut self, _: &Connection, _: &QueueHandle<Self>, seat: WlSeat) {
        self.ensure_seat_object(seat);
    }

    fn new_capability(
        &mut self,
        _conn: &Connection,
        qh: &QueueHandle<Self>,
        seat: WlSeat,
        capability: Capability,
    ) {
        let seat_idx = self.ensure_seat_object(seat.clone());
        let seat_obj = &mut self.input.seat_objects[seat_idx];

        if capability == Capability::Keyboard && seat_obj.keyboard.is_none() {
            debug!("set keyboard capability");
            let keyboard = self
                .globals
                .seat_state
                .get_keyboard(qh, &seat, None)
                .expect("Failed to create keyboard");
            seat_obj.keyboard.replace(keyboard);
        } else if capability == Capability::Pointer && seat_obj.pointer.is_none() {
            debug!("set pointer capability");
            let make_plain_pointer = |globals: &mut crate::client::WaylandGlobals,
                                      qh: &QueueHandle<Self>| {
                let pointer = globals
                    .seat_state
                    .get_pointer(qh, &seat)
                    .expect("Failed to create pointer");
                let fallback_cursor = match PlainFallbackCursor::new(
                    globals.compositor_state.create_surface(qh),
                    &globals.shm_state,
                ) {
                    Ok(cursor) => Some(cursor),
                    Err(err) => {
                        warn!(
                            "Failed to initialize built-in SHM fallback cursor ({err}); cursor shape updates will remain no-ops."
                        );
                        None
                    },
                };
                let gestures = globals
                    .pointer_gestures_manager
                    .as_ref()
                    .map(|mgr| mgr.create_gestures(&pointer, qh));
                let relative_pointer = globals
                    .relative_pointer_manager
                    .as_ref()
                    .map(|mgr| mgr.create_relative_pointer(&pointer, qh));
                HostPointer::with_plain(pointer, fallback_cursor, gestures, relative_pointer)
            };
            let host_pointer = if let Some(cursor_shape_manager) =
                self.globals.cursor_shape_manager.as_ref()
            {
                let pointer = self
                    .globals
                    .seat_state
                    .get_pointer(qh, &seat)
                    .expect("Failed to create pointer");
                let shape_device = cursor_shape_manager.get_shape_device(&pointer, qh);
                let gestures = self
                    .globals
                    .pointer_gestures_manager
                    .as_ref()
                    .map(|mgr| mgr.create_gestures(&pointer, qh));
                let relative_pointer = self
                    .globals
                    .relative_pointer_manager
                    .as_ref()
                    .map(|mgr| mgr.create_relative_pointer(&pointer, qh));
                HostPointer::with_shape(pointer, shape_device, gestures, relative_pointer)
            } else if cfg!(target_os = "macos") {
                // Skip `wayland-cursor` on macOS: its `CursorTheme::grow()`
                // calls a second `ftruncate` on a `shm_open` fd, which XNU
                // rejects with `EINVAL` and panics. Attach a minimal built-in
                // SHM fallback cursor so `set_shape()` restores a visible
                // cursor even after `hide()`.
                make_plain_pointer(&mut self.globals, qh)
            } else {
                match self.globals.seat_state.get_pointer_with_theme::<_, ()>(
                    qh,
                    &seat,
                    self.globals.shm_state.wl_shm(),
                    self.globals.compositor_state.create_surface(qh),
                    ThemeSpec::default(),
                ) {
                    Ok(themed_pointer) => {
                        let gestures = self
                            .globals
                            .pointer_gestures_manager
                            .as_ref()
                            .map(|mgr| mgr.create_gestures(themed_pointer.pointer(), qh));
                        let relative_pointer =
                            self.globals.relative_pointer_manager.as_ref().map(|mgr| {
                                mgr.create_relative_pointer(themed_pointer.pointer(), qh)
                            });
                        HostPointer::with_themed(themed_pointer, gestures, relative_pointer)
                    },
                    Err(err) => {
                        warn!(
                            "Failed to initialize themed Wayland pointer ({err}); falling back to plain wl_pointer with built-in SHM fallback cursor."
                        );
                        make_plain_pointer(&mut self.globals, qh)
                    },
                }
            };
            seat_obj.pointer.replace(host_pointer);
            self.materialize_all_pointer_constraints();
        } else if capability == Capability::Touch && seat_obj.touch.is_none() {
            debug!("set touch capability");
            seat_obj.touch.replace(HostTouch::new(&seat, qh));
            self.sync_touch_capability();
        }
    }

    fn remove_capability(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        seat: WlSeat,
        capability: Capability,
    ) {
        let mut removed_pointer_id = None;
        let mut removed_touch_id = None;
        if let Some(seat_obj) = self.input.seat_objects.iter_mut().find(|s| s.seat == seat) {
            match capability {
                Capability::Keyboard if let Some(k) = seat_obj.keyboard.take() => {
                    if k.version() >= 3 {
                        k.release();
                    }
                    if self.input.seat_objects.iter().all(|s| s.keyboard.is_none()) {
                        self.input.clear_cached_keyboard_state();
                    }
                },
                Capability::Pointer => {
                    if let Some(host_pointer) = seat_obj.pointer.take() {
                        removed_pointer_id = Some(host_pointer.pointer().id());
                    }
                    if self.input.seat_objects.iter().all(|s| s.pointer.is_none()) {
                        self.input.last_enter_serial = None;
                    }
                },
                Capability::Touch => {
                    if let Some(host_touch) = seat_obj.touch.take() {
                        removed_touch_id = Some(host_touch.touch().id());
                    }
                },
                _ => {},
            }
        }
        if let Some(pointer_id) = removed_pointer_id {
            self.cancel_pointer_gestures_for_pointer(&pointer_id);
            self.on_host_pointer_removed_constraints(&pointer_id);
        }
        if let Some(touch_id) = removed_touch_id {
            self.on_host_touch_removed(&touch_id);
            self.sync_touch_capability();
        }
    }

    fn remove_seat(&mut self, _: &Connection, _: &QueueHandle<Self>, seat: WlSeat) {
        let mut removed_pointer_ids = Vec::new();
        let mut removed_touch_ids = Vec::new();
        let mut text_input_leaves = Vec::new();
        for seat_obj in &mut self.input.seat_objects {
            if seat_obj.seat != seat {
                continue;
            }
            if let Some(pointer) = seat_obj.pointer.as_ref() {
                removed_pointer_ids.push(pointer.pointer().id());
            }
            if let Some(touch) = seat_obj.touch.as_ref() {
                removed_touch_ids.push(touch.touch().id());
            }
            if let Some(mut host_ti) = seat_obj.text_input.take()
                && let Some(leave) = host_ti.on_proxy_removed()
            {
                text_input_leaves.push(leave);
            }
        }
        // Destroy host `ext_idle_notification_v1`,
        // `zwp_keyboard_shortcuts_inhibitor_v1`, and `zwp_tablet_*_v2` proxies
        // strictly before releasing `wl_seat`.
        self.on_host_seat_removed_idle_notify(&seat.id());
        self.on_host_seat_removed_keyboard_shortcuts_inhibit(&seat.id());
        self.on_host_seat_removed_tablet(&seat.id());
        self.input.seat_objects.retain(|s| s.seat != seat);
        if seat.version() >= 5 && seat.is_alive() {
            seat.release();
        }
        for pointer_id in removed_pointer_ids {
            self.cancel_pointer_gestures_for_pointer(&pointer_id);
            self.on_host_pointer_removed_constraints(&pointer_id);
        }
        for touch_id in removed_touch_ids {
            self.on_host_touch_removed(&touch_id);
        }
        self.sync_touch_capability();
        for leave in text_input_leaves {
            self.send_text_input_event(leave);
        }
        if self.input.seat_objects.iter().all(|s| s.pointer.is_none()) {
            self.input.last_enter_serial = None;
        }
        if self.input.seat_objects.iter().all(|s| s.keyboard.is_none()) {
            self.input.clear_cached_keyboard_state();
        }
    }
}

impl KeyboardHandler for WprsClientState {
    #[instrument(skip(self, _conn, _qh, _keyboard), level = "debug")]
    fn enter(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _keyboard: &WlKeyboard,
        surface: &WlSurface,
        serial: u32,
        raw: &[u32],
        keysyms: &[Keysym],
    ) {
        let Some(&target) = self.object_bimap.get_by_right(&surface.id()) else {
            // Ignore host enter events for surfaces already removed from
            // `object_bimap` (e.g., racing with destruction or reconnect).
            return;
        };
        let surface_id = target.surface;
        self.input.host_keyboard_focus = Some((target, serial));
        self.input.ungrab_chord.reset();
        if self.is_session_locked() || self.is_surface_detached(target.client, surface_id) {
            self.input.sent_pressed_keys.clear();
            return;
        }

        let (keycodes, keysyms) = if self.is_input_stalled(BootTime::now()) {
            self.input.sent_pressed_keys.clear();
            (Vec::new(), Vec::new())
        } else {
            self.input.sent_pressed_keys = raw.iter().copied().collect();
            (raw.into(), keysyms.iter().map(|k| k.raw()).collect())
        };

        // If the host compositor already entered `zwp_text_input_v3` on
        // `target` (e.g., pending replay after unlock/rebind), emit
        // `TextInputEvent::Enter` strictly before `KeyboardEvent::Enter`.
        for seat_obj in &mut self.input.seat_objects {
            if let Some(host_ti) = seat_obj.text_input.as_mut()
                && let Some(event) = host_ti.replay_enter_for_target(target, false)
            {
                self.serializer
                    .writer()
                    .send(SendType::Object(Event::TextInput(event)));
            }
        }

        self.serializer
            .writer()
            .send(SendType::Object(Event::KeyboardEvent(
                KeyboardEvent::Enter {
                    serial,
                    surface_id,
                    keycodes,
                    keysyms,
                },
            )));
    }

    #[instrument(skip(self, _conn, _qh, _keyboard), level = "debug")]
    fn leave(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _keyboard: &WlKeyboard,
        surface: &WlSurface,
        serial: u32,
    ) {
        let target = self.object_bimap.get_by_right(&surface.id()).copied();
        self.input.host_keyboard_focus = None;
        self.input.current_modifiers = Modifiers::default();
        self.input.ungrab_chord.reset();
        self.input.sent_pressed_keys.clear();
        if self.transport_closed
            || target.is_some_and(|cs| self.is_surface_detached(cs.client, cs.surface))
        {
            return;
        }
        self.serializer
            .writer()
            .send(SendType::Object(Event::KeyboardEvent(
                KeyboardEvent::Leave { serial },
            )));
    }

    // INTENTIONALLY NOT LOGGING KEY EVENTS
    #[instrument(
        skip(self, _conn, _qh, _keyboard, event),
        fields(event = "<redacted>"),
        level = "debug"
    )]
    fn press_key(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _keyboard: &WlKeyboard,
        serial: u32,
        event: KeyEvent,
    ) {
        if self.transport_closed || self.is_session_locked() || self.is_keyboard_focus_detached() {
            return;
        }
        let boot_now = BootTime::now();
        let now_ns = u64::try_from(boot_now.as_duration().as_nanos()).unwrap_or(u64::MAX);
        if self.input.ungrab_chord.on_key_press(
            now_ns,
            self.input.current_modifiers,
            event.keysym,
            event.raw_code,
        ) == KeyPressOutcome::SwallowAndToggle
        {
            self.toggle_local_grab_for_focused_toplevel();
            return;
        }
        if self.is_input_stalled(boot_now) {
            return;
        }
        let now = Instant::now();
        self.flush_pending_pointer_events(now);
        self.input.last_implicit_grab_serial = Some(serial);
        self.input.sent_pressed_keys.insert(event.raw_code);
        if args::get_log_priv_data() {
            Span::current().record("event", field::debug(&event));
        }
        self.serializer
            .writer()
            .send(SendType::Object(Event::KeyboardEvent(KeyboardEvent::Key(
                KeyInner {
                    serial,
                    time: event.time,
                    raw_code: event.raw_code,
                    state: KeyState::Pressed,
                },
            ))));
    }

    // INTENTIONALLY NOT LOGGING KEY EVENTS
    #[instrument(
        skip(self, _conn, _qh, _keyboard, serial, event),
        fields(event = "<redacted>"),
        level = "debug"
    )]
    fn repeat_key(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _keyboard: &WlKeyboard,
        serial: u32,
        event: KeyEvent,
    ) {
        if self.input.ungrab_chord.on_key_repeat(event.raw_code) {
            return;
        }
        let now = Instant::now();
        if self.is_input_suppressed(BootTime::now()) || self.is_keyboard_focus_detached() {
            return;
        }
        self.flush_pending_pointer_events(now);
        if args::get_log_priv_data() {
            Span::current().record("event", field::debug(&event));
        }
        self.serializer
            .writer()
            .send(SendType::Object(Event::KeyboardEvent(KeyboardEvent::Key(
                KeyInner {
                    serial,
                    time: event.time,
                    raw_code: event.raw_code,
                    state: KeyState::Repeated,
                },
            ))));
    }

    // INTENTIONALLY NOT LOGGING KEY EVENTS
    #[instrument(
        skip(self, _conn, _qh, _keyboard, event),
        fields(event = "<redacted>"),
        level = "debug"
    )]
    fn release_key(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _keyboard: &WlKeyboard,
        serial: u32,
        event: KeyEvent,
    ) {
        let now = BootTime::now();
        let now_ns = u64::try_from(now.as_duration().as_nanos()).unwrap_or(u64::MAX);
        if self
            .input
            .ungrab_chord
            .on_key_release(now_ns, event.raw_code)
        {
            return;
        }
        let was_sent = self.input.sent_pressed_keys.remove(&event.raw_code);
        if self.transport_closed || self.is_keyboard_focus_detached() {
            return;
        }
        let now = Instant::now();
        let suppressed = self.is_input_suppressed(BootTime::now());
        if suppressed && !was_sent {
            return;
        }
        if !suppressed {
            self.flush_pending_pointer_events(now);
        }
        if args::get_log_priv_data() {
            Span::current().record("event", field::debug(&event));
        }
        self.serializer
            .writer()
            .send(SendType::Object(Event::KeyboardEvent(KeyboardEvent::Key(
                KeyInner {
                    serial,
                    time: event.time,
                    raw_code: event.raw_code,
                    state: KeyState::Released,
                },
            ))));
    }

    #[instrument(skip(self, _conn, _qh, keyboard), level = "debug")]
    fn update_repeat_info(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        keyboard: &WlKeyboard,
        info: RepeatInfo,
    ) {
        let repeat_info = if keyboard.version() >= 10 && matches!(info, RepeatInfo::Disable) {
            SerRepeatInfo::CompositorSide
        } else {
            SerRepeatInfo::from_sctk(info)
        };
        self.input.last_repeat_info = Some(repeat_info);
        if self.transport_closed {
            return;
        }
        self.serializer
            .writer()
            .send(SendType::Object(Event::KeyboardEvent(
                KeyboardEvent::RepeatInfo(repeat_info),
            )));
    }

    #[instrument(skip(self, _conn, _qh, _keyboard, keymap), level = "debug")]
    fn update_keymap(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _keyboard: &WlKeyboard,
        keymap: Keymap<'_>,
    ) {
        let keymap_str = keymap.as_string();
        self.input.last_keymap = Some(keymap_str.clone());
        if self.transport_closed {
            return;
        }
        self.serializer
            .writer()
            .send(SendType::Object(Event::KeyboardEvent(
                KeyboardEvent::Keymap(keymap_str),
            )));
    }

    #[instrument(skip(self, _conn, _qh, _keyboard, modifiers), level = "debug")]
    fn update_modifiers(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _keyboard: &WlKeyboard,
        serial: u32,
        modifiers: Modifiers,
        raw_modifiers: RawModifiers,
        variant: u32,
    ) {
        if self.is_session_locked() {
            return;
        }
        self.input.current_modifiers = modifiers;
        let raw_modifiers = SerRawModifiers::from_sctk(raw_modifiers);
        self.input.last_modifiers = Some((serial, raw_modifiers, variant));
        if self.transport_closed || self.is_keyboard_focus_detached() {
            return;
        }
        self.serializer
            .writer()
            .send(SendType::Object(Event::KeyboardEvent(
                KeyboardEvent::Modifiers {
                    serial,
                    raw_modifiers,
                    layout_index: variant,
                },
            )));
    }
}

impl PointerHandler for WprsClientState {
    #[instrument(skip(self, _conn, _qh, pointer), level = "debug")]
    fn pointer_frame(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        pointer: &WlPointer,
        events: &[PointerEvent],
    ) {
        let now = Instant::now();
        let suppressed = self.is_input_suppressed(BootTime::now());
        if suppressed {
            self.cancel_all_pointer_gestures();
            self.clear_pending_pointer_events();
        }
        let has_barrier_event = events.iter().any(|event| {
            matches!(
                event.kind,
                PointerEventKind::Enter { .. }
                    | PointerEventKind::Leave { .. }
                    | PointerEventKind::Press { .. }
                    | PointerEventKind::Release { .. }
            )
        });
        if has_barrier_event && !suppressed {
            self.flush_pending_pointer_events(now);
        }
        let has_enter = events
            .iter()
            .any(|event| matches!(event.kind, PointerEventKind::Enter { .. }));
        let mut focus_update: Option<Option<(ClientId, WlSurfaceId)>> = None;
        let mut serialized_events = Vec::with_capacity(events.len());
        let mut primary_target: Option<ClientSurface> = None;
        for event in events {
            let target = self
                .object_bimap
                .get_by_right(&event.surface.id())
                .map(|cs| (cs.client, cs.surface));
            let surface_detached = target.is_some_and(|(client_id, surface_id)| {
                self.is_surface_detached(client_id, surface_id)
            });
            let event_suppress = suppressed || surface_detached;
            match event.kind {
                PointerEventKind::Enter { serial } => {
                    self.input.host_pointer_focus = target.map(|(client, surface)| {
                        (
                            ClientSurface { client, surface },
                            event.position.into(),
                            serial,
                        )
                    });
                    focus_update = Some(if event_suppress { None } else { target });
                },
                PointerEventKind::Leave { .. } => {
                    self.input.host_pointer_focus = None;
                    focus_update = Some(None);
                },
                PointerEventKind::Motion { .. } => {
                    if let Some((client, surface)) = target
                        && let Some((focused, pos, _)) = &mut self.input.host_pointer_focus
                        && *focused == (ClientSurface { client, surface })
                    {
                        *pos = event.position.into();
                    }
                    if !event_suppress && target.is_some() {
                        focus_update = Some(target);
                    }
                },
                _ => {},
            }
            let Some((client_id, surface_id)) = target else {
                continue;
            };
            let target_cs = ClientSurface {
                client: client_id,
                surface: surface_id,
            };
            if primary_target.is_none() {
                primary_target = Some(target_cs);
            }

            let forward = match event.kind {
                PointerEventKind::Enter { serial } => {
                    self.input.last_enter_serial = Some(serial);
                    if !surface_detached {
                        if self.input.current_cursor_surface != Some(target_cs) {
                            let cached = self
                                .input
                                .last_cursor_by_surface
                                .get(&target_cs)
                                .copied()
                                .filter(|status| match status {
                                    CursorImageStatus::Surface { client_surface, .. } => self
                                        .remote_display
                                        .clients
                                        .get(&client_surface.client)
                                        .and_then(|c| c.surfaces.get(&client_surface.surface))
                                        .is_some_and(|s| s.has_committed_buffer),
                                    CursorImageStatus::Named(_) | CursorImageStatus::Hidden => true,
                                });
                            if let Some(status) = cached {
                                self.input.current_cursor_image = Some(CursorImage {
                                    serial: Some(serial),
                                    seq: self.input.last_cursor_seq,
                                    status,
                                });
                                self.input.current_cursor_surface = Some(target_cs);
                            } else if let Some(img) = self.input.current_cursor_image.as_mut()
                                && (self
                                    .input
                                    .current_cursor_surface
                                    .is_some_and(|owner| owner.client != target_cs.client)
                                    || match img.status {
                                        CursorImageStatus::Hidden => true,
                                        CursorImageStatus::Named(shape) => {
                                            is_resize_edge_cursor(shape)
                                        },
                                        CursorImageStatus::Surface { client_surface, .. } => {
                                            client_surface.client != target_cs.client
                                        },
                                    })
                            {
                                img.status = CursorImageStatus::Named(CursorShape::Default);
                                self.input.current_cursor_surface = Some(target_cs);
                            }
                        }
                        self.apply_current_cursor_image(Some(pointer))
                            .log_and_ignore(loc!());
                    }
                    !event_suppress
                },
                PointerEventKind::Leave { .. } => {
                    self.cancel_pointer_gestures_for_surface_id(surface_id);
                    if !self.selection.has_dnd_source() && !has_enter {
                        self.input.pressed_buttons.clear();
                    }
                    let had_sent_buttons = !self.input.sent_pressed_buttons.is_empty();
                    if !has_enter {
                        self.input.sent_pressed_buttons.clear();
                    }
                    !surface_detached && (!suppressed || had_sent_buttons)
                },
                PointerEventKind::Press { button, serial, .. } => {
                    self.input.pressed_buttons.insert(button);
                    if event_suppress {
                        false
                    } else {
                        self.input.last_implicit_grab_serial = Some(serial);
                        self.input.last_mouse_down_serial = Some(serial);
                        self.input.sent_pressed_buttons.insert(button);
                        true
                    }
                },
                PointerEventKind::Release { button, .. } => {
                    self.input.pressed_buttons.remove(&button);
                    // A host compositor accepting `start_drag` grabs the
                    // pointer and sends `wl_pointer.leave` instead of button
                    // release events. Seeing the final release while
                    // `dnd_source` is undropped means the host denied
                    // `start_drag` (e.g., button released in flight).
                    if !self.transport_closed
                        && self.input.pressed_buttons.is_empty()
                        && !self.input.touch.has_active_slots()
                        && let Some(source_id) = self.selection.take_undropped_dnd_source()
                    {
                        self.serializer.writer().send(SendType::Object(Event::Data(
                            DataEvent::SourceEvent(DataSourceEvent::DnDCancelled { source_id }),
                        )));
                    }
                    let was_sent = self.input.sent_pressed_buttons.remove(&button);
                    !surface_detached && (!suppressed || was_sent)
                },
                _ => !event_suppress,
            };
            if forward {
                serialized_events.push(wayland::PointerEvent::from_sctk_event(&surface_id, event));
            }
        }

        if !serialized_events.is_empty() {
            if suppressed {
                self.serializer
                    .writer()
                    .send(SendType::Object(Event::PointerFrame(serialized_events)));
            } else {
                let is_wan = self.uplink_congested
                    || self
                        .heartbeat
                        .last_measured_rtt()
                        .is_some_and(|rtt| rtt >= WAN_CONSTRAINED_MIN_RTT);
                let pointer_constrained = primary_target
                    .is_some_and(|cs| self.input.pointer_constraints.has_active_constraint(cs));
                let ctx = PointerCoalesceContext {
                    is_dragging: !self.input.pressed_buttons.is_empty(),
                    is_wan,
                    uplink_congested: self.uplink_congested,
                    pointer_constrained,
                };
                let out = self
                    .input
                    .pointer_coalescer
                    .push(serialized_events, ctx, now);
                for frame in out.send_now {
                    self.serializer
                        .writer()
                        .send(SendType::Object(Event::PointerFrame(frame)));
                }
                if let Some(deadline) = out.flush_at {
                    self.arm_pointer_flush_timer(deadline, now);
                }
            }
        }

        let pointer_id = pointer.id();
        let locked = self.is_session_locked();
        let transport_closed = self.transport_closed;
        let pointer_focus_detached = self
            .input
            .host_pointer_for_mut(&pointer_id)
            .and_then(|hp| hp.entered_surface())
            .is_some_and(|(client_id, surface_id)| self.is_surface_detached(client_id, surface_id));
        if let Some((pending_constraints, pending_relative)) =
            self.input.host_pointer_for_mut(&pointer_id).map(|hp| {
                let constraints = hp.take_pending_constraint_events();
                let relative =
                    hp.on_pointer_frame(focus_update, suppressed || pointer_focus_detached);
                (constraints, relative)
            })
            && !transport_closed
        {
            for constraint_event in pending_constraints {
                if !locked || matches!(constraint_event, PointerConstraintEvent::Inactive { .. }) {
                    self.send_pointer_constraint_event(constraint_event);
                }
            }
            for rel_event in pending_relative {
                self.send_pointer_relative_motion(rel_event);
            }
        }
    }
}

impl ShmHandler for WprsClientState {
    fn shm_state(&mut self) -> &mut Shm {
        &mut self.globals.shm_state
    }
}

impl DataDeviceHandler for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn enter(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        data_device: &WlDataDevice,
        x: f64,
        y: f64,
        wl_surface: &WlSurface,
    ) {
        if let Some((old_offer_id, _)) = self.selection.active_dnd_offer.take()
            && !self.transport_closed
        {
            self.serializer.writer().send(SendType::Object(Event::Data(
                DataEvent::DestinationEvent(DataDestinationEvent::DnDLeave {
                    offer_id: old_offer_id,
                }),
            )));
        }
        if self.selection.active_internal_dnd_surface.take().is_some() && !self.transport_closed {
            self.serializer.writer().send(SendType::Object(Event::Data(
                DataEvent::DestinationEvent(DataDestinationEvent::InternalDnDLeave),
            )));
        }
        // SCTK destroys any previous `drag_offer` when handling `Event::Enter`.
        self.selection.dropped_dnd_offers.clear();

        if self.transport_closed || self.is_session_locked() {
            return;
        }

        let data_device = self.input.data_device_for(data_device).unwrap().data();
        let Some(drag_offer) = data_device.drag_offer() else {
            let Some(&ClientSurface {
                client: client_id,
                surface: surface_id,
            }) = self.object_bimap.get_by_right(&wl_surface.id())
            else {
                return;
            };
            if self.is_surface_detached(client_id, surface_id) {
                return;
            }
            self.selection.active_internal_dnd_surface = Some(surface_id);
            self.serializer.writer().send(SendType::Object(Event::Data(
                DataEvent::DestinationEvent(DataDestinationEvent::InternalDnDEnter {
                    surface: surface_id,
                    loc: (x, y).into(),
                }),
            )));
            return;
        };
        debug!(
            "data offer entered x: {:.2} y: {:.2}",
            drag_offer.x, drag_offer.y
        );
        let (stripped_mimes, echo_source_id) = selection::extract_and_strip_dnd_echo_marker(
            drag_offer.with_mime_types(<[String]>::to_vec),
        );
        let mime_types = selection::sanitize_mime_types(stripped_mimes);
        let local_source_id =
            echo_source_id.filter(|&id| self.selection.active_dnd_source_id() == Some(id));
        let Some(&ClientSurface {
            client: client_id,
            surface: surface_id,
        }) = self.object_bimap.get_by_right(&drag_offer.surface.id())
        else {
            return;
        };
        if self.is_surface_detached(client_id, surface_id) {
            return;
        }
        let has_file_uri_mime = file_dnd::mime_list_has_file_dnd(&mime_types);
        let clamp = self.allow_file_dnd && has_file_uri_mime;
        let source_actions = if clamp {
            file_dnd::clamp_file_dnd_actions(drag_offer.source_actions.into())
        } else {
            drag_offer.source_actions.into()
        };
        let selected_action = if clamp {
            file_dnd::clamp_file_dnd_actions(drag_offer.selected_action.into())
        } else {
            drag_offer.selected_action.into()
        };
        let offer_id = self
            .selection
            .set_active_dnd_offer(drag_offer.clone(), has_file_uri_mime);
        self.serializer
            .writer()
            .send(SendType::Object(Event::Data(DataEvent::DestinationEvent(
                DataDestinationEvent::DnDEnter(DragEnter {
                    offer_id,
                    serial: drag_offer.serial,
                    surface: surface_id,
                    loc: (drag_offer.x, drag_offer.y).into(),
                    source_actions,
                    selected_action,
                    mime_types,
                    local_source_id,
                }),
            ))));
    }

    #[instrument(skip_all, level = "debug")]
    fn leave(&mut self, _conn: &Connection, _qh: &QueueHandle<Self>, _data_device: &WlDataDevice) {
        debug!("data offer left");
        if let Some((offer_id, _)) = self.selection.active_dnd_offer.take() {
            if !self.transport_closed {
                self.serializer.writer().send(SendType::Object(Event::Data(
                    DataEvent::DestinationEvent(DataDestinationEvent::DnDLeave { offer_id }),
                )));
            }
        } else if self.selection.active_internal_dnd_surface.take().is_some()
            && !self.transport_closed
        {
            self.serializer.writer().send(SendType::Object(Event::Data(
                DataEvent::DestinationEvent(DataDestinationEvent::InternalDnDLeave),
            )));
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn motion(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _data_device: &WlDataDevice,
        x: f64,
        y: f64,
    ) {
        if self.transport_closed || self.is_session_locked() {
            return;
        }
        let Some((offer_id, _)) = &self.selection.active_dnd_offer else {
            if self.selection.active_internal_dnd_surface.is_some() {
                self.serializer.writer().send(SendType::Object(Event::Data(
                    DataEvent::DestinationEvent(DataDestinationEvent::InternalDnDMotion {
                        loc: (x, y).into(),
                    }),
                )));
            }
            return;
        };
        debug!("data offer motion x: {:.2} y: {:.2}", x, y);
        self.serializer
            .writer()
            .send(SendType::Object(Event::Data(DataEvent::DestinationEvent(
                DataDestinationEvent::DnDMotion {
                    offer_id: *offer_id,
                    loc: (x, y).into(),
                },
            ))));
    }

    #[instrument(skip_all, level = "debug")]
    fn selection(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        data_device: &WlDataDevice,
    ) {
        let Some(seat_obj) = self
            .input
            .seat_objects
            .iter()
            .find(|seat| seat.data_device.inner() == data_device)
        else {
            return;
        };
        let active_dc = seat_obj
            .data_control_device
            .as_ref()
            .map(HostDataControlDevice::protocol);
        if selection::active_selection_backend(active_dc, SelectionKind::Clipboard)
            != HostSelectionBackend::DataDevice
        {
            return;
        }
        let offer = seat_obj.data_device.data().selection_offer().map(|offer| {
            let mime_types = offer.with_mime_types(<[String]>::to_vec);
            (HostSelectionOffer::Clipboard(offer), mime_types)
        });
        self.on_host_selection_offer(SelectionKind::Clipboard, offer);
    }

    #[instrument(skip_all, level = "debug")]
    fn drop_performed(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        data_device: &WlDataDevice,
    ) {
        let Some((offer_id, mut tracked)) = self.selection.active_dnd_offer.take() else {
            if self.selection.active_internal_dnd_surface.take().is_some() && !self.transport_closed
            {
                let event = if self.is_session_locked() {
                    DataDestinationEvent::InternalDnDLeave
                } else {
                    DataDestinationEvent::InternalDnDDrop
                };
                self.serializer.writer().send(SendType::Object(Event::Data(
                    DataEvent::DestinationEvent(event),
                )));
            }
            return;
        };
        if self.transport_closed || self.is_session_locked() {
            if !self.transport_closed {
                self.serializer.writer().send(SendType::Object(Event::Data(
                    DataEvent::DestinationEvent(DataDestinationEvent::DnDLeave { offer_id }),
                )));
            }
            return;
        }
        if let Some(updated) = self
            .input
            .data_device_for(data_device)
            .and_then(|device| device.data().drag_offer())
        {
            tracked.offer = updated;
        } else {
            tracked.offer.dropped = true;
        }
        self.selection.dropped_dnd_offers.insert(offer_id, tracked);
        self.serializer
            .writer()
            .send(SendType::Object(Event::Data(DataEvent::DestinationEvent(
                DataDestinationEvent::DnDDrop { offer_id },
            ))));
    }
}

impl DataOfferHandler for WprsClientState {
    #[instrument(skip(self, _conn, _qh, offer), level = "debug")]
    fn source_actions(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        offer: &mut DragOffer,
        actions: DndAction,
    ) {
        if self.transport_closed || self.is_session_locked() {
            return;
        }
        if let Some((offer_id, has_file_uri_mime)) = self.selection.dnd_offer_meta_for(offer) {
            let actions = if self.allow_file_dnd && has_file_uri_mime {
                file_dnd::clamp_file_dnd_actions(actions.into())
            } else {
                actions.into()
            };
            self.serializer.writer().send(SendType::Object(Event::Data(
                DataEvent::DestinationEvent(DataDestinationEvent::DnDSourceActions {
                    offer_id,
                    actions,
                }),
            )));
        }
    }

    #[instrument(skip(self, _conn, _qh, offer), level = "debug")]
    fn selected_action(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        offer: &mut DragOffer,
        actions: DndAction,
    ) {
        if self.transport_closed || self.is_session_locked() {
            return;
        }
        if let Some((offer_id, has_file_uri_mime)) = self.selection.dnd_offer_meta_for(offer) {
            let action = if self.allow_file_dnd && has_file_uri_mime {
                file_dnd::clamp_file_dnd_actions(actions.into())
            } else {
                actions.into()
            };
            self.serializer.writer().send(SendType::Object(Event::Data(
                DataEvent::DestinationEvent(DataDestinationEvent::DnDActionSelected {
                    offer_id,
                    action,
                }),
            )));
        }
    }
}

impl DataSourceHandler for WprsClientState {
    #[instrument(skip(self, _conn, _qh), level = "debug")]
    fn accept_mime(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        source: &WlDataSource,
        mime: Option<String>,
    ) {
        if self.transport_closed || self.is_session_locked() {
            return;
        }
        if let Some(source_id) = self.selection.dnd_source_id_for(source) {
            self.serializer
                .writer()
                .send(SendType::Object(Event::Data(DataEvent::SourceEvent(
                    DataSourceEvent::DnDMimeTypeAcceptedByDestination {
                        source_id,
                        mime_type: mime,
                    },
                ))));
        }
    }

    #[instrument(skip(self, _conn, _qh, write_pipe), level = "debug")]
    fn send_request(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        source: &WlDataSource,
        mime: String,
        write_pipe: WritePipe,
    ) {
        if self.transport_closed || self.is_session_locked() {
            return;
        }
        let Some(meta) = self.selection.dnd_source_meta_for(source) else {
            if !self.on_host_source_send_request(
                SelectionKind::Clipboard,
                mime,
                OwnedFd::from(write_pipe),
                |h| h.matches_data_source(source),
            ) {
                debug!("Ignoring send_request for inactive data source.");
            }
            return;
        };
        if self.allow_file_dnd && file_dnd::is_file_dnd_mime(&mime) && !meta.dropped {
            debug!(
                source_id = meta.source_id,
                %mime,
                "Rejecting pre-drop hover peek of file-URI MIME on host drag source."
            );
            return;
        }
        let transfer_id = self.selection.coordinator.allocate_transfer_id();
        if self
            .pipe_pump
            .start_write(transfer_id, OwnedFd::from(write_pipe))
        {
            self.serializer
                .writer()
                .send(SendType::Object(Event::Data(DataEvent::SourceEvent(
                    DataSourceEvent::DnDSendRequested {
                        source_id: meta.source_id,
                        mime_type: mime,
                        transfer_id,
                    },
                ))));
        }
    }

    #[instrument(skip(self, _conn, _qh), level = "debug")]
    fn cancelled(&mut self, _conn: &Connection, _qh: &QueueHandle<Self>, source: &WlDataSource) {
        if self
            .on_host_source_cancelled(SelectionKind::Clipboard, |h| h.matches_data_source(source))
        {
            // Dropping `CopyPasteSource` destroys the underlying `WlDataSource`.
        } else if let Some(source_id) = self.selection.take_dnd_source_matching(source) {
            self.input.pressed_buttons.clear();
            self.serializer
                .writer()
                .send(SendType::Object(Event::Data(DataEvent::SourceEvent(
                    DataSourceEvent::DnDCancelled { source_id },
                ))));
        } else {
            debug!("Ignoring cancellation for inactive data source.");
            if source.is_alive() {
                source.destroy();
            }
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn dnd_dropped(&mut self, _conn: &Connection, _qh: &QueueHandle<Self>, source: &WlDataSource) {
        if let Some(source_id) = self.selection.mark_dnd_source_dropped(source) {
            self.input.pressed_buttons.clear();
            self.serializer
                .writer()
                .send(SendType::Object(Event::Data(DataEvent::SourceEvent(
                    DataSourceEvent::DnDDropPerformed { source_id },
                ))));
        }
    }

    #[instrument(skip_all, level = "debug")]
    fn dnd_finished(&mut self, _conn: &Connection, _qh: &QueueHandle<Self>, source: &WlDataSource) {
        if let Some(source_id) = self.selection.take_dnd_source_matching(source) {
            self.input.pressed_buttons.clear();
            self.serializer
                .writer()
                .send(SendType::Object(Event::Data(DataEvent::SourceEvent(
                    DataSourceEvent::DnDFinished { source_id },
                ))));
        }
    }

    #[instrument(skip(self, _conn, _qh, source), level = "debug")]
    fn action(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        source: &WlDataSource,
        action: DndAction,
    ) {
        if let Some(meta) = self.selection.dnd_source_meta_for(source) {
            let action = if self.allow_file_dnd && meta.has_file_uri_mime {
                file_dnd::clamp_file_dnd_actions(action.into())
            } else {
                action.into()
            };
            self.serializer
                .writer()
                .send(SendType::Object(Event::Data(DataEvent::SourceEvent(
                    DataSourceEvent::DnDActionSelected {
                        source_id: meta.source_id,
                        action,
                    },
                ))));
        }
    }
}

impl PrimarySelectionDeviceHandler for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn selection(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        primary_selection_device: &ZwpPrimarySelectionDeviceV1,
    ) {
        if self.globals.primary_selection_manager_state.is_none() {
            return;
        }
        let Some(seat_obj) = self.input.seat_objects.iter().find(|seat| {
            seat.primary_selection_device
                .as_ref()
                .is_some_and(|device| device.inner() == primary_selection_device)
        }) else {
            return;
        };
        let active_dc = seat_obj
            .data_control_device
            .as_ref()
            .map(HostDataControlDevice::protocol);
        if selection::active_selection_backend(active_dc, SelectionKind::Primary)
            != HostSelectionBackend::DataDevice
        {
            return;
        }
        let offer = seat_obj
            .primary_selection_device
            .as_ref()
            .and_then(|device| device.data().selection_offer())
            .map(|offer| {
                let mime_types = offer.with_mime_types(<[String]>::to_vec);
                (HostSelectionOffer::Primary(offer), mime_types)
            });
        self.on_host_selection_offer(SelectionKind::Primary, offer);
    }
}

impl PrimarySelectionSourceHandler for WprsClientState {
    #[instrument(skip(self, _conn, _qh, write_pipe), level = "debug")]
    fn send_request(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        source: &ZwpPrimarySelectionSourceV1,
        mime: String,
        write_pipe: WritePipe,
    ) {
        if !self.on_host_source_send_request(
            SelectionKind::Primary,
            mime,
            OwnedFd::from(write_pipe),
            |h| h.matches_primary_source(source),
        ) {
            debug!("Ignoring send_request for inactive primary selection source.");
        }
    }

    #[instrument(skip(self, _conn, _qh, source), level = "debug")]
    fn cancelled(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        source: &ZwpPrimarySelectionSourceV1,
    ) {
        if !self
            .on_host_source_cancelled(SelectionKind::Primary, |h| h.matches_primary_source(source))
            && source.is_alive()
        {
            source.destroy();
        }
    }
}

smithay_client_toolkit::delegate_dispatch2!(WprsClientState);
smithay_client_toolkit::delegate_registry!(WprsClientState);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: WpViewporter);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: WpAlphaModifierV1);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: WpAlphaModifierSurfaceV1);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: WpTearingControlManagerV1);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: WpTearingControlV1);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: WpFifoManagerV1);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: WpFifoV1);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: WpCommitTimingManagerV1);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: WpCommitTimerV1);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: ExtBackgroundEffectSurfaceV1);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: WpColorRepresentationSurfaceV1);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: WpColorManagementSurfaceV1);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: WpImageDescriptionCreatorParamsV1);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: WpContentTypeManagerV1);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: WpContentTypeV1);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: WpFractionalScaleManagerV1);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: WpSinglePixelBufferManagerV1);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: ZwpPointerGesturesV1);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: ZwpRelativePointerManagerV1);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: ZwpPointerConstraintsV1);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: WpPointerWarpV1);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: ZwpTextInputManagerV3);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: ZwpIdleInhibitManagerV1);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: ZwpIdleInhibitorV1);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: ExtIdleNotifierV1);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: ZwpKeyboardShortcutsInhibitManagerV1);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: ZwpTabletManagerV2);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: XdgToplevelIconV1);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: XdgToplevelTagManagerV1);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: XdgToplevelDragManagerV1);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: XdgToplevelDragV1);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: XdgDialogV1);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: XdgSessionManagerV1);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: XxSessionManagerV1);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: XdgActivationV1);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: XdgSystemBellV1);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: ExtDataControlManagerV1);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: ZwlrDataControlManagerV1);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: WpLinuxDrmSyncobjManagerV1);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: WpLinuxDrmSyncobjSurfaceV1);
smithay_client_toolkit::reexports::client::delegate_noop!(WprsClientState: WpLinuxDrmSyncobjTimelineV1);

impl DmabufHandler for WprsClientState {
    fn dmabuf_state(&mut self) -> &mut DmabufState {
        &mut self.globals.dmabuf_state
    }

    #[instrument(skip_all, level = "debug")]
    fn dmabuf_feedback(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        proxy: &ZwpLinuxDmabufFeedbackV1,
        feedback: DmabufFeedback,
    ) {
        if self
            .globals
            .dmabuf_default_feedback
            .as_ref()
            .is_some_and(|fb| fb.proxy() == proxy)
        {
            let supports_explicit_sync = self.globals.syncobj_manager.is_some();
            let caps = host_caps_from_dmabuf_feedback(&feedback, supports_explicit_sync);
            self.update_host_dmabuf_caps(caps);
            return;
        }
        if let Some(&target) = self.dmabuf_surface_feedback_map.get(&proxy.id()) {
            let surface_fb = surface_feedback_from_dmabuf_feedback(target.surface, &feedback);
            self.update_host_surface_dmabuf_feedback(target, surface_fb);
        }
    }

    fn created(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _params: &ZwpLinuxBufferParamsV1,
        buffer: WlBuffer,
    ) {
        // `wprsc` creates local-passthrough buffers via `create_immed` with
        // custom lock-free `LocalDmabufBufferData`; destroy any unexpected
        // SCTK-created buffer so it never leaks.
        buffer.destroy();
    }

    fn failed(
        &mut self,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
        _params: &ZwpLinuxBufferParamsV1,
    ) {
        warn!("Host compositor rejected zwp_linux_buffer_params_v1 dmabuf import.");
    }

    fn released(&mut self, _conn: &Connection, _qh: &QueueHandle<Self>, _buffer: &WlBuffer) {}
}

#[cfg(target_os = "linux")]
impl Dispatch<ZwpLinuxDmabufV1, HostDmabufParamsFactoryData> for WprsClientState {
    fn event(
        _state: &mut Self,
        _proxy: &ZwpLinuxDmabufV1,
        _event: zwp_linux_dmabuf_v1::Event,
        _data: &HostDmabufParamsFactoryData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        // Format/modifier discovery is handled by `DmabufState` / `DmabufHandler`.
    }
}

#[cfg(target_os = "linux")]
impl Dispatch<ZwpLinuxBufferParamsV1, HostDmabufParamsData> for WprsClientState {
    fn event(
        state: &mut Self,
        _proxy: &ZwpLinuxBufferParamsV1,
        event: zwp_linux_buffer_params_v1::Event,
        data: &HostDmabufParamsData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if matches!(event, zwp_linux_buffer_params_v1::Event::Failed) {
            match *data {
                HostDmabufParamsData::Local { local_buf_id } => {
                    warn!(
                        local_buf_id,
                        "Host compositor reported zwp_linux_buffer_params_v1.failed for local dmabuf import.",
                    );
                    state.local_dmabuf.destroy_buffer(local_buf_id);
                },
                #[cfg(all(target_os = "linux", feature = "vulkan"))]
                HostDmabufParamsData::HwVideo => {
                    warn!(
                        "Host compositor reported zwp_linux_buffer_params_v1.failed for hardware-decoded NV12 dmabuf import.",
                    );
                },
            }
        }
    }
}

impl Dispatch<WlCallback, DmabufV3SyncData> for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        _proxy: &WlCallback,
        event: wl_callback::Event,
        _data: &DmabufV3SyncData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if !matches!(event, wl_callback::Event::Done { .. }) {
            return;
        }
        let supports_explicit_sync = state.globals.syncobj_manager.is_some();
        let caps = host_caps_from_v3_modifiers(
            state.globals.dmabuf_state.modifiers(),
            supports_explicit_sync,
        );
        if !caps.formats.is_empty() {
            state.update_host_dmabuf_caps(caps);
        }
    }
}

impl ProvidesRegistryState for WprsClientState {
    fn registry(&mut self) -> &mut RegistryState {
        &mut self.globals.registry_state
    }
    registry_handlers![
        OutputState,
        SeatState,
        HostAlphaModifierManager,
        HostTearingControlManager,
        HostPresentation,
        HostFifoManager,
        HostCommitTimingManager,
        HostBackgroundEffectManager,
        HostColorManagementManager,
        HostColorRepresentationManager,
        HostSyncobjManager,
        HostPointerGesturesManager,
        HostRelativePointerManager,
        HostPointerConstraintsManager,
        HostPointerWarpManager,
        HostTextInputManager,
        HostIdleInhibitManager,
        HostIdleNotifier,
        HostKeyboardShortcutsInhibitManager,
        HostSystemBell,
        HostTabletManager,
        HostToplevelTagManager,
        HostXdgSessionManager,
        HostXdgToplevelDragManager,
        HostXdgWmDialog,
    ];
}

pub(crate) struct SubCompositorData;

impl Dispatch<WlSubcompositor, SubCompositorData> for WprsClientState {
    fn event(
        _state: &mut Self,
        _subcompositor: &WlSubcompositor,
        _event: WlSubcompositorEvent,
        _data: &SubCompositorData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        dbg!("SUBCOMPOSITOR DISPATCH");
    }
}

pub(crate) struct SubSurfaceData;

impl Dispatch<WlSubsurface, SubSurfaceData> for WprsClientState {
    fn event(
        _state: &mut Self,
        _subsurface: &WlSubsurface,
        _event: WlSubsurfaceEvent,
        _data: &SubSurfaceData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        dbg!("SUBSURFACE DISPATCH");
    }
}

impl Dispatch<WpViewport, ()> for WprsClientState {
    fn event(
        _state: &mut Self,
        _viewport: &WpViewport,
        _event: wp_viewport::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        unreachable!("There are no wp_viewport events")
    }
}

impl Dispatch<WlBuffer, SinglePixelBufferData> for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn event(
        _state: &mut Self,
        proxy: &WlBuffer,
        event: wl_buffer::Event,
        data: &SinglePixelBufferData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if matches!(event, wl_buffer::Event::Release) {
            data.on_release(|| proxy.destroy());
        }
    }
}

pub(crate) struct FractionalScaleData {
    pub(crate) client_id: ClientId,
    pub(crate) surface_id: WlSurfaceId,
}

impl Dispatch<WpFractionalScaleV1, FractionalScaleData> for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        proxy: &WpFractionalScaleV1,
        event: wp_fractional_scale_v1::Event,
        data: &FractionalScaleData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let wp_fractional_scale_v1::Event::PreferredScale { scale } = event else {
            return;
        };
        if scale == 0 {
            warn!(
                surface = data.surface_id.0,
                "Ignoring invalid zero preferred fractional scale from host compositor."
            );
            return;
        }
        let is_detached = state.is_surface_detached(data.client_id, data.surface_id);
        let Some(client) = state.remote_display.clients.get_mut(&data.client_id) else {
            return;
        };
        let Some(remote_surface) = client.surfaces.get_mut(&data.surface_id) else {
            return;
        };
        if remote_surface.fractional_scale_obj.as_ref() != Some(proxy) {
            return;
        }
        if let Some(scale120) = remote_surface
            .fractional_scale_tracker
            .on_preferred_scale(scale)
            && !is_detached
        {
            state
                .serializer
                .writer()
                .send(SendType::Object(Event::Surface(SurfaceEvent {
                    surface_id: data.surface_id,
                    payload: PreferredFractionalScale(scale120),
                })));
        }
    }
}

impl Dispatch<XdgToplevelIconManagerV1, ()> for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        proxy: &XdgToplevelIconManagerV1,
        event: xdg_toplevel_icon_manager_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let Some(manager) = state.globals.toplevel_icon_manager.as_mut() else {
            return;
        };
        if manager.manager() != proxy {
            return;
        }
        match event {
            xdg_toplevel_icon_manager_v1::Event::IconSize { size } => {
                manager.on_icon_size(size);
            },
            xdg_toplevel_icon_manager_v1::Event::Done => {
                let sizes = manager.on_done();
                state
                    .serializer
                    .writer()
                    .send(SendType::Object(Event::ToplevelIconSizes(sizes)));
            },
            _ => {},
        }
    }
}

impl Dispatch<WlBuffer, IconShmBufferData> for WprsClientState {
    fn event(
        _state: &mut Self,
        _proxy: &WlBuffer,
        _event: wl_buffer::Event,
        _data: &IconShmBufferData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<XdgActivationTokenV1, ActivationTokenData> for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        proxy: &XdgActivationTokenV1,
        event: xdg_activation_token_v1::Event,
        data: &ActivationTokenData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let xdg_activation_token_v1::Event::Done { token } = event else {
            return;
        };
        let Some(activation) = state.globals.xdg_activation.as_mut() else {
            return;
        };
        if !activation.complete_token(data.request_id, proxy) {
            return;
        }
        let token = if state.is_session_locked() {
            None
        } else {
            let sanitized = sanitize_activation_token(token);
            if sanitized.is_none() {
                warn!(
                    request_id = data.request_id,
                    limit = MAX_ACTIVATION_TOKEN_LEN,
                    "Host xdg_activation_token_v1 returned empty, oversized, or invalid token.",
                );
            }
            sanitized
        };
        state
            .serializer
            .writer()
            .send(SendType::Object(Event::ActivationTokenDone {
                request_id: data.request_id,
                token,
            }));
    }
}

impl Dispatch<WlCallback, InitialOutputSyncData> for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        _proxy: &WlCallback,
        event: wl_callback::Event,
        _data: &InitialOutputSyncData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if !matches!(event, wl_callback::Event::Done { .. }) {
            return;
        }
        if !state.transport_closed && !state.initial_output_sync_sent {
            state.initial_output_sync_sent = true;
            state.send_host_protocol_caps_if_changed();
            state
                .serializer
                .writer()
                .send(SendType::Object(Event::Output(Box::new(
                    OutputEvent::SyncComplete,
                ))));
        }
    }
}

impl Dispatch<ExtBackgroundEffectManagerV1, ()> for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        proxy: &ExtBackgroundEffectManagerV1,
        event: ext_background_effect_manager_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let ext_background_effect_manager_v1::Event::Capabilities { flags } = event else {
            return;
        };
        let raw_bits = match flags {
            WEnum::Value(value) => value.bits(),
            WEnum::Unknown(raw) => raw,
        };
        state.on_background_effect_capabilities(proxy, raw_bits);
    }
}

impl Dispatch<WpColorRepresentationManagerV1, ()> for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        proxy: &WpColorRepresentationManagerV1,
        event: wp_color_representation_manager_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            wp_color_representation_manager_v1::Event::SupportedCoefficientsAndRanges {
                coefficients,
                range,
            } => {
                state.on_color_representation_supported(proxy, coefficients, range);
            },
            wp_color_representation_manager_v1::Event::Done => {
                state.on_color_representation_done(proxy);
            },
            _ => {},
        }
    }
}

impl Dispatch<WpColorManagerV1, ()> for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        proxy: &WpColorManagerV1,
        event: wp_color_manager_v1::Event,
        _data: &(),
        _conn: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        match event {
            wp_color_manager_v1::Event::SupportedIntent { render_intent } => {
                state.on_color_management_supported_intent(proxy, render_intent);
            },
            wp_color_manager_v1::Event::SupportedFeature { feature } => {
                state.on_color_management_supported_feature(proxy, feature);
            },
            wp_color_manager_v1::Event::SupportedTfNamed { tf } => {
                state.on_color_management_supported_tf(proxy, tf);
            },
            wp_color_manager_v1::Event::SupportedPrimariesNamed { primaries } => {
                state.on_color_management_supported_primaries(proxy, primaries);
            },
            wp_color_manager_v1::Event::Done => {
                state.on_color_management_done(proxy, qh);
            },
            _ => {},
        }
    }
}

impl Dispatch<WpColorManagementOutputV1, u32> for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        _proxy: &WpColorManagementOutputV1,
        event: wp_color_management_output_v1::Event,
        &output_id: &u32,
        _conn: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        if matches!(
            event,
            wp_color_management_output_v1::Event::ImageDescriptionChanged
        ) {
            state.on_color_management_output_changed(output_id, qh);
        }
    }
}

impl Dispatch<WpImageDescriptionV1, HostImageDescriptionTarget> for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        proxy: &WpImageDescriptionV1,
        event: wp_image_description_v1::Event,
        &target: &HostImageDescriptionTarget,
        _conn: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        match event {
            wp_image_description_v1::Event::Ready { .. }
            | wp_image_description_v1::Event::Ready2 { .. } => {
                state.on_host_image_description_ready(proxy, target, qh);
            },
            wp_image_description_v1::Event::Failed { cause, msg } => {
                let cause_u32 = match cause {
                    WEnum::Value(c) => c as u32,
                    WEnum::Unknown(v) => v,
                };
                state.on_host_image_description_failed(proxy, target, cause_u32, msg);
            },
            _ => {},
        }
    }
}

impl Dispatch<WpImageDescriptionInfoV1, HostImageDescriptionInfoData> for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        _proxy: &WpImageDescriptionInfoV1,
        event: wp_image_description_info_v1::Event,
        data: &HostImageDescriptionInfoData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        state.on_host_image_description_info_event(data, event);
    }
}

impl Dispatch<XdgSessionV1, ()> for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        proxy: &XdgSessionV1,
        event: xdg_session_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let proxy_ref = HostSessionProxyRef::Xdg(proxy);
        match event {
            xdg_session_v1::Event::Created { session_id } => {
                state.on_host_session_created(proxy_ref, session_id);
            },
            xdg_session_v1::Event::Restored => {
                state.on_host_session_restored(proxy_ref);
            },
            xdg_session_v1::Event::Replaced => {
                state.on_host_session_replaced(proxy_ref);
            },
        }
    }
}

impl Dispatch<XdgToplevelSessionV1, HostXdgToplevelSessionData> for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        proxy: &XdgToplevelSessionV1,
        event: xdg_toplevel_session_v1::Event,
        data: &HostXdgToplevelSessionData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if matches!(event, xdg_toplevel_session_v1::Event::Restored) {
            state.on_host_toplevel_session_restored(HostToplevelSessionProxyRef::Xdg(proxy), *data);
        }
    }
}

impl Dispatch<XxSessionV1, ()> for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        proxy: &XxSessionV1,
        event: xx_session_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let proxy_ref = HostSessionProxyRef::Xx(proxy);
        match event {
            xx_session_v1::Event::Created { id } => {
                state.on_host_session_created(proxy_ref, id);
            },
            xx_session_v1::Event::Restored => {
                state.on_host_session_restored(proxy_ref);
            },
            xx_session_v1::Event::Replaced => {
                state.on_host_session_replaced(proxy_ref);
            },
            _ => {},
        }
    }
}

impl Dispatch<ZxdgToplevelDecorationV1, HostToplevelDecorationData> for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        proxy: &ZxdgToplevelDecorationV1,
        event: zxdg_toplevel_decoration_v1::Event,
        data: &HostToplevelDecorationData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let zxdg_toplevel_decoration_v1::Event::Configure { mode } = event else {
            return;
        };
        let mode = match mode {
            WEnum::Value(zxdg_toplevel_decoration_v1::Mode::ClientSide) => DecorationMode::Client,
            WEnum::Value(zxdg_toplevel_decoration_v1::Mode::ServerSide) => DecorationMode::Server,
            _ => return,
        };
        if let Some(client) = state.remote_display.clients.get_mut(&data.0.client)
            && let Some(surface) = client.surfaces.get_mut(&data.0.surface)
            && let Some(Role::XdgToplevel(toplevel)) = &mut surface.role
        {
            toplevel.on_host_decoration_configure(proxy, mode);
        }
    }
}

impl Dispatch<XxToplevelSessionV1, HostXdgToplevelSessionData> for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        proxy: &XxToplevelSessionV1,
        event: xx_toplevel_session_v1::Event,
        data: &HostXdgToplevelSessionData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if matches!(event, xx_toplevel_session_v1::Event::Restored { .. }) {
            state.on_host_toplevel_session_restored(HostToplevelSessionProxyRef::Xx(proxy), *data);
        }
    }
}

impl Dispatch<WpPresentation, ()> for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        _proxy: &WpPresentation,
        event: wp_presentation::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let wp_presentation::Event::ClockId { clk_id } = event {
            state.on_host_presentation_clock_id(clk_id);
        }
    }
}

impl Dispatch<WpPresentationFeedback, HostPresentationFeedbackData> for WprsClientState {
    #[instrument(skip_all, level = "debug")]
    fn event(
        state: &mut Self,
        _proxy: &WpPresentationFeedback,
        event: wp_presentation_feedback::Event,
        data: &HostPresentationFeedbackData,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            wp_presentation_feedback::Event::SyncOutput { output } => {
                data.set_sync_output(output);
            },
            wp_presentation_feedback::Event::Presented {
                tv_sec_hi,
                tv_sec_lo,
                tv_nsec,
                refresh,
                seq_hi: _,
                seq_lo: _,
                flags,
            } => {
                let flags_raw = match flags {
                    WEnum::Value(value) => value.bits(),
                    WEnum::Unknown(raw) => raw,
                };
                state.on_host_presentation_presented(
                    data, tv_sec_hi, tv_sec_lo, tv_nsec, refresh, flags_raw,
                );
            },
            wp_presentation_feedback::Event::Discarded => {
                state.on_host_presentation_discarded(data);
            },
            _ => {},
        }
    }
}
