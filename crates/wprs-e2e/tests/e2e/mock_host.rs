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

//! Minimal in-process Smithay mock host compositor for `tests/e2e`.

use std::any::Any;
use std::collections::HashMap;
use std::collections::HashSet;
use std::mem;
use std::os::fd::AsFd;
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::time::Instant;

use nix::libc;
use nix::sys::stat;
use nix::sys::uio;
use nix::time::ClockId;
use nix::time::clock_gettime;
use smithay::backend::allocator::Buffer;
use smithay::backend::allocator::Format;
use smithay::backend::allocator::Fourcc;
use smithay::backend::allocator::Modifier;
use smithay::backend::allocator::dmabuf::Dmabuf;
use smithay::backend::input::Axis;
use smithay::backend::input::AxisSource;
use smithay::backend::input::ButtonState;
use smithay::backend::input::InputTime;
use smithay::backend::input::KeyState;
use smithay::input::Seat;
use smithay::input::SeatHandler;
use smithay::input::SeatState;
use smithay::input::dnd::DnDGrab;
use smithay::input::dnd::DndAction as SmithayDndAction;
use smithay::input::dnd::DndGrabHandler;
use smithay::input::dnd::DndTarget;
use smithay::input::dnd::GrabType as DndGrabType;
use smithay::input::dnd::Source as DndSource;
use smithay::input::dnd::SourceMetadata as DndSourceMetadata;
use smithay::input::keyboard::FilterResult;
use smithay::input::keyboard::Keycode;
use smithay::input::keyboard::XkbContext;
use smithay::input::pointer::AxisFrame;
use smithay::input::pointer::ButtonEvent;
use smithay::input::pointer::CursorIcon;
use smithay::input::pointer::CursorImageStatus;
use smithay::input::pointer::CursorImageSurfaceData;
use smithay::input::pointer::Focus;
use smithay::input::pointer::GrabStartData;
use smithay::input::pointer::MotionEvent;
use smithay::input::tablet::TabletSeatHandler;
use smithay::output::Mode as OutputMode;
use smithay::output::Output;
use smithay::output::PhysicalProperties;
use smithay::output::Scale as OutputScale;
use smithay::output::Subpixel;
use smithay::reexports::wayland_protocols::ext::data_control::v1::server::ext_data_control_device_v1;
use smithay::reexports::wayland_protocols::ext::data_control::v1::server::ext_data_control_device_v1::ExtDataControlDeviceV1;
use smithay::reexports::wayland_protocols::ext::data_control::v1::server::ext_data_control_manager_v1;
use smithay::reexports::wayland_protocols::ext::data_control::v1::server::ext_data_control_manager_v1::ExtDataControlManagerV1;
use smithay::reexports::wayland_protocols::ext::data_control::v1::server::ext_data_control_offer_v1;
use smithay::reexports::wayland_protocols::ext::data_control::v1::server::ext_data_control_offer_v1::ExtDataControlOfferV1;
use smithay::reexports::wayland_protocols::ext::data_control::v1::server::ext_data_control_source_v1;
use smithay::reexports::wayland_protocols::ext::data_control::v1::server::ext_data_control_source_v1::ExtDataControlSourceV1;
use smithay::reexports::wayland_protocols::ext::idle_notify::v1::server::ext_idle_notification_v1;
use smithay::reexports::wayland_protocols::ext::idle_notify::v1::server::ext_idle_notification_v1::ExtIdleNotificationV1;
use smithay::reexports::wayland_protocols::ext::idle_notify::v1::server::ext_idle_notifier_v1;
use smithay::reexports::wayland_protocols::ext::idle_notify::v1::server::ext_idle_notifier_v1::ExtIdleNotifierV1;
use smithay::reexports::wayland_protocols::wp::commit_timing::v1::server::wp_commit_timer_v1;
use smithay::reexports::wayland_protocols::wp::commit_timing::v1::server::wp_commit_timer_v1::WpCommitTimerV1;
use smithay::reexports::wayland_protocols::wp::commit_timing::v1::server::wp_commit_timing_manager_v1;
use smithay::reexports::wayland_protocols::wp::commit_timing::v1::server::wp_commit_timing_manager_v1::WpCommitTimingManagerV1;
use smithay::reexports::wayland_protocols::wp::fifo::v1::server::wp_fifo_manager_v1;
use smithay::reexports::wayland_protocols::wp::fifo::v1::server::wp_fifo_manager_v1::WpFifoManagerV1;
use smithay::reexports::wayland_protocols::wp::fifo::v1::server::wp_fifo_v1;
use smithay::reexports::wayland_protocols::wp::fifo::v1::server::wp_fifo_v1::WpFifoV1;
use smithay::reexports::wayland_protocols::wp::idle_inhibit::zv1::server::zwp_idle_inhibit_manager_v1;
use smithay::reexports::wayland_protocols::wp::idle_inhibit::zv1::server::zwp_idle_inhibit_manager_v1::ZwpIdleInhibitManagerV1;
use smithay::reexports::wayland_protocols::wp::idle_inhibit::zv1::server::zwp_idle_inhibitor_v1;
use smithay::reexports::wayland_protocols::wp::idle_inhibit::zv1::server::zwp_idle_inhibitor_v1::ZwpIdleInhibitorV1;
use smithay::reexports::wayland_protocols::wp::keyboard_shortcuts_inhibit::zv1::server::zwp_keyboard_shortcuts_inhibit_manager_v1;
use smithay::reexports::wayland_protocols::wp::keyboard_shortcuts_inhibit::zv1::server::zwp_keyboard_shortcuts_inhibit_manager_v1::ZwpKeyboardShortcutsInhibitManagerV1;
use smithay::reexports::wayland_protocols::wp::keyboard_shortcuts_inhibit::zv1::server::zwp_keyboard_shortcuts_inhibitor_v1;
use smithay::reexports::wayland_protocols::wp::keyboard_shortcuts_inhibit::zv1::server::zwp_keyboard_shortcuts_inhibitor_v1::ZwpKeyboardShortcutsInhibitorV1;
use smithay::reexports::wayland_protocols::wp::linux_dmabuf::zv1::server::zwp_linux_dmabuf_feedback_v1::TrancheFlags as HostDmabufTrancheFlags;
use smithay::reexports::wayland_protocols::wp::linux_drm_syncobj::v1::server::wp_linux_drm_syncobj_manager_v1;
use smithay::reexports::wayland_protocols::wp::linux_drm_syncobj::v1::server::wp_linux_drm_syncobj_manager_v1::WpLinuxDrmSyncobjManagerV1;
use smithay::reexports::wayland_protocols::wp::linux_drm_syncobj::v1::server::wp_linux_drm_syncobj_surface_v1;
use smithay::reexports::wayland_protocols::wp::linux_drm_syncobj::v1::server::wp_linux_drm_syncobj_surface_v1::WpLinuxDrmSyncobjSurfaceV1;
use smithay::reexports::wayland_protocols::wp::linux_drm_syncobj::v1::server::wp_linux_drm_syncobj_timeline_v1;
use smithay::reexports::wayland_protocols::wp::linux_drm_syncobj::v1::server::wp_linux_drm_syncobj_timeline_v1::WpLinuxDrmSyncobjTimelineV1;
use smithay::reexports::wayland_protocols::wp::pointer_constraints::zv1::server::zwp_confined_pointer_v1;
use smithay::reexports::wayland_protocols::wp::pointer_constraints::zv1::server::zwp_confined_pointer_v1::ZwpConfinedPointerV1;
use smithay::reexports::wayland_protocols::wp::pointer_constraints::zv1::server::zwp_locked_pointer_v1;
use smithay::reexports::wayland_protocols::wp::pointer_constraints::zv1::server::zwp_locked_pointer_v1::ZwpLockedPointerV1;
use smithay::reexports::wayland_protocols::wp::pointer_constraints::zv1::server::zwp_pointer_constraints_v1;
use smithay::reexports::wayland_protocols::wp::pointer_constraints::zv1::server::zwp_pointer_constraints_v1::ZwpPointerConstraintsV1;
use smithay::reexports::wayland_protocols::wp::pointer_gestures::zv1::server::zwp_pointer_gesture_hold_v1;
use smithay::reexports::wayland_protocols::wp::pointer_gestures::zv1::server::zwp_pointer_gesture_hold_v1::ZwpPointerGestureHoldV1;
use smithay::reexports::wayland_protocols::wp::pointer_gestures::zv1::server::zwp_pointer_gesture_pinch_v1;
use smithay::reexports::wayland_protocols::wp::pointer_gestures::zv1::server::zwp_pointer_gesture_pinch_v1::ZwpPointerGesturePinchV1;
use smithay::reexports::wayland_protocols::wp::pointer_gestures::zv1::server::zwp_pointer_gesture_swipe_v1;
use smithay::reexports::wayland_protocols::wp::pointer_gestures::zv1::server::zwp_pointer_gesture_swipe_v1::ZwpPointerGestureSwipeV1;
use smithay::reexports::wayland_protocols::wp::pointer_gestures::zv1::server::zwp_pointer_gestures_v1;
use smithay::reexports::wayland_protocols::wp::pointer_gestures::zv1::server::zwp_pointer_gestures_v1::ZwpPointerGesturesV1;
use smithay::reexports::wayland_protocols::wp::pointer_warp::v1::server::wp_pointer_warp_v1;
use smithay::reexports::wayland_protocols::wp::pointer_warp::v1::server::wp_pointer_warp_v1::WpPointerWarpV1;
use smithay::reexports::wayland_protocols::wp::presentation_time::server::wp_presentation;
use smithay::reexports::wayland_protocols::wp::presentation_time::server::wp_presentation::WpPresentation;
use smithay::reexports::wayland_protocols::wp::presentation_time::server::wp_presentation_feedback;
use smithay::reexports::wayland_protocols::wp::presentation_time::server::wp_presentation_feedback::WpPresentationFeedback;
use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_device_v1;
use smithay::reexports::wayland_protocols::wp::primary_selection::zv1::server::zwp_primary_selection_source_v1::ZwpPrimarySelectionSourceV1;
use smithay::reexports::wayland_protocols::wp::relative_pointer::zv1::server::zwp_relative_pointer_manager_v1;
use smithay::reexports::wayland_protocols::wp::relative_pointer::zv1::server::zwp_relative_pointer_manager_v1::ZwpRelativePointerManagerV1;
use smithay::reexports::wayland_protocols::wp::relative_pointer::zv1::server::zwp_relative_pointer_v1;
use smithay::reexports::wayland_protocols::wp::relative_pointer::zv1::server::zwp_relative_pointer_v1::ZwpRelativePointerV1;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_manager_v2;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_manager_v2::ZwpTabletManagerV2;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_dial_v2;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_dial_v2::ZwpTabletPadDialV2;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_group_v2;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_group_v2::ZwpTabletPadGroupV2;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_ring_v2;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_ring_v2::ZwpTabletPadRingV2;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_strip_v2;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_strip_v2::ZwpTabletPadStripV2;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_v2;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_pad_v2::ZwpTabletPadV2;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_seat_v2;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_seat_v2::ZwpTabletSeatV2;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_tool_v2;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_tool_v2::ZwpTabletToolV2;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_v2;
use smithay::reexports::wayland_protocols::wp::tablet::zv2::server::zwp_tablet_v2::ZwpTabletV2;
use smithay::reexports::wayland_protocols::wp::text_input::zv3::server::zwp_text_input_manager_v3;
use smithay::reexports::wayland_protocols::wp::text_input::zv3::server::zwp_text_input_manager_v3::ZwpTextInputManagerV3;
use smithay::reexports::wayland_protocols::wp::text_input::zv3::server::zwp_text_input_v3;
use smithay::reexports::wayland_protocols::wp::text_input::zv3::server::zwp_text_input_v3::ZwpTextInputV3;
use smithay::reexports::wayland_protocols::wp::viewporter::server::wp_viewport;
use smithay::reexports::wayland_protocols::wp::viewporter::server::wp_viewport::WpViewport;
use smithay::reexports::wayland_protocols::wp::viewporter::server::wp_viewporter;
use smithay::reexports::wayland_protocols::xdg::activation::v1::server::xdg_activation_token_v1;
use smithay::reexports::wayland_protocols::xdg::activation::v1::server::xdg_activation_token_v1::XdgActivationTokenV1;
use smithay::reexports::wayland_protocols::xdg::activation::v1::server::xdg_activation_v1;
use smithay::reexports::wayland_protocols::xdg::activation::v1::server::xdg_activation_v1::XdgActivationV1;
use smithay::reexports::wayland_protocols::xdg::decoration::zv1::server::zxdg_toplevel_decoration_v1::Mode as XdgDecorationMode;
use smithay::reexports::wayland_protocols::xdg::dialog::v1::server::xdg_dialog_v1;
use smithay::reexports::wayland_protocols::xdg::dialog::v1::server::xdg_dialog_v1::XdgDialogV1;
use smithay::reexports::wayland_protocols::xdg::dialog::v1::server::xdg_wm_dialog_v1;
use smithay::reexports::wayland_protocols::xdg::dialog::v1::server::xdg_wm_dialog_v1::XdgWmDialogV1;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_popup;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_popup::XdgPopup;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_positioner;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_positioner::XdgPositioner;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_surface;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_surface::XdgSurface;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_toplevel;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_toplevel::XdgToplevel;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_wm_base;
use smithay::reexports::wayland_protocols::xdg::shell::server::xdg_wm_base::XdgWmBase;
use smithay::reexports::wayland_protocols::xdg::system_bell::v1::server::xdg_system_bell_v1;
use smithay::reexports::wayland_protocols::xdg::system_bell::v1::server::xdg_system_bell_v1::XdgSystemBellV1;
use smithay::reexports::wayland_protocols::xdg::toplevel_drag::v1::server::xdg_toplevel_drag_manager_v1;
use smithay::reexports::wayland_protocols::xdg::toplevel_drag::v1::server::xdg_toplevel_drag_manager_v1::XdgToplevelDragManagerV1;
use smithay::reexports::wayland_protocols::xdg::toplevel_drag::v1::server::xdg_toplevel_drag_v1;
use smithay::reexports::wayland_protocols::xdg::toplevel_drag::v1::server::xdg_toplevel_drag_v1::XdgToplevelDragV1;
use smithay::reexports::wayland_protocols::xdg::toplevel_icon::v1::server::xdg_toplevel_icon_manager_v1;
use smithay::reexports::wayland_protocols::xdg::toplevel_icon::v1::server::xdg_toplevel_icon_manager_v1::XdgToplevelIconManagerV1;
use smithay::reexports::wayland_protocols::xdg::toplevel_icon::v1::server::xdg_toplevel_icon_v1;
use smithay::reexports::wayland_protocols::xdg::toplevel_icon::v1::server::xdg_toplevel_icon_v1::XdgToplevelIconV1;
use smithay::reexports::wayland_protocols::xdg::toplevel_tag::v1::server::xdg_toplevel_tag_manager_v1;
use smithay::reexports::wayland_protocols::xdg::toplevel_tag::v1::server::xdg_toplevel_tag_manager_v1::XdgToplevelTagManagerV1;
use smithay::reexports::wayland_protocols_wlr::data_control::v1::server::zwlr_data_control_device_v1;
use smithay::reexports::wayland_protocols_wlr::data_control::v1::server::zwlr_data_control_device_v1::ZwlrDataControlDeviceV1;
use smithay::reexports::wayland_protocols_wlr::data_control::v1::server::zwlr_data_control_manager_v1;
use smithay::reexports::wayland_protocols_wlr::data_control::v1::server::zwlr_data_control_manager_v1::ZwlrDataControlManagerV1;
use smithay::reexports::wayland_protocols_wlr::data_control::v1::server::zwlr_data_control_offer_v1;
use smithay::reexports::wayland_protocols_wlr::data_control::v1::server::zwlr_data_control_offer_v1::ZwlrDataControlOfferV1;
use smithay::reexports::wayland_protocols_wlr::data_control::v1::server::zwlr_data_control_source_v1;
use smithay::reexports::wayland_protocols_wlr::data_control::v1::server::zwlr_data_control_source_v1::ZwlrDataControlSourceV1;
use smithay::reexports::wayland_server::Client;
use smithay::reexports::wayland_server::DataInit;
use smithay::reexports::wayland_server::Dispatch;
use smithay::reexports::wayland_server::Display;
use smithay::reexports::wayland_server::DisplayHandle;
use smithay::reexports::wayland_server::GlobalDispatch;
use smithay::reexports::wayland_server::New;
use smithay::reexports::wayland_server::Resource;
use smithay::reexports::wayland_server::WEnum;
use smithay::reexports::wayland_server::backend::ClientData;
use smithay::reexports::wayland_server::backend::ClientId;
use smithay::reexports::wayland_server::backend::DisconnectReason;
use smithay::reexports::wayland_server::backend::GlobalId;
use smithay::reexports::wayland_server::backend::ObjectId;
use smithay::reexports::wayland_server::protocol::wl_buffer::WlBuffer;
use smithay::reexports::wayland_server::protocol::wl_callback::WlCallback;
use smithay::reexports::wayland_server::protocol::wl_data_device;
use smithay::reexports::wayland_server::protocol::wl_data_source::WlDataSource;
use smithay::reexports::wayland_server::protocol::wl_keyboard;
use smithay::reexports::wayland_server::protocol::wl_output::WlOutput;
use smithay::reexports::wayland_server::protocol::wl_seat::WlSeat;
use smithay::reexports::wayland_server::protocol::wl_shm;
use smithay::reexports::wayland_server::protocol::wl_subcompositor;
use smithay::reexports::wayland_server::protocol::wl_subsurface;
use smithay::reexports::wayland_server::protocol::wl_subsurface::WlSubsurface;
use smithay::reexports::wayland_server::protocol::wl_surface;
use smithay::reexports::wayland_server::protocol::wl_surface::WlSurface;
use smithay::utils::Buffer as BufferCoords;
use smithay::utils::IsAlive;
use smithay::utils::Logical;
use smithay::utils::Point;
use smithay::utils::Rectangle;
use smithay::utils::SERIAL_COUNTER;
use smithay::utils::Serial;
use smithay::utils::Size;
use smithay::utils::Transform;
use smithay::wayland::Dispatch2;
use smithay::wayland::GlobalDispatch2;
use smithay::wayland::alpha_modifier::AlphaModifierState;
use smithay::wayland::alpha_modifier::AlphaModifierSurfaceCachedState;
use smithay::wayland::background_effect::BackgroundEffectState;
use smithay::wayland::background_effect::BackgroundEffectSurfaceCachedState;
use smithay::wayland::background_effect::Capability as BackgroundEffectCapability;
use smithay::wayland::background_effect::ExtBackgroundEffectHandler;
use smithay::wayland::buffer::BufferHandler;
use smithay::wayland::compositor;
use smithay::wayland::compositor::BufferAssignment;
use smithay::wayland::compositor::CompositorClientState;
use smithay::wayland::compositor::CompositorHandler;
use smithay::wayland::compositor::CompositorState;
use smithay::wayland::compositor::Damage;
use smithay::wayland::compositor::SubsurfaceCachedState;
use smithay::wayland::compositor::SubsurfaceUserData;
use smithay::wayland::compositor::SurfaceAttributes;
use smithay::wayland::compositor::TraversalAction;
use smithay::wayland::content_type::ContentTypeState;
use smithay::wayland::content_type::ContentTypeSurfaceCachedState;
use smithay::wayland::cursor_shape::CursorShapeManagerState;
use smithay::wayland::dmabuf::DmabufFeedback;
use smithay::wayland::dmabuf::DmabufFeedbackBuilder;
use smithay::wayland::dmabuf::DmabufGlobal;
use smithay::wayland::dmabuf::DmabufHandler;
use smithay::wayland::dmabuf::DmabufState;
use smithay::wayland::dmabuf::ImportNotifier;
use smithay::wayland::dmabuf::SurfaceDmabufFeedbackState;
use smithay::wayland::dmabuf::get_dmabuf;
use smithay::wayland::fixes::FixesState;
use smithay::wayland::fractional_scale;
use smithay::wayland::fractional_scale::FractionalScaleHandler;
use smithay::wayland::fractional_scale::FractionalScaleManagerState;
use smithay::wayland::output::OutputHandler;
use smithay::wayland::output::OutputManagerState;
use smithay::wayland::pointer_constraints::PointerConstraintsHandler;
use smithay::wayland::selection::SelectionHandler;
use smithay::wayland::selection::SelectionSource;
use smithay::wayland::selection::SelectionTarget;
use smithay::wayland::selection::data_device;
use smithay::wayland::selection::data_device::DataDeviceHandler;
use smithay::wayland::selection::data_device::DataDeviceState;
use smithay::wayland::selection::data_device::WaylandDndGrabHandler;
use smithay::wayland::selection::primary_selection;
use smithay::wayland::selection::primary_selection::PrimarySelectionHandler;
use smithay::wayland::selection::primary_selection::PrimarySelectionState;
use smithay::wayland::shell::xdg::PopupCachedState;
use smithay::wayland::shell::xdg::PopupSurface;
use smithay::wayland::shell::xdg::PositionerState;
use smithay::wayland::shell::xdg::SurfaceCachedState;
use smithay::wayland::shell::xdg::ToplevelSurface;
use smithay::wayland::shell::xdg::XdgShellHandler;
use smithay::wayland::shell::xdg::XdgShellState;
use smithay::wayland::shell::xdg::XdgToplevelSurfaceData;
use smithay::wayland::shell::xdg::decoration::XdgDecorationHandler;
use smithay::wayland::shell::xdg::decoration::XdgDecorationState;
use smithay::wayland::shm::ShmHandler;
use smithay::wayland::shm::ShmState;
use smithay::wayland::single_pixel_buffer;
use smithay::wayland::single_pixel_buffer::SinglePixelBufferState;
use smithay::wayland::viewporter::ViewportCachedState;
use smithay::wayland::viewporter::ViewporterState;
use wprs_e2e::wayland_oracle::BufferKind;
use wprs_e2e::wayland_oracle::BufferSpec;
use wprs_e2e::wayland_oracle::PositionerSpec;
use wprs_e2e::wayland_oracle::SyncobjPoint;
use wprs_e2e::wayland_oracle::ViewportSourceFixed;
use wprs_e2e::wayland_oracle::WaylandHostError;
use wprs_e2e::wayland_oracle::WaylandHostOracle;
use wprsd::compositor_utils;
use wprs_protocol::serialization::geometry::Rectangle as WireRectangle;
use wprs_protocol::serialization::wayland::BufferFormat;
use wprs_protocol::serialization::wayland::ContentType;
use wprs_protocol::serialization::wayland::IdleNotifyKey;
use wprs_protocol::serialization::wayland::PointerConstraintKind;
use wprs_protocol::serialization::wayland::PointerConstraintLifetime;
use wprs_protocol::serialization::wayland::Region;
use wprs_protocol::serialization::wayland::SelectionKind;
use wprs_protocol::serialization::wayland::SinglePixelBuffer;
use wprs_protocol::serialization::wayland::TextInputChangeCause;
use wprs_protocol::serialization::wayland::TextInputContentPurpose;
use wprs_protocol::serialization::wayland::TextInputContentType;
use wprs_protocol::serialization::wayland::TextInputSurroundingText;
use wprs_protocol::serialization::wayland::ToplevelIcon;
use wprs_protocol::serialization::wayland::ToplevelIconBuffer;
use wprs_protocol::serialization::wayland::fractional_scale_to_f64;
use wprsd::proto_conv::FromSmithay;
use wprsd::proto_conv::TryFromSmithay;
use wprsd::xdg_session_protocol::server::xdg_session_manager_v1;
use wprsd::xdg_session_protocol::server::xdg_session_manager_v1::XdgSessionManagerV1;
use wprsd::xdg_session_protocol::server::xdg_session_v1;
use wprsd::xdg_session_protocol::server::xdg_session_v1::XdgSessionV1;
use wprsd::xdg_session_protocol::server::xdg_toplevel_session_v1;
use wprsd::xdg_session_protocol::server::xdg_toplevel_session_v1::XdgToplevelSessionV1;
use wayland_protocols_experimental::session_management::v1::server::xx_session_manager_v1;
use wayland_protocols_experimental::session_management::v1::server::xx_session_manager_v1::XxSessionManagerV1;
use wayland_protocols_experimental::session_management::v1::server::xx_session_v1;
use wayland_protocols_experimental::session_management::v1::server::xx_session_v1::XxSessionV1;
use wayland_protocols_experimental::session_management::v1::server::xx_toplevel_session_v1;
use wayland_protocols_experimental::session_management::v1::server::xx_toplevel_session_v1::XxToplevelSessionV1;

use crate::pipe_io::AsyncPipeReader;
use crate::pipe_io::AsyncPipeWriter;

struct MockClientData {
    compositor_state: CompositorClientState,
    disconnected_clients: Arc<Mutex<Vec<ClientId>>>,
}

impl ClientData for MockClientData {
    fn initialized(&self, _client_id: ClientId) {}
    fn disconnected(&self, client_id: ClientId, _reason: DisconnectReason) {
        self.disconnected_clients.lock().unwrap().push(client_id);
    }
}

/// Snapshot of the latest committed `wl_shm` buffer on a mock host surface.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HostBufferSnapshot {
    pub width: i32,
    pub height: i32,
    pub format: wl_shm::Format,
    /// Tightly packed visible BGRA pixels (`width * height * 4` bytes).
    pub pixels: Vec<u8>,
    pub commit_count: usize,
    /// Buffer-space `wl_surface.damage_buffer` rects submitted with this commit.
    pub buffer_damage: Vec<Rectangle<i32, BufferCoords>>,
}

/// Snapshot of the latest committed `wp_single_pixel_buffer_v1` buffer on a mock host surface.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HostSinglePixelSnapshot {
    pub color: SinglePixelBuffer,
    pub commit_count: usize,
    /// Buffer-space `wl_surface.damage_buffer` rects submitted with this commit.
    pub buffer_damage: Vec<Rectangle<i32, BufferCoords>>,
}

/// Snapshot of the latest committed `zwp_linux_dmabuf_v1` buffer on a mock host surface.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HostDmabufSnapshot {
    pub width: i32,
    pub height: i32,
    pub fourcc: u32,
    pub modifier: u64,
    pub plane0_bytes: Vec<u8>,
    pub acquire_point: Option<u64>,
    pub release_point: Option<u64>,
    pub acquire_timeline_ino: Option<u64>,
    pub release_timeline_ino: Option<u64>,
    pub commit_count: usize,
    pub buffer_damage: Vec<Rectangle<i32, BufferCoords>>,
}

/// Cursor update observed by the mock host compositor via `wl_pointer.set_cursor`
/// or `wp_cursor_shape_device_v1.set_shape`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum HostCursorEvent {
    Hidden,
    Named(CursorIcon),
    Surface {
        surface_id: ObjectId,
        hotspot: Point<i32, Logical>,
    },
}

/// Per-surface committed state observed on the mock host compositor.
#[derive(Default)]
pub struct HostSurfaceRecord {
    pub buffer: Option<HostBufferSnapshot>,
    pub single_pixel_buffer: Option<HostSinglePixelSnapshot>,
    pub dmabuf_buffer: Option<HostDmabufSnapshot>,
    pending_syncobj_acquire: Option<(u64, u64)>,
    pending_syncobj_release: Option<(u64, u64)>,
    active_buffer: Option<WlBuffer>,
    pub commit_count: usize,
    pub total_commit_count: usize,
    pub subsurface_location: Option<(i32, i32)>,
    pub subsurface_sync: Option<bool>,
    pub z_order: Vec<ObjectId>,
    pub window_geometry: Option<Rectangle<i32, Logical>>,
    pub window_geometry_on_bufferless_commit: Option<Rectangle<i32, Logical>>,
    pub viewport_src: Option<Rectangle<f64, Logical>>,
    pub viewport_dst: Option<Size<i32, Logical>>,
    pub input_region: Option<Region>,
    pub buffer_scale: i32,
    pub content_type: ContentType,
    pub has_content_type_state: bool,
    pub alpha_multiplier: Option<u32>,
    pub has_alpha_modifier_state: bool,
    pub blur_region: Option<Region>,
    pub has_background_effect_state: bool,
    pub has_fractional_scale: bool,
    pub toplevel_icon: Option<ToplevelIcon>,
    pub toplevel_tag: Option<String>,
    pub toplevel_description: Option<String>,
    pub tag_set_before_initial_commit: bool,
    pub description_set_before_initial_commit: bool,
    pub dialog_hint: wprs_protocol::serialization::xdg_shell::DialogHint,
    pub dialog_set_before_initial_commit: bool,
}

#[derive(Default)]
struct MockDndSourceInner {
    accepted_mime: Option<String>,
    chosen_action: SmithayDndAction,
    dropped: bool,
    finished: bool,
    cancelled: bool,
    pending_sends: Vec<(String, OwnedFd)>,
}

/// Compositor-initiated drag-and-drop source for host-to-remote DnD tests.
struct MockDndSource {
    alive: AtomicBool,
    mime_types: Vec<String>,
    dnd_actions: Vec<SmithayDndAction>,
    inner: Arc<Mutex<MockDndSourceInner>>,
}

impl IsAlive for MockDndSource {
    fn alive(&self) -> bool {
        self.alive.load(Ordering::Acquire)
    }
}

impl DndSource for MockDndSource {
    fn metadata(&self) -> Option<DndSourceMetadata> {
        Some(DndSourceMetadata {
            mime_types: self.mime_types.clone(),
            dnd_actions: self.dnd_actions.iter().copied().collect(),
        })
    }

    fn accepted(&self, mime_type: Option<String>) {
        self.inner.lock().unwrap().accepted_mime = mime_type;
    }

    fn choose_action(&self, action: SmithayDndAction) {
        self.inner.lock().unwrap().chosen_action = action;
    }

    fn send(&self, mime_type: &str, fd: OwnedFd) {
        self.inner
            .lock()
            .unwrap()
            .pending_sends
            .push((mime_type.to_string(), fd));
    }

    fn drop_performed(&self) {
        self.inner.lock().unwrap().dropped = true;
    }

    fn cancel(&self) {
        self.inner.lock().unwrap().cancelled = true;
    }

    fn finished(&self) {
        self.inner.lock().unwrap().finished = true;
    }
}

/// Inspectable handle for an active host-initiated DnD drag.
pub struct MockDndHandle {
    inner: Arc<Mutex<MockDndSourceInner>>,
}

impl MockDndHandle {
    pub fn accepted_mime(&self) -> Option<String> {
        self.inner.lock().unwrap().accepted_mime.clone()
    }

    pub fn chosen_action(&self) -> SmithayDndAction {
        self.inner.lock().unwrap().chosen_action
    }

    pub fn dropped(&self) -> bool {
        self.inner.lock().unwrap().dropped
    }

    pub fn finished(&self) -> bool {
        self.inner.lock().unwrap().finished
    }
}

struct ActiveHostDnd {
    payload: Vec<u8>,
    inner: Arc<Mutex<MockDndSourceInner>>,
    grab_active: bool,
}

fn snapshot_shm_buffer(
    buffer: &WlBuffer,
    commit_count: usize,
    buffer_damage: Vec<Rectangle<i32, BufferCoords>>,
) -> HostBufferSnapshot {
    compositor_utils::with_buffer_contents(buffer, |ptr, spec| {
        assert!(
            spec.width > 0 && spec.height > 0,
            "Committed shm buffer must have positive dimensions: {spec:?}",
        );
        let width = usize::try_from(spec.width).expect("Positive width.");
        let height = usize::try_from(spec.height).expect("Positive height.");
        let stride = usize::try_from(spec.stride).expect("Non-negative stride.");
        let row_bytes = width * 4;
        assert!(
            stride >= row_bytes,
            "Buffer stride ({stride}) smaller than row bytes ({row_bytes}).",
        );

        let mut raw = vec![0u8; ptr.len()];
        ptr.copy_to_nonoverlapping(&mut raw);

        let mut pixels = Vec::with_capacity(height * row_bytes);
        for y in 0..height {
            let row_start = y * stride;
            pixels.extend_from_slice(&raw[row_start..row_start + row_bytes]);
        }

        HostBufferSnapshot {
            width: spec.width,
            height: spec.height,
            format: spec.format,
            pixels,
            commit_count,
            buffer_damage,
        }
    })
    .expect("Failed to read committed wl_shm buffer on mock host.")
}

fn collect_direct_z_order(surface: &WlSurface) -> Vec<ObjectId> {
    let mut order = Vec::new();
    compositor::with_surface_tree_upward(
        surface,
        true,
        |_s, _data, &is_root| {
            if is_root {
                TraversalAction::DoChildren(false)
            } else {
                TraversalAction::SkipChildren
            }
        },
        |s, _data, _| {
            order.push(s.id());
        },
        |_, _, _| true,
    );
    order
}

/// Host compositor data-control advertisement mode for `MockHost`.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum MockHostDataControl {
    None,
    ExtV1,
    WlrV2,
    WlrV1,
    BothExtAndWlr,
}

#[derive(Default)]
struct MockDcSourceData {
    mime_types: Mutex<Vec<String>>,
    alive: AtomicBool,
}

impl MockDcSourceData {
    fn new() -> Self {
        Self {
            mime_types: Mutex::new(Vec::new()),
            alive: AtomicBool::new(true),
        }
    }

    fn mime_types(&self) -> Vec<String> {
        self.mime_types.lock().unwrap().clone()
    }
}

#[derive(Clone, Eq, PartialEq)]
enum MockHostDcSource {
    Ext(ExtDataControlSourceV1),
    Wlr(ZwlrDataControlSourceV1),
}

impl MockHostDcSource {
    fn is_alive(&self) -> bool {
        match self {
            Self::Ext(s) => s
                .data::<MockDcSourceData>()
                .is_some_and(|d| d.alive.load(Ordering::Acquire)),
            Self::Wlr(s) => s
                .data::<MockDcSourceData>()
                .is_some_and(|d| d.alive.load(Ordering::Acquire)),
        }
    }

    fn mime_types(&self) -> Vec<String> {
        match self {
            Self::Ext(s) => s
                .data::<MockDcSourceData>()
                .map(MockDcSourceData::mime_types)
                .unwrap_or_default(),
            Self::Wlr(s) => s
                .data::<MockDcSourceData>()
                .map(MockDcSourceData::mime_types)
                .unwrap_or_default(),
        }
    }

    fn send(&self, mime_type: String, fd: OwnedFd) {
        match self {
            Self::Ext(s) => s.send(mime_type, fd.as_fd()),
            Self::Wlr(s) => s.send(mime_type, fd.as_fd()),
        }
    }

    fn cancelled(&self) {
        match self {
            Self::Ext(s) => s.cancelled(),
            Self::Wlr(s) => s.cancelled(),
        }
    }
}

#[derive(Clone)]
enum MockHostDcOfferData {
    HostPayload(Vec<u8>),
    ClientSource(MockHostDcSource),
}

#[derive(Clone)]
enum MockHostDcSelection {
    Host {
        mime_types: Vec<String>,
        payload: Vec<u8>,
    },
    Client(MockHostDcSource),
}

impl MockHostDcSelection {
    fn mime_types(&self) -> Vec<String> {
        match self {
            Self::Host { mime_types, .. } => mime_types.clone(),
            Self::Client(src) => src.mime_types(),
        }
    }

    fn offer_data(&self) -> MockHostDcOfferData {
        match self {
            Self::Host { payload, .. } => MockHostDcOfferData::HostPayload(payload.clone()),
            Self::Client(src) => MockHostDcOfferData::ClientSource(src.clone()),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HostXdgToplevelDragAttachRecord {
    pub surface_id: ObjectId,
    pub x_offset: i32,
    pub y_offset: i32,
    pub before_initial_commit: bool,
    pub before_start_drag: bool,
}

struct MockHostXdgToplevelDragEntry {
    data_source: WlDataSource,
    active: bool,
    ended: bool,
    attached_surface: Option<ObjectId>,
}

#[derive(Default)]
struct MockHostToplevelIconData {
    name: Option<String>,
    buffers: Vec<(ObjectId, ToplevelIconBuffer)>,
    immutable: bool,
}

#[derive(Default)]
struct MockHostActivationTokenData {
    serial: Option<u32>,
    surface_id: Option<ObjectId>,
    app_id: Option<String>,
    committed: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MockHostActivationTokenCommit {
    pub token: String,
    pub serial: Option<u32>,
    pub surface_id: Option<ObjectId>,
    pub app_id: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HostPointerConstraintRecord {
    pub surface_id: ObjectId,
    pub kind: PointerConstraintKind,
    pub lifetime: PointerConstraintLifetime,
    pub active: bool,
    pub committed_region: Option<Region>,
    pub pending_region: Option<Option<Region>>,
    pub committed_cursor_position_hint: Option<(f64, f64)>,
    pub pending_cursor_position_hint: Option<(f64, f64)>,
    locked_resource: Option<ZwpLockedPointerV1>,
    confined_resource: Option<ZwpConfinedPointerV1>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HostTextInputCommitRecord {
    pub commit_serial: u32,
    pub enabled: bool,
    pub enable_called: bool,
    pub disable_called: bool,
    pub surrounding_text: Option<TextInputSurroundingText>,
    pub text_change_cause: Option<TextInputChangeCause>,
    pub content_type: Option<TextInputContentType>,
    pub cursor_rectangle: Option<WireRectangle<i32>>,
}

#[derive(Default)]
struct MockHostTextInputData {
    commit_serial: u32,
    enabled: bool,
    pending_enable: bool,
    pending_disable: bool,
    pending_surrounding_text: Option<TextInputSurroundingText>,
    pending_text_change_cause: Option<TextInputChangeCause>,
    pending_content_type: Option<TextInputContentType>,
    pending_cursor_rectangle: Option<WireRectangle<i32>>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum HostTabletFeedbackRecord {
    Button {
        button: u32,
        description: String,
        serial: u32,
    },
    Ring {
        description: String,
        serial: u32,
    },
    Strip {
        description: String,
        serial: u32,
    },
    Dial {
        description: String,
        serial: u32,
    },
}

pub struct MockHostPadGroup {
    pub group: ZwpTabletPadGroupV2,
    pub rings: Vec<ZwpTabletPadRingV2>,
    pub strips: Vec<ZwpTabletPadStripV2>,
    pub dials: Vec<ZwpTabletPadDialV2>,
}

pub struct MockHostPad {
    pub pad: ZwpTabletPadV2,
    pub groups: Vec<MockHostPadGroup>,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct MockHostSavedToplevel {
    pub restored_size: Option<(i32, i32)>,
    pub restored_maximized: bool,
    pub restored_output_name: Option<String>,
    pub override_fullscreen_on_restore: bool,
}

#[derive(Clone, Debug, Default)]
struct MockHostPersistedSession {
    toplevels: HashMap<String, MockHostSavedToplevel>,
}

#[derive(Clone)]
enum MockHostSessionResource {
    Xdg(XdgSessionV1),
    Xx(XxSessionV1),
}

impl MockHostSessionResource {
    fn created(&self, session_id: String) {
        match self {
            Self::Xdg(res) => res.created(session_id),
            Self::Xx(res) => res.created(session_id),
        }
    }

    fn restored(&self) {
        match self {
            Self::Xdg(res) => res.restored(),
            Self::Xx(res) => res.restored(),
        }
    }

    fn replaced(&self) {
        match self {
            Self::Xdg(res) => res.replaced(),
            Self::Xx(res) => res.replaced(),
        }
    }

    fn post_xdg_error(&self, code: xdg_session_v1::Error, msg: &str) {
        if let Self::Xdg(res) = self {
            res.post_error(code, msg);
        }
    }
}

#[derive(Clone)]
enum MockHostToplevelSessionResource {
    Xdg(XdgToplevelSessionV1),
    Xx(XxToplevelSessionV1),
}

impl MockHostToplevelSessionResource {
    fn restored(&self, toplevel: &xdg_toplevel::XdgToplevel) {
        match self {
            Self::Xdg(res) => res.restored(),
            Self::Xx(res) => res.restored(toplevel),
        }
    }
}

struct MockHostActiveSession {
    session_id: String,
    client_id: ClientId,
    resource: MockHostSessionResource,
    inert: bool,
}

struct MockHostActiveToplevelSession {
    session_res_id: ObjectId,
    session_id: String,
    surface_id: ObjectId,
    name: String,
    resource: MockHostToplevelSessionResource,
    restored_on_initial_configure: bool,
    inert: bool,
}

fn is_valid_mock_session_string(s: &str) -> bool {
    !s.is_empty() && s.len() <= 3840 && !s.contains('\0')
}

fn extract_oracle_buffer_spec(buffer: &WlBuffer) -> Option<(BufferSpec, BufferKind)> {
    if single_pixel_buffer::get_single_pixel_buffer(buffer).is_ok() {
        return Some((
            BufferSpec {
                width: 1,
                height: 1,
            },
            BufferKind::Shm,
        ));
    }
    if let Ok(dmabuf) = get_dmabuf(buffer) {
        let size = dmabuf.size();
        return Some((
            BufferSpec {
                width: size.w,
                height: size.h,
            },
            BufferKind::Dmabuf,
        ));
    }
    compositor_utils::with_buffer_contents(buffer, |_ptr, spec| {
        (
            BufferSpec {
                width: spec.width,
                height: spec.height,
            },
            BufferKind::Shm,
        )
    })
    .ok()
}

fn find_new_client_object<V>(
    dhandle: &DisplayHandle,
    client: &Client,
    iface: &str,
    known: &HashMap<ObjectId, V>,
) -> Option<ObjectId> {
    let mut found = None;
    let _ = dhandle
        .backend_handle()
        .with_all_objects_for(client.id(), |obj| {
            if obj.interface().name == iface && !known.contains_key(&obj) {
                found = Some(obj);
            }
        });
    found
}

/// Live Wayland protocol-contract monitor feeding real host-bound requests into
/// [`WaylandHostOracle`].
struct LiveProtocolMonitor {
    oracle: WaylandHostOracle,
    next_id: u32,
    observed_request_count: usize,
    disconnected_clients: Arc<Mutex<Vec<ClientId>>>,
    surface_ids: HashMap<ObjectId, (ClientId, u32)>,
    xdg_surfaces: HashMap<ObjectId, (ClientId, u32)>,
    xdg_toplevels: HashMap<ObjectId, (ClientId, u32)>,
    xdg_popups: HashMap<ObjectId, (ClientId, u32)>,
    wm_base_surfaces: HashMap<ObjectId, (ClientId, HashSet<ObjectId>)>,
    positioners: HashMap<ObjectId, (ClientId, PositionerSpec)>,
    viewports: HashMap<ObjectId, (ClientId, u32)>,
    syncobj_surfaces: HashMap<ObjectId, (ClientId, u32)>,
    syncobj_timeline_inos: HashMap<u64, u32>,
    syncobj_timeline_oids: HashMap<ObjectId, u32>,
    session_str_ids: HashMap<String, u32>,
    session_name_ids: HashMap<String, u32>,
    session_res_ids: HashMap<ObjectId, (ClientId, u32)>,
}

impl LiveProtocolMonitor {
    fn new() -> Self {
        Self {
            oracle: WaylandHostOracle::new(),
            next_id: 1,
            observed_request_count: 0,
            disconnected_clients: Arc::new(Mutex::new(Vec::new())),
            surface_ids: HashMap::new(),
            xdg_surfaces: HashMap::new(),
            xdg_toplevels: HashMap::new(),
            xdg_popups: HashMap::new(),
            wm_base_surfaces: HashMap::new(),
            positioners: HashMap::new(),
            viewports: HashMap::new(),
            syncobj_surfaces: HashMap::new(),
            syncobj_timeline_inos: HashMap::new(),
            syncobj_timeline_oids: HashMap::new(),
            session_str_ids: HashMap::new(),
            session_name_ids: HashMap::new(),
            session_res_ids: HashMap::new(),
        }
    }

    fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id = self
            .next_id
            .checked_add(1)
            .expect("LiveProtocolMonitor oracle ID counter overflowed.");
        id
    }

    fn disconnected_clients_handle(&self) -> Arc<Mutex<Vec<ClientId>>> {
        Arc::clone(&self.disconnected_clients)
    }

    fn oracle(&self) -> &WaylandHostOracle {
        &self.oracle
    }

    fn first_error(&self) -> Option<WaylandHostError> {
        self.oracle.first_error()
    }

    fn observed_request_count(&self) -> usize {
        self.observed_request_count
    }

    fn surface_oracle_id(&self, id: &ObjectId) -> Option<u32> {
        self.surface_ids.get(id).map(|(_, sid)| *sid)
    }

    fn session_id_for_str(&mut self, session_id: &str) -> u32 {
        if let Some(&id) = self.session_str_ids.get(session_id) {
            return id;
        }
        let id = self.alloc_id();
        self.session_str_ids.insert(session_id.to_owned(), id);
        id
    }

    fn session_name_id_for_str(&mut self, name: &str) -> u32 {
        if !is_valid_mock_session_string(name) {
            return 0;
        }
        if let Some(&id) = self.session_name_ids.get(name) {
            return id;
        }
        let id = self.alloc_id();
        self.session_name_ids.insert(name.to_owned(), id);
        id
    }

    fn syncobj_timeline_id(&mut self, timeline_oid: &ObjectId, ino: u64) -> u32 {
        if ino != 0 {
            if let Some(&id) = self.syncobj_timeline_inos.get(&ino) {
                return id;
            }
            let id = self.alloc_id();
            self.syncobj_timeline_inos.insert(ino, id);
            return id;
        }
        if let Some(&id) = self.syncobj_timeline_oids.get(timeline_oid) {
            return id;
        }
        let id = self.alloc_id();
        self.syncobj_timeline_oids.insert(timeline_oid.clone(), id);
        id
    }

    fn reap_disconnected_clients(&mut self) {
        let disconnected = mem::take(&mut *self.disconnected_clients.lock().unwrap());
        for client_id in disconnected {
            let mut removed_viewports = Vec::new();
            self.viewports.retain(|_, (cid, vid)| {
                if *cid == client_id {
                    removed_viewports.push(*vid);
                    false
                } else {
                    true
                }
            });
            for vid in removed_viewports {
                self.oracle.destroy_viewport(vid);
            }

            let mut removed_syncobj = Vec::new();
            self.syncobj_surfaces.retain(|_, (cid, so_id)| {
                if *cid == client_id {
                    removed_syncobj.push(*so_id);
                    false
                } else {
                    true
                }
            });
            for so_id in removed_syncobj {
                self.oracle.destroy_syncobj_surface(so_id);
            }

            let mut removed_sessions = Vec::new();
            self.session_res_ids.retain(|_, (cid, sid)| {
                if *cid == client_id {
                    removed_sessions.push(*sid);
                    false
                } else {
                    true
                }
            });
            for sid in removed_sessions {
                self.oracle.destroy_session(sid);
            }

            let mut removed_surfaces = Vec::new();
            self.surface_ids.retain(|_, (cid, sid)| {
                if *cid == client_id {
                    removed_surfaces.push(*sid);
                    false
                } else {
                    true
                }
            });
            for sid in removed_surfaces {
                self.oracle.force_remove_surface(sid);
            }

            self.xdg_surfaces.retain(|_, (cid, _)| *cid != client_id);
            self.xdg_toplevels.retain(|_, (cid, _)| *cid != client_id);
            self.xdg_popups.retain(|_, (cid, _)| *cid != client_id);
            self.wm_base_surfaces
                .retain(|_, (cid, _)| *cid != client_id);
            self.positioners.retain(|_, (cid, _)| *cid != client_id);
        }
    }

    fn on_new_surface(&mut self, surface: &WlSurface) {
        let Some(client) = surface.client() else {
            return;
        };
        let sid = self.alloc_id();
        self.surface_ids.insert(surface.id(), (client.id(), sid));
        self.oracle.create_surface(sid);
    }

    fn on_send_xdg_configure(&mut self, surface: &WlSurface, serial: Serial) {
        if let Some(sid) = self.surface_oracle_id(&surface.id()) {
            self.oracle.send_xdg_configure(sid, u32::from(serial));
        }
    }

    fn on_keyboard_focus_transition(
        &mut self,
        before: Option<&WlSurface>,
        after: Option<&WlSurface>,
    ) {
        if before == after {
            return;
        }
        if let Some(prev) = before
            && let Some(prev_sid) = self.surface_oracle_id(&prev.id())
            && self.oracle.keyboard_focus() == Some(prev_sid)
        {
            let _ = self.oracle.seat_keyboard_leave(prev_sid);
        }
        if let Some(next) = after
            && let Some(next_sid) = self.surface_oracle_id(&next.id())
        {
            let _ = self.oracle.seat_keyboard_enter(next_sid);
        }
    }

    fn on_pointer_focus_transition(
        &mut self,
        before: Option<&WlSurface>,
        after: Option<&WlSurface>,
    ) {
        if before == after {
            return;
        }
        if let Some(prev) = before
            && let Some(prev_sid) = self.surface_oracle_id(&prev.id())
            && self.oracle.pointer_focus() == Some(prev_sid)
        {
            let _ = self.oracle.seat_pointer_leave(prev_sid);
        }
        if let Some(next) = after
            && let Some(next_sid) = self.surface_oracle_id(&next.id())
        {
            let _ = self.oracle.seat_pointer_enter(next_sid);
        }
    }

    fn on_syncobj_get_surface(
        &mut self,
        client_id: ClientId,
        res_id: ObjectId,
        surface_id: &ObjectId,
    ) {
        self.observed_request_count += 1;
        let sid = self.surface_oracle_id(surface_id).unwrap_or(0);
        let so_id = self.alloc_id();
        self.syncobj_surfaces.insert(res_id, (client_id, so_id));
        let _ = self.oracle.get_syncobj_surface(so_id, sid);
    }

    fn on_syncobj_set_acquire_point(
        &mut self,
        res_id: &ObjectId,
        timeline_oid: &ObjectId,
        ino: u64,
        point: u64,
    ) {
        self.observed_request_count += 1;
        let Some(&(_, so_id)) = self.syncobj_surfaces.get(res_id) else {
            return;
        };
        let timeline_id = self.syncobj_timeline_id(timeline_oid, ino);
        let _ = self
            .oracle
            .syncobj_set_acquire_point(so_id, SyncobjPoint { timeline_id, point });
    }

    fn on_syncobj_set_release_point(
        &mut self,
        res_id: &ObjectId,
        timeline_oid: &ObjectId,
        ino: u64,
        point: u64,
    ) {
        self.observed_request_count += 1;
        let Some(&(_, so_id)) = self.syncobj_surfaces.get(res_id) else {
            return;
        };
        let timeline_id = self.syncobj_timeline_id(timeline_oid, ino);
        let _ = self
            .oracle
            .syncobj_set_release_point(so_id, SyncobjPoint { timeline_id, point });
    }

    fn on_syncobj_destroy_surface(&mut self, res_id: &ObjectId) {
        if let Some((_, so_id)) = self.syncobj_surfaces.remove(res_id) {
            self.observed_request_count += 1;
            self.oracle.destroy_syncobj_surface(so_id);
        }
    }

    fn seed_persisted_session_name(&mut self, session_id: &str, name: &str) {
        let sid = self.session_id_for_str(session_id);
        let nid = self.session_name_id_for_str(name);
        self.oracle.seed_persisted_session_name(sid, nid);
    }

    fn on_session_invalid_reason(&mut self) {
        let _ = self.oracle.get_session_checked(0, false, true);
    }

    fn on_session_invalid_id(&mut self) {
        let _ = self.oracle.get_session_checked(0, true, false);
    }

    fn on_session_in_use_conflict(&mut self, session_id: &str) {
        let sid = self.session_id_for_str(session_id);
        let _ = self.oracle.get_session_checked(sid, true, true);
    }

    fn on_session_replaced(&mut self, session_res_id: &ObjectId) {
        if let Some((_, sid)) = self.session_res_ids.remove(session_res_id) {
            self.oracle.destroy_session(sid);
        }
    }

    fn on_session_created(
        &mut self,
        client_id: ClientId,
        session_res_id: ObjectId,
        session_id: &str,
    ) {
        let sid = self.session_id_for_str(session_id);
        let _ = self.oracle.get_session_checked(sid, true, true);
        self.session_res_ids
            .insert(session_res_id, (client_id, sid));
    }

    fn on_session_destroyed(&mut self, session_res_id: &ObjectId) {
        if let Some((_, sid)) = self.session_res_ids.remove(session_res_id) {
            self.oracle.destroy_session(sid);
        }
    }

    fn on_session_removed(&mut self, session_res_id: &ObjectId) {
        if let Some((_, sid)) = self.session_res_ids.remove(session_res_id) {
            self.oracle.remove_session(sid);
        }
    }

    fn on_session_bind_toplevel(
        &mut self,
        session_res_id: &ObjectId,
        name: &str,
        surface_id: &ObjectId,
        is_restore: bool,
    ) {
        let Some(&(_, sid)) = self.session_res_ids.get(session_res_id) else {
            return;
        };
        let nid = self.session_name_id_for_str(name);
        let surf_sid = self.surface_oracle_id(surface_id).unwrap_or(0);
        if is_restore {
            let _ = self.oracle.session_restore_toplevel(sid, nid, surf_sid);
        } else {
            let _ = self.oracle.session_add_toplevel(sid, nid, surf_sid);
        }
    }

    fn on_session_unbind_toplevel(&mut self, surface_id: &ObjectId) {
        if let Some(surf_sid) = self.surface_oracle_id(surface_id) {
            self.oracle.session_unbind_toplevel(surf_sid);
        }
    }

    fn on_session_remove_toplevel(&mut self, session_res_id: &ObjectId, name: &str) {
        let Some(&(_, sid)) = self.session_res_ids.get(session_res_id) else {
            return;
        };
        let nid = self.session_name_id_for_str(name);
        if nid != 0 {
            self.oracle.session_remove_toplevel(sid, nid);
        }
    }

    fn on_session_rename_toplevel(
        &mut self,
        session_res_id: &ObjectId,
        surface_id: &ObjectId,
        new_name: &str,
    ) {
        let Some(&(_, sid)) = self.session_res_ids.get(session_res_id) else {
            return;
        };
        let surf_sid = self.surface_oracle_id(surface_id).unwrap_or(0);
        let new_nid = self.session_name_id_for_str(new_name);
        let _ = self.oracle.session_rename_toplevel(sid, surf_sid, new_nid);
    }

    fn observe_request<I>(
        &mut self,
        client: &Client,
        resource: &I,
        request: &I::Request,
        dhandle: &DisplayHandle,
    ) where
        I: Resource + 'static,
        I::Request: 'static,
    {
        let req_any: &dyn Any = request;
        let res_any: &dyn Any = resource;

        if let (Some(surface), Some(req)) = (
            res_any.downcast_ref::<WlSurface>(),
            req_any.downcast_ref::<wl_surface::Request>(),
        ) {
            self.observed_request_count += 1;
            let sid = self.surface_oracle_id(&surface.id()).unwrap_or(0);
            match req {
                wl_surface::Request::Attach { buffer, x, y } => {
                    let (spec, kind) = match buffer.as_ref().and_then(extract_oracle_buffer_spec) {
                        Some((spec, kind)) => (Some(spec), kind),
                        None => (None, BufferKind::Shm),
                    };
                    let _ = self.oracle.attach_with_kind(
                        sid,
                        spec,
                        kind,
                        *x,
                        *y,
                        surface.version() >= 5,
                    );
                },
                wl_surface::Request::SetBufferScale { scale } => {
                    let _ = self.oracle.set_buffer_scale(sid, *scale);
                },
                wl_surface::Request::SetBufferTransform { transform } => {
                    let raw = match *transform {
                        WEnum::Value(val) => val as i32,
                        WEnum::Unknown(u) => u as i32,
                    };
                    let _ = self.oracle.set_buffer_transform(sid, raw);
                },
                wl_surface::Request::Commit => {
                    let _ = self.oracle.commit(sid);
                },
                wl_surface::Request::Destroy => {
                    let _ = self.oracle.destroy_surface(sid);
                    self.surface_ids.remove(&surface.id());
                },
                _ => {},
            }
            return;
        }

        if let Some(wl_subcompositor::Request::GetSubsurface {
            surface, parent, ..
        }) = req_any.downcast_ref::<wl_subcompositor::Request>()
        {
            self.observed_request_count += 1;
            let sid = self.surface_oracle_id(&surface.id()).unwrap_or(0);
            let pid = self.surface_oracle_id(&parent.id()).unwrap_or(0);
            let _ = self.oracle.get_subsurface(sid, pid);
            return;
        }

        if let (Some(subsurface), Some(req)) = (
            res_any.downcast_ref::<WlSubsurface>(),
            req_any.downcast_ref::<wl_subsurface::Request>(),
        ) {
            self.observed_request_count += 1;
            let sid = subsurface
                .data::<SubsurfaceUserData>()
                .and_then(|d| self.surface_oracle_id(&d.surface().id()))
                .unwrap_or(0);
            match req {
                wl_subsurface::Request::SetSync => {
                    let _ = self.oracle.set_subsurface_sync(sid, true);
                },
                wl_subsurface::Request::SetDesync => {
                    let _ = self.oracle.set_subsurface_sync(sid, false);
                },
                wl_subsurface::Request::PlaceAbove { sibling }
                | wl_subsurface::Request::PlaceBelow { sibling } => {
                    let sib = self.surface_oracle_id(&sibling.id()).unwrap_or(0);
                    let _ = self.oracle.place_subsurface(sid, sib);
                },
                wl_subsurface::Request::Destroy => {
                    let _ = self.oracle.destroy_subsurface(sid);
                },
                _ => {},
            }
            return;
        }

        if let (Some(wm_base), Some(req)) = (
            res_any.downcast_ref::<XdgWmBase>(),
            req_any.downcast_ref::<xdg_wm_base::Request>(),
        ) {
            self.observed_request_count += 1;
            match req {
                xdg_wm_base::Request::CreatePositioner { .. } => {
                    if let Some(oid) =
                        find_new_client_object(dhandle, client, "xdg_positioner", &self.positioners)
                    {
                        self.positioners.insert(
                            oid,
                            (
                                client.id(),
                                PositionerSpec {
                                    width: 0,
                                    height: 0,
                                    anchor_w: 0,
                                    anchor_h: 0,
                                },
                            ),
                        );
                    }
                },
                xdg_wm_base::Request::GetXdgSurface { surface, .. } => {
                    let sid = self.surface_oracle_id(&surface.id()).unwrap_or(0);
                    if let Some(oid) =
                        find_new_client_object(dhandle, client, "xdg_surface", &self.xdg_surfaces)
                    {
                        self.xdg_surfaces.insert(oid.clone(), (client.id(), sid));
                        self.wm_base_surfaces
                            .entry(wm_base.id())
                            .or_insert_with(|| (client.id(), HashSet::new()))
                            .1
                            .insert(oid);
                    }
                    let _ = self.oracle.get_xdg_surface(sid);
                },
                xdg_wm_base::Request::Destroy => {
                    let has_live_children = self
                        .wm_base_surfaces
                        .remove(&wm_base.id())
                        .is_some_and(|(_, children)| !children.is_empty());
                    if has_live_children {
                        let _ = self.oracle.destroy_xdg_wm_base();
                    }
                },
                _ => {},
            }
            return;
        }

        if let (Some(positioner), Some(req)) = (
            res_any.downcast_ref::<XdgPositioner>(),
            req_any.downcast_ref::<xdg_positioner::Request>(),
        ) {
            self.observed_request_count += 1;
            match req {
                xdg_positioner::Request::SetSize { width, height } => {
                    if let Some((_, spec)) = self.positioners.get_mut(&positioner.id()) {
                        spec.width = *width;
                        spec.height = *height;
                    }
                },
                xdg_positioner::Request::SetAnchorRect { width, height, .. } => {
                    if let Some((_, spec)) = self.positioners.get_mut(&positioner.id()) {
                        spec.anchor_w = *width;
                        spec.anchor_h = *height;
                    }
                },
                xdg_positioner::Request::Destroy => {
                    self.positioners.remove(&positioner.id());
                },
                _ => {},
            }
            return;
        }

        if let (Some(xdg_surf), Some(req)) = (
            res_any.downcast_ref::<XdgSurface>(),
            req_any.downcast_ref::<xdg_surface::Request>(),
        ) {
            self.observed_request_count += 1;
            let xdg_oid = xdg_surf.id();
            let sid = self
                .xdg_surfaces
                .get(&xdg_oid)
                .map(|(_, sid)| *sid)
                .unwrap_or(0);
            match req {
                xdg_surface::Request::GetToplevel { .. } => {
                    if let Some(oid) =
                        find_new_client_object(dhandle, client, "xdg_toplevel", &self.xdg_toplevels)
                    {
                        self.xdg_toplevels.insert(oid, (client.id(), sid));
                    }
                    let _ = self.oracle.get_toplevel(sid);
                },
                xdg_surface::Request::GetPopup {
                    parent, positioner, ..
                } => {
                    if let Some(oid) =
                        find_new_client_object(dhandle, client, "xdg_popup", &self.xdg_popups)
                    {
                        self.xdg_popups.insert(oid, (client.id(), sid));
                    }
                    let parent_sid = parent
                        .as_ref()
                        .and_then(|p| self.xdg_surfaces.get(&p.id()).map(|(_, ps)| *ps))
                        .unwrap_or(0);
                    let pos = self
                        .positioners
                        .get(&positioner.id())
                        .map(|(_, spec)| *spec)
                        .unwrap_or(PositionerSpec {
                            width: 0,
                            height: 0,
                            anchor_w: 0,
                            anchor_h: 0,
                        });
                    let _ = self.oracle.get_popup(sid, parent_sid, pos);
                },
                xdg_surface::Request::AckConfigure { serial } => {
                    let _ = self.oracle.ack_configure(sid, *serial);
                },
                xdg_surface::Request::SetWindowGeometry {
                    x,
                    y,
                    width,
                    height,
                } => {
                    let _ = self
                        .oracle
                        .set_window_geometry(sid, *x, *y, *width, *height);
                },
                xdg_surface::Request::Destroy => {
                    self.xdg_surfaces.remove(&xdg_oid);
                    for (_, children) in self.wm_base_surfaces.values_mut() {
                        children.remove(&xdg_oid);
                    }
                    let _ = self.oracle.destroy_xdg_surface(sid);
                },
                _ => {},
            }
            return;
        }

        if let (Some(toplevel), Some(req)) = (
            res_any.downcast_ref::<XdgToplevel>(),
            req_any.downcast_ref::<xdg_toplevel::Request>(),
        ) {
            self.observed_request_count += 1;
            let sid = self
                .xdg_toplevels
                .get(&toplevel.id())
                .map(|(_, sid)| *sid)
                .unwrap_or(0);
            match req {
                xdg_toplevel::Request::SetParent { parent } => {
                    let parent_sid = parent.as_ref().map(|p| {
                        self.xdg_toplevels
                            .get(&p.id())
                            .map(|(_, ps)| *ps)
                            .unwrap_or(0)
                    });
                    let _ = self.oracle.set_toplevel_parent(sid, parent_sid);
                },
                xdg_toplevel::Request::SetMinSize { width, height } => {
                    let _ = self.oracle.set_toplevel_min_size(sid, *width, *height);
                },
                xdg_toplevel::Request::SetMaxSize { width, height } => {
                    let _ = self.oracle.set_toplevel_max_size(sid, *width, *height);
                },
                xdg_toplevel::Request::Resize { edges, .. } => {
                    let edge_raw = match *edges {
                        WEnum::Value(val) => val as u32,
                        WEnum::Unknown(u) => u,
                    };
                    let _ = self.oracle.toplevel_resize(edge_raw);
                },
                xdg_toplevel::Request::Destroy => {
                    self.xdg_toplevels.remove(&toplevel.id());
                    let _ = self.oracle.destroy_toplevel(sid);
                },
                _ => {},
            }
            return;
        }

        if let (Some(popup), Some(req)) = (
            res_any.downcast_ref::<XdgPopup>(),
            req_any.downcast_ref::<xdg_popup::Request>(),
        ) {
            self.observed_request_count += 1;
            let sid = self
                .xdg_popups
                .get(&popup.id())
                .map(|(_, sid)| *sid)
                .unwrap_or(0);
            match req {
                xdg_popup::Request::Grab { .. } => {
                    let _ = self.oracle.popup_grab(sid);
                },
                xdg_popup::Request::Reposition { positioner, .. } => {
                    let pos = self
                        .positioners
                        .get(&positioner.id())
                        .map(|(_, spec)| *spec)
                        .unwrap_or(PositionerSpec {
                            width: 0,
                            height: 0,
                            anchor_w: 0,
                            anchor_h: 0,
                        });
                    let _ = self.oracle.popup_reposition(sid, pos);
                },
                xdg_popup::Request::Destroy => {
                    self.xdg_popups.remove(&popup.id());
                    let _ = self.oracle.destroy_popup(sid);
                },
                _ => {},
            }
            return;
        }

        if let Some(wp_viewporter::Request::GetViewport { surface, .. }) =
            req_any.downcast_ref::<wp_viewporter::Request>()
        {
            self.observed_request_count += 1;
            let sid = self.surface_oracle_id(&surface.id()).unwrap_or(0);
            let vid = self.alloc_id();
            if let Some(oid) =
                find_new_client_object(dhandle, client, "wp_viewport", &self.viewports)
            {
                self.viewports.insert(oid, (client.id(), vid));
            }
            let _ = self.oracle.get_viewport(vid, sid);
            return;
        }

        if let (Some(viewport), Some(req)) = (
            res_any.downcast_ref::<WpViewport>(),
            req_any.downcast_ref::<wp_viewport::Request>(),
        ) {
            self.observed_request_count += 1;
            let vid = self
                .viewports
                .get(&viewport.id())
                .map(|(_, vid)| *vid)
                .unwrap_or(0);
            match req {
                wp_viewport::Request::SetSource {
                    x,
                    y,
                    width,
                    height,
                } => {
                    let src = if *x == -1.0 && *y == -1.0 && *width == -1.0 && *height == -1.0 {
                        None
                    } else {
                        Some(ViewportSourceFixed {
                            x256: (*x * 256.0).round() as i32,
                            y256: (*y * 256.0).round() as i32,
                            w256: (*width * 256.0).round() as i32,
                            h256: (*height * 256.0).round() as i32,
                        })
                    };
                    let _ = self.oracle.viewport_set_source(vid, src);
                },
                wp_viewport::Request::SetDestination { width, height } => {
                    let dst = if *width == -1 && *height == -1 {
                        None
                    } else {
                        Some((*width, *height))
                    };
                    let _ = self.oracle.viewport_set_destination(vid, dst);
                },
                wp_viewport::Request::Destroy => {
                    self.viewports.remove(&viewport.id());
                    self.oracle.destroy_viewport(vid);
                },
                _ => {},
            }
        }
    }
}

/// Inner state driven by Smithay's `Display<MockHostState>`.
pub struct MockHostState {
    dh: DisplayHandle,
    start_time: Instant,
    compositor_state: CompositorState,
    shm_state: ShmState,
    dmabuf_state: DmabufState,
    _dmabuf_global: Option<DmabufGlobal>,
    _syncobj_global: Option<GlobalId>,
    xdg_shell_state: XdgShellState,
    xdg_decoration_state: Option<XdgDecorationState>,
    seat_state: SeatState<Self>,
    _output_manager_state: OutputManagerState,
    default_output: (Output, GlobalId),
    extra_outputs: Vec<(Output, GlobalId)>,
    data_device_state: DataDeviceState,
    primary_selection_state: PrimarySelectionState,
    _ext_dc_global: Option<GlobalId>,
    _wlr_dc_global: Option<GlobalId>,
    _viewporter_state: ViewporterState,
    _content_type_state: Option<ContentTypeState>,
    alpha_modifier_state: Option<AlphaModifierState>,
    background_effect_state: Option<BackgroundEffectState>,
    background_effect_capabilities: BackgroundEffectCapability,
    _cursor_shape_manager_state: Option<CursorShapeManagerState>,
    _fractional_scale_manager_state: Option<FractionalScaleManagerState>,
    _single_pixel_buffer_state: Option<SinglePixelBufferState>,
    toplevel_icon_global: Option<GlobalId>,
    toplevel_tag_global: Option<GlobalId>,
    xdg_dialog_global: Option<GlobalId>,
    xdg_session_manager_global: Option<GlobalId>,
    xx_session_manager_global: Option<GlobalId>,
    xdg_toplevel_drag_global: Option<GlobalId>,
    _activation_global: Option<GlobalId>,
    pointer_gestures_global: Option<GlobalId>,
    pointer_gestures_version: Option<u32>,
    relative_pointer_global: Option<GlobalId>,
    pointer_constraints_global: Option<GlobalId>,
    pointer_warp_global: Option<GlobalId>,
    fixes_state: Option<FixesState>,
    text_input_global: Option<GlobalId>,
    idle_inhibit_global: Option<GlobalId>,
    idle_notify_global: Option<GlobalId>,
    tablet_manager_global: Option<GlobalId>,
    keyboard_shortcuts_inhibit_global: Option<GlobalId>,
    system_bell_global: Option<GlobalId>,
    _presentation_global: Option<GlobalId>,
    _fifo_manager_global: Option<GlobalId>,
    _commit_timing_manager_global: Option<GlobalId>,
    pending_presentation_feedbacks: HashMap<ObjectId, Vec<WpPresentationFeedback>>,
    host_presentation_refresh_override: Option<u32>,
    host_presentation_seq: u64,
    pub host_presentation_feedback_count: usize,
    pub host_fifo_set_barrier_count: usize,
    pub host_fifo_wait_barrier_count: usize,
    pub host_commit_timing_timestamps: Vec<(u64, u32)>,
    initial_fractional_scale: Option<f64>,
    initial_toplevel_bounds: Option<(i32, i32)>,
    ignore_unmapped_window_geometry: bool,
    pub seat: Seat<Self>,

    pub created_surfaces: usize,
    pub fractional_scale_created_count: usize,
    pub single_pixel_buffers_destroyed: usize,
    pub dmabuf_buffers_imported: usize,
    pub dmabuf_buffers_destroyed: usize,
    pub syncobj_timelines_imported: usize,
    pub syncobj_timelines_destroyed: usize,
    pub syncobj_surfaces_created: usize,
    pub syncobj_surfaces_destroyed: usize,
    pub syncobj_surface_destroyed_after_surface: usize,
    pub syncobj_protocol_violations: usize,
    pub surface_dmabuf_feedback_subscriptions: usize,
    active_syncobj_surfaces: HashSet<ObjectId>,
    surface_dmabuf_feedback_overrides: HashMap<ObjectId, DmabufFeedback>,
    pub toplevel_icon_created: usize,
    pub toplevel_icon_destroyed: usize,
    pub toplevel_icon_manager_destroyed: usize,
    pub toplevel_icon_set_count: usize,
    pub toplevel_icon_buffer_destroyed_before_icon: usize,
    pending_toplevel_icons: HashMap<ObjectId, Option<ToplevelIcon>>,
    active_icon_buffers: HashMap<ObjectId, usize>,
    pub hold_activation_tokens: bool,
    next_activation_token_seq: u64,
    pub activation_tokens_created: usize,
    pub activation_tokens_destroyed: usize,
    pub activation_manager_destroyed: usize,
    pub activation_token_commits: Vec<MockHostActivationTokenCommit>,
    pub pending_activation_tokens: Vec<(XdgActivationTokenV1, String)>,
    pub activation_requests: Vec<(String, ObjectId)>,
    pg_swipes: Vec<ZwpPointerGestureSwipeV1>,
    pg_pinches: Vec<ZwpPointerGesturePinchV1>,
    pg_holds: Vec<ZwpPointerGestureHoldV1>,
    pub pg_swipe_created: usize,
    pub pg_pinch_created: usize,
    pub pg_hold_created: usize,
    pub pg_gestures_destroyed: usize,
    pub pg_manager_released: usize,
    pub last_pointer_gesture_serial: Option<u32>,
    rp_pointers: Vec<ZwpRelativePointerV1>,
    pub rp_created: usize,
    pub rp_destroyed: usize,
    pub rp_manager_destroyed: usize,
    pc_managers: Vec<ZwpPointerConstraintsV1>,
    pub pc_constraints: HashMap<ObjectId, HostPointerConstraintRecord>,
    pub pc_created: usize,
    pub pc_destroyed: usize,
    pub pc_manager_destroyed: usize,
    pub pc_already_constrained_errors: usize,
    pub pc_destroyed_after_surface: usize,
    ti_proxies: Vec<ZwpTextInputV3>,
    pub ti_created: usize,
    pub ti_destroyed: usize,
    pub ti_manager_destroyed: usize,
    pub ti_enable_calls: usize,
    pub ti_disable_calls: usize,
    pub ti_commits: Vec<HostTextInputCommitRecord>,
    ii_managers: Vec<ZwpIdleInhibitManagerV1>,
    pub ii_active: HashMap<ObjectId, usize>,
    pub ii_created: usize,
    pub ii_destroyed: usize,
    pub ii_manager_destroyed: usize,
    pub ii_destroyed_after_surface: usize,
    in_managers: Vec<ExtIdleNotifierV1>,
    in_notifications: Vec<(IdleNotifyKey, ExtIdleNotificationV1)>,
    pub in_get_idle_calls: usize,
    pub in_get_input_idle_calls: usize,
    pub in_destroyed: usize,
    pub in_manager_destroyed: usize,
    pub in_destroyed_after_manager: usize,
    ksi_managers: Vec<ZwpKeyboardShortcutsInhibitManagerV1>,
    ksi_inhibitors: HashMap<ObjectId, ZwpKeyboardShortcutsInhibitorV1>,
    pub ksi_created: usize,
    pub ksi_destroyed: usize,
    pub ksi_manager_destroyed: usize,
    pub ksi_destroyed_after_surface: usize,
    pub ksi_already_inhibited_errors: usize,
    sb_proxies: Vec<XdgSystemBellV1>,
    pub sb_rings: Vec<Option<ObjectId>>,
    pub sb_destroyed: usize,
    pw_proxies: Vec<WpPointerWarpV1>,
    pub pw_warps: Vec<HostPointerWarpRecord>,
    pub pw_destroyed: usize,
    toplevel_tag_proxies: Vec<XdgToplevelTagManagerV1>,
    pub toplevel_tag_sets: Vec<(ObjectId, String)>,
    pub toplevel_description_sets: Vec<(ObjectId, String)>,
    pub toplevel_tag_manager_destroyed: usize,
    xdg_dialog_proxies: Vec<XdgWmDialogV1>,
    xdg_dialogs: HashMap<ObjectId, XdgDialogV1>,
    pub xdg_dialog_bind_count: usize,
    pub xdg_dialog_created: usize,
    pub xdg_dialog_destroyed: usize,
    pub xdg_dialog_manager_destroyed: usize,
    pub xdg_dialog_destroyed_after_toplevel: usize,
    pub xdg_dialog_already_used_errors: usize,
    pub xdg_dialog_events: Vec<(
        ObjectId,
        wprs_protocol::serialization::xdg_shell::DialogHint,
    )>,
    xdg_session_manager_proxies: Vec<XdgSessionManagerV1>,
    xx_session_manager_proxies: Vec<XxSessionManagerV1>,
    next_xdg_session_seq: u64,
    xdg_sessions_persisted: HashMap<String, MockHostPersistedSession>,
    xdg_sessions_active: HashMap<ObjectId, MockHostActiveSession>,
    xdg_toplevel_sessions: HashMap<ObjectId, MockHostActiveToplevelSession>,
    xdg_toplevel_session_by_surface: HashMap<ObjectId, ObjectId>,
    pub defer_xdg_session_reply: bool,
    deferred_xdg_session_replies: Vec<(MockHostSessionResource, Option<String>)>,
    pub xdg_session_manager_bind_count: usize,
    pub xdg_session_manager_destroyed: usize,
    pub xx_session_manager_bind_count: usize,
    pub xx_session_manager_destroyed: usize,
    pub xdg_session_created_count: usize,
    pub xdg_session_restored_count: usize,
    pub xdg_session_replaced_count: usize,
    pub xdg_session_destroyed_count: usize,
    pub xdg_session_removed_count: usize,
    pub xdg_toplevel_session_created_count: usize,
    pub xdg_toplevel_session_restored_event_count: usize,
    pub xdg_toplevel_session_destroyed_count: usize,
    pub xx_toplevel_session_removed_names: Vec<String>,
    pub xdg_session_get_calls: Vec<(xdg_session_manager_v1::Reason, Option<String>)>,
    pub xdg_session_add_toplevel_calls: Vec<(String, bool)>,
    pub xdg_session_restore_toplevel_calls: Vec<(String, bool)>,
    pub xdg_session_remove_toplevel_calls: Vec<String>,
    pub xdg_toplevel_session_rename_calls: Vec<(String, String)>,
    pub xdg_session_in_use_errors: usize,
    pub xdg_session_invalid_session_id_errors: usize,
    pub xdg_session_invalid_reason_errors: usize,
    pub xdg_session_name_in_use_errors: usize,
    pub xdg_session_already_mapped_errors: usize,
    pub xdg_session_invalid_name_errors: usize,
    pub xdg_session_already_added_errors: usize,
    pub xdg_toplevel_session_destroyed_after_toplevel: usize,
    pub xdg_session_requests_on_inert: usize,
    xdg_toplevel_drag_proxies: Vec<XdgToplevelDragManagerV1>,
    xdg_toplevel_drags: HashMap<ObjectId, MockHostXdgToplevelDragEntry>,
    xdg_toplevel_drag_used_sources: HashSet<ObjectId>,
    pub xdg_toplevel_drag_bind_count: usize,
    pub xdg_toplevel_drag_created: usize,
    pub xdg_toplevel_drag_destroyed: usize,
    pub xdg_toplevel_drag_manager_destroyed: usize,
    pub xdg_toplevel_drag_invalid_source_errors: usize,
    pub xdg_toplevel_drag_toplevel_attached_errors: usize,
    pub xdg_toplevel_drag_ongoing_drag_errors: usize,
    pub xdg_toplevel_drag_attaches: Vec<HostXdgToplevelDragAttachRecord>,
    pub client_dnd_started_count: usize,
    tablet_managers: Vec<ZwpTabletManagerV2>,
    tablet_seats: Vec<ZwpTabletSeatV2>,
    pub tablet_cursor_requests: Vec<(u32, Option<ObjectId>, i32, i32)>,
    pub tablet_feedback_requests: Vec<HostTabletFeedbackRecord>,
    pub tablet_manager_destroyed: usize,
    pub tablet_seat_destroyed: usize,
    pub tablet_destroyed: usize,
    pub tablet_tool_destroyed: usize,
    pub tablet_pad_destroyed: usize,
    pub tablet_pad_group_destroyed: usize,
    pub tablet_pad_ring_destroyed: usize,
    pub tablet_pad_strip_destroyed: usize,
    pub tablet_pad_dial_destroyed: usize,
    pub last_pointer_enter_serial: Option<u32>,
    pub last_pointer_button_serial: Option<u32>,
    pub cursor_events: Vec<HostCursorEvent>,
    pub surfaces: HashMap<ObjectId, HostSurfaceRecord>,
    pub buffer_commit_order: Vec<ObjectId>,
    pub toplevels: Vec<ToplevelSurface>,
    pub popups: Vec<PopupSurface>,
    pub decorated_surfaces: HashSet<ObjectId>,
    pub default_decoration_mode: XdgDecorationMode,
    pub fullscreen_requests: Vec<(ObjectId, Option<String>, bool)>,
    toplevel_outputs: HashMap<ObjectId, String>,
    pub requested_decoration_modes: HashMap<ObjectId, XdgDecorationMode>,
    pub popup_reposition_requests: Vec<(ObjectId, Rectangle<i32, Logical>, u32)>,
    pub move_requests: Vec<(ObjectId, u32)>,
    pub popup_grabs: Vec<(ObjectId, u32)>,
    pub client_clipboard_mimes: Option<Vec<String>>,
    pub client_primary_mimes: Option<Vec<String>>,
    active_client_clipboard_source: Option<ObjectId>,
    active_client_primary_source: Option<ObjectId>,
    clipboard_new_selection_seq: u64,
    primary_new_selection_seq: u64,
    pub client_clipboard_set_count: usize,
    pub client_primary_set_count: usize,
    pub dc_ext_set_count: usize,
    pub dc_wlr_set_count: usize,
    pub dc_device_destroy_count: usize,
    pub last_dnd_drop_validated: Option<bool>,

    ext_dc_devices: Vec<ExtDataControlDeviceV1>,
    wlr_dc_devices: Vec<ZwlrDataControlDeviceV1>,
    dc_clipboard: Option<MockHostDcSelection>,
    dc_primary: Option<MockHostDcSelection>,

    active_dnd: Option<ActiveHostDnd>,
    active_writers: Vec<AsyncPipeWriter>,
    withhold_frame_callbacks: bool,
    held_frame_callbacks: Vec<WlCallback>,
    protocol_monitor: LiveProtocolMonitor,
}

impl MockHostState {
    fn send_toplevel_configure_tracked(&mut self, toplevel: &ToplevelSurface) -> Serial {
        let serial = toplevel.send_configure();
        self.protocol_monitor
            .on_send_xdg_configure(toplevel.wl_surface(), serial);
        serial
    }

    fn send_popup_configure_tracked(&mut self, popup: &PopupSurface) -> Serial {
        let serial = popup
            .send_configure()
            .expect("Popup configure should succeed.");
        self.protocol_monitor
            .on_send_xdg_configure(popup.wl_surface(), serial);
        serial
    }

    fn send_popup_repositioned_tracked(&mut self, popup: &PopupSurface, token: u32) -> Serial {
        let serial = popup.send_repositioned(token);
        self.protocol_monitor
            .on_send_xdg_configure(popup.wl_surface(), serial);
        serial
    }

    fn now_input_time(&self) -> InputTime {
        InputTime::from_millis(self.start_time.elapsed().as_millis() as u32)
    }

    fn snapshot_committed_tree(&mut self, root: &WlSurface) {
        let now_ms = self.start_time.elapsed().as_millis() as u32;
        let mut subtree = Vec::new();
        compositor::with_surface_tree_downward(
            root,
            (),
            |_, _, _| TraversalAction::DoChildren(()),
            |surface, _, _| subtree.push(surface.clone()),
            |_, _, _| true,
        );

        for surface in &subtree {
            let z_order = collect_direct_z_order(surface);
            let is_subsurface = compositor::get_parent(surface).is_some();
            let sync = is_subsurface.then(|| compositor::is_sync_subsurface(surface));
            compositor::with_states(surface, |surface_data| {
                let record = self.surfaces.entry(surface.id()).or_default();
                if let Some(pending_icon) = self.pending_toplevel_icons.remove(&surface.id()) {
                    record.toplevel_icon = pending_icon;
                }
                record.z_order = z_order;
                record.subsurface_sync = sync;

                if surface_data.cached_state.has::<SubsurfaceCachedState>() {
                    let loc = surface_data
                        .cached_state
                        .get::<SubsurfaceCachedState>()
                        .current()
                        .location;
                    record.subsurface_location = Some((loc.x, loc.y));
                }

                if surface_data.cached_state.has::<ViewportCachedState>() {
                    let mut vp_guard = surface_data.cached_state.get::<ViewportCachedState>();
                    let vp = vp_guard.current();
                    record.viewport_src = vp.src;
                    record.viewport_dst = vp.dst;
                }

                if surface_data
                    .cached_state
                    .has::<ContentTypeSurfaceCachedState>()
                {
                    record.has_content_type_state = true;
                    record.content_type = ContentType::from_smithay(
                        *surface_data
                            .cached_state
                            .get::<ContentTypeSurfaceCachedState>()
                            .current()
                            .content_type(),
                    );
                }

                if surface_data
                    .cached_state
                    .has::<AlphaModifierSurfaceCachedState>()
                {
                    record.has_alpha_modifier_state = true;
                    record.alpha_multiplier = surface_data
                        .cached_state
                        .get::<AlphaModifierSurfaceCachedState>()
                        .current()
                        .multiplier();
                }

                if surface_data
                    .cached_state
                    .has::<BackgroundEffectSurfaceCachedState>()
                {
                    record.has_background_effect_state = true;
                    record.blur_region = surface_data
                        .cached_state
                        .get::<BackgroundEffectSurfaceCachedState>()
                        .current()
                        .blur_region
                        .as_ref()
                        .map(Region::from_smithay);
                }

                let mut attrs_guard = surface_data.cached_state.get::<SurfaceAttributes>();
                let attrs = attrs_guard.current();
                record.input_region = attrs.input_region.as_ref().map(Region::from_smithay);
                record.buffer_scale = attrs.buffer_scale;

                match attrs.buffer.take() {
                    Some(BufferAssignment::NewBuffer(new_buf)) => {
                        record.commit_count += 1;
                        self.buffer_commit_order.push(surface.id());
                        let buffer_damage: Vec<Rectangle<i32, BufferCoords>> = attrs
                            .damage
                            .drain(..)
                            .filter_map(|dmg| match dmg {
                                Damage::Buffer(rect) => Some(rect),
                                Damage::Surface(_) => None,
                            })
                            .collect();
                        let pending_acq = record.pending_syncobj_acquire.take();
                        let pending_rel = record.pending_syncobj_release.take();
                        if let Ok(spb) = single_pixel_buffer::get_single_pixel_buffer(&new_buf) {
                            if self.active_syncobj_surfaces.contains(&surface.id()) {
                                self.syncobj_protocol_violations += 1;
                            }
                            record.single_pixel_buffer = Some(HostSinglePixelSnapshot {
                                color: SinglePixelBuffer::from_smithay(spb),
                                commit_count: record.commit_count,
                                buffer_damage,
                            });
                            record.buffer = None;
                            record.dmabuf_buffer = None;
                        } else if let Ok(dmabuf) = get_dmabuf(&new_buf) {
                            let has_sync_surf =
                                self.active_syncobj_surfaces.contains(&surface.id());
                            if has_sync_surf && (pending_acq.is_none() || pending_rel.is_none()) {
                                self.syncobj_protocol_violations += 1;
                            }
                            let size = dmabuf.size();
                            let fmt = dmabuf.format();
                            let read_cap = (size.w.max(0) as usize)
                                .saturating_mul(size.h.max(0) as usize)
                                .saturating_mul(4)
                                .min(64 * 1024);
                            let mut plane0_bytes = vec![0u8; read_cap];
                            if let (Some(fd), Some(offset)) =
                                (dmabuf.handles().next(), dmabuf.offsets().next())
                            {
                                let n = uio::pread(fd, &mut plane0_bytes, i64::from(offset))
                                    .unwrap_or(0);
                                plane0_bytes.truncate(n);
                            } else {
                                plane0_bytes.clear();
                            }
                            record.dmabuf_buffer = Some(HostDmabufSnapshot {
                                width: size.w,
                                height: size.h,
                                fourcc: fmt.code as u32,
                                modifier: u64::from(fmt.modifier),
                                plane0_bytes,
                                acquire_point: pending_acq.map(|(_, p)| p),
                                release_point: pending_rel.map(|(_, p)| p),
                                acquire_timeline_ino: pending_acq.map(|(ino, _)| ino),
                                release_timeline_ino: pending_rel.map(|(ino, _)| ino),
                                commit_count: record.commit_count,
                                buffer_damage,
                            });
                            record.buffer = None;
                            record.single_pixel_buffer = None;
                        } else {
                            if self.active_syncobj_surfaces.contains(&surface.id()) {
                                self.syncobj_protocol_violations += 1;
                            }
                            let snap =
                                snapshot_shm_buffer(&new_buf, record.commit_count, buffer_damage);
                            record.buffer = Some(snap);
                            record.single_pixel_buffer = None;
                            record.dmabuf_buffer = None;
                        }
                        if let Some(prev) = record.active_buffer.replace(new_buf)
                            && Some(&prev) != record.active_buffer.as_ref()
                        {
                            prev.release();
                        }
                    },
                    Some(BufferAssignment::Removed) => {
                        attrs.damage.clear();
                        if let Some(prev) = record.active_buffer.take() {
                            prev.release();
                        }
                        record.buffer = None;
                        record.single_pixel_buffer = None;
                        record.dmabuf_buffer = None;
                        record.pending_syncobj_acquire = None;
                        record.pending_syncobj_release = None;
                        for entry in self.xdg_toplevel_drags.values_mut() {
                            if entry.attached_surface.as_ref() == Some(&surface.id()) {
                                entry.attached_surface = None;
                            }
                        }
                    },
                    None => {},
                }

                if surface_data.cached_state.has::<SurfaceCachedState>() {
                    let mut xdg_guard = surface_data.cached_state.get::<SurfaceCachedState>();
                    let xdg_state = xdg_guard.current();
                    if record.active_buffer.is_none() {
                        if let Some(geom) = xdg_state.geometry {
                            record.window_geometry_on_bufferless_commit = Some(geom);
                        }
                        if self.ignore_unmapped_window_geometry {
                            xdg_state.geometry = None;
                        }
                    }
                    record.window_geometry = xdg_state.geometry;
                }

                if self.withhold_frame_callbacks {
                    self.held_frame_callbacks.append(&mut attrs.frame_callbacks);
                } else {
                    for callback in attrs.frame_callbacks.drain(..) {
                        callback.done(now_ms);
                    }
                }
            });
        }
    }

    fn output_by_name(&self, name: &str) -> Option<&Output> {
        if self.default_output.0.name() == name {
            return Some(&self.default_output.0);
        }
        self.extra_outputs
            .iter()
            .find(|(output, _)| output.name() == name)
            .map(|(output, _)| output)
    }

    fn output_size_for_surface(&self, surface_id: &ObjectId) -> Option<Size<i32, Logical>> {
        let output = self
            .toplevel_outputs
            .get(surface_id)
            .and_then(|name| self.output_by_name(name))
            .unwrap_or(&self.default_output.0);
        output
            .current_mode()
            .map(|mode| (mode.size.w, mode.size.h).into())
    }

    fn assign_toplevel_output(&mut self, surface: &WlSurface, output_name: String) {
        let surface_id = surface.id();
        let prev_name = self
            .toplevel_outputs
            .insert(surface_id, output_name.clone());
        if prev_name.as_deref() != Some(output_name.as_str()) {
            if let Some(prev) = prev_name
                .as_deref()
                .and_then(|name| self.output_by_name(name))
            {
                prev.leave(surface);
            }
            if let Some(next) = self.output_by_name(&output_name) {
                next.enter(surface);
            }
        }
    }

    fn send_initial_configure_if_needed(&mut self, surface: &WlSurface) {
        if let Some(toplevel) = self
            .toplevels
            .iter()
            .find(|tl| tl.wl_surface() == surface)
            .cloned()
            && !toplevel.is_initial_configure_sent()
        {
            if let Some(ts_id) = self
                .xdg_toplevel_session_by_surface
                .get(&surface.id())
                .cloned()
                && let Some((session_id, name, resource)) =
                    self.xdg_toplevel_sessions.get_mut(&ts_id).and_then(|ts| {
                        if !ts.inert && ts.restored_on_initial_configure {
                            ts.restored_on_initial_configure = false;
                            Some((ts.session_id.clone(), ts.name.clone(), ts.resource.clone()))
                        } else {
                            None
                        }
                    })
            {
                if let Some(saved) = self
                    .xdg_sessions_persisted
                    .get(&session_id)
                    .and_then(|session| session.toplevels.get(&name))
                    .cloned()
                {
                    if let Some(output_name) = saved.restored_output_name.clone() {
                        self.assign_toplevel_output(surface, output_name);
                    }
                    let restored_output_size = self.output_size_for_surface(&surface.id());
                    toplevel.with_pending_state(|state| {
                        if let Some((w, h)) = saved.restored_size {
                            state.size = Some((w, h).into());
                        }
                        if saved.restored_maximized {
                            state.states.set(xdg_toplevel::State::Maximized);
                        }
                        if saved.override_fullscreen_on_restore {
                            state.states.unset(xdg_toplevel::State::Fullscreen);
                        } else if state.states.contains(xdg_toplevel::State::Fullscreen)
                            && let Some(size) = restored_output_size
                        {
                            state.size = Some(size);
                        }
                    });
                }
                resource.restored(toplevel.xdg_toplevel());
                self.xdg_toplevel_session_restored_event_count += 1;
            }
            if !self.toplevel_outputs.contains_key(&surface.id()) {
                self.toplevel_outputs
                    .insert(surface.id(), self.default_output.0.name());
            }
            let requested = self.requested_decoration_modes.get(&surface.id()).copied();
            let default_mode = self.default_decoration_mode;
            let initial_bounds = self.initial_toplevel_bounds;
            toplevel.with_pending_state(|state| {
                if state.decoration_mode.is_none() {
                    state.decoration_mode = Some(requested.unwrap_or(default_mode));
                }
                if state.bounds.is_none() {
                    state.bounds = initial_bounds.map(Into::into);
                }
            });
            self.send_toplevel_configure_tracked(&toplevel);
        }

        if let Some(popup) = self
            .popups
            .iter()
            .find(|p| p.wl_surface() == surface)
            .cloned()
            && !popup.is_initial_configure_sent()
        {
            self.send_popup_configure_tracked(&popup);
        }
    }

    fn poll_transfers(&mut self) {
        if let Some(active) = &self.active_dnd {
            let sends = mem::take(&mut active.inner.lock().unwrap().pending_sends);
            for (_mime, fd) in sends {
                self.active_writers
                    .push(AsyncPipeWriter::new(fd, active.payload.clone()));
            }
        }
        self.active_writers.retain_mut(|writer| !writer.poll());
    }

    fn send_ext_dc_selection(
        dh: &DisplayHandle,
        device: &ExtDataControlDeviceV1,
        kind: SelectionKind,
        selection: Option<&MockHostDcSelection>,
    ) {
        let Some(sel) = selection else {
            match kind {
                SelectionKind::Clipboard => device.selection(None),
                SelectionKind::Primary => device.primary_selection(None),
            }
            return;
        };
        let Ok(client) = dh.get_client(device.id()) else {
            return;
        };
        let Ok(offer) =
            client.create_resource::<ExtDataControlOfferV1, _, Self>(dh, 1, sel.offer_data())
        else {
            return;
        };
        device.data_offer(&offer);
        for mime in sel.mime_types() {
            offer.offer(mime);
        }
        match kind {
            SelectionKind::Clipboard => device.selection(Some(&offer)),
            SelectionKind::Primary => device.primary_selection(Some(&offer)),
        }
    }

    fn send_wlr_dc_selection(
        dh: &DisplayHandle,
        device: &ZwlrDataControlDeviceV1,
        kind: SelectionKind,
        selection: Option<&MockHostDcSelection>,
    ) {
        if kind == SelectionKind::Primary
            && device.version() < zwlr_data_control_device_v1::EVT_PRIMARY_SELECTION_SINCE
        {
            return;
        }
        let Some(sel) = selection else {
            match kind {
                SelectionKind::Clipboard => device.selection(None),
                SelectionKind::Primary => device.primary_selection(None),
            }
            return;
        };
        let Ok(client) = dh.get_client(device.id()) else {
            return;
        };
        let Ok(offer) =
            client.create_resource::<ZwlrDataControlOfferV1, _, Self>(dh, 1, sel.offer_data())
        else {
            return;
        };
        device.data_offer(&offer);
        for mime in sel.mime_types() {
            offer.offer(mime);
        }
        match kind {
            SelectionKind::Clipboard => device.selection(Some(&offer)),
            SelectionKind::Primary => device.primary_selection(Some(&offer)),
        }
    }

    fn broadcast_dc_selection(&mut self, kind: SelectionKind) {
        let sel = match kind {
            SelectionKind::Clipboard => self.dc_clipboard.clone(),
            SelectionKind::Primary => self.dc_primary.clone(),
        };
        self.ext_dc_devices.retain(Resource::is_alive);
        for dev in &self.ext_dc_devices {
            Self::send_ext_dc_selection(&self.dh, dev, kind, sel.as_ref());
        }
        self.wlr_dc_devices.retain(Resource::is_alive);
        for dev in &self.wlr_dc_devices {
            Self::send_wlr_dc_selection(&self.dh, dev, kind, sel.as_ref());
        }
    }

    fn set_dc_client_selection(&mut self, kind: SelectionKind, source: Option<MockHostDcSource>) {
        let slot = match kind {
            SelectionKind::Clipboard => &mut self.dc_clipboard,
            SelectionKind::Primary => &mut self.dc_primary,
        };
        let prev = mem::replace(slot, source.clone().map(MockHostDcSelection::Client));
        if let Some(MockHostDcSelection::Client(old)) = prev
            && Some(&old) != source.as_ref()
            && old.is_alive()
        {
            old.cancelled();
        }
        let mimes = source.as_ref().map(MockHostDcSource::mime_types);
        let source_id = source.as_ref().map(|s| match s {
            MockHostDcSource::Ext(r) => r.id(),
            MockHostDcSource::Wlr(r) => r.id(),
        });
        match kind {
            SelectionKind::Clipboard => {
                if mimes.is_some() {
                    self.client_clipboard_set_count += 1;
                }
                self.client_clipboard_mimes = mimes;
                self.active_client_clipboard_source = source_id;
            },
            SelectionKind::Primary => {
                if mimes.is_some() {
                    self.client_primary_set_count += 1;
                }
                self.client_primary_mimes = mimes;
                self.active_client_primary_source = source_id;
            },
        }
        match source {
            Some(MockHostDcSource::Ext(_)) => self.dc_ext_set_count += 1,
            Some(MockHostDcSource::Wlr(_)) => self.dc_wlr_set_count += 1,
            None => {},
        }
        // Echo selection back onto data-control devices just like a real Wayland
        // compositor so `wprsc`'s `_wprs_marker` echo suppression is tested E2E.
        self.broadcast_dc_selection(kind);
    }
}

impl CompositorHandler for MockHostState {
    fn compositor_state(&mut self) -> &mut CompositorState {
        &mut self.compositor_state
    }

    fn client_compositor_state<'a>(&self, client: &'a Client) -> &'a CompositorClientState {
        &client
            .get_data::<MockClientData>()
            .expect("Mock host client missing MockClientData.")
            .compositor_state
    }

    fn new_surface(&mut self, surface: &WlSurface) {
        self.created_surfaces += 1;
        self.surfaces.entry(surface.id()).or_default();
        self.protocol_monitor.on_new_surface(surface);
    }

    fn commit(&mut self, surface: &WlSurface) {
        self.surfaces
            .entry(surface.id())
            .or_default()
            .total_commit_count += 1;
        if let Some(constraint) = self.pc_constraints.get_mut(&surface.id()) {
            if let Some(pending_region) = constraint.pending_region.take() {
                constraint.committed_region = pending_region;
            }
            if let Some(pending_hint) = constraint.pending_cursor_position_hint.take() {
                constraint.committed_cursor_position_hint = Some(pending_hint);
            }
        }
        // TODO(smithay): Drop this once upstream Smithay commits direct desync
        // children's `SubsurfaceCachedState` on parent `wl_surface.commit()`
        // per the `wl_subsurface.set_position` specification.
        for child in compositor::get_children(surface) {
            if !compositor::is_sync_subsurface(&child) {
                compositor::with_states(&child, |child_data| {
                    if child_data.cached_state.has::<SubsurfaceCachedState>() {
                        let mut guard = child_data.cached_state.get::<SubsurfaceCachedState>();
                        let loc = guard.pending().location;
                        guard.current().location = loc;
                    }
                });
            }
        }
        self.snapshot_committed_tree(surface);
        self.send_initial_configure_if_needed(surface);
        if let Some(feedbacks) = self.pending_presentation_feedbacks.remove(&surface.id()) {
            let ts = clock_gettime(ClockId::CLOCK_MONOTONIC)
                .expect("CLOCK_MONOTONIC clock_gettime must succeed");
            let tv_sec = u64::try_from(ts.tv_sec()).unwrap_or(0);
            let tv_nsec = u32::try_from(ts.tv_nsec()).unwrap_or(0);
            let mode_refresh_ns = self
                .default_output
                .0
                .current_mode()
                .and_then(|m| u32::try_from(m.refresh).ok())
                .filter(|&mhz| mhz > 0)
                .map_or(16_666_667, |mhz| {
                    ((1_000_000_000_000u64 + u64::from(mhz) / 2) / u64::from(mhz)) as u32
                });
            let refresh_ns = self
                .host_presentation_refresh_override
                .unwrap_or(mode_refresh_ns);
            self.host_presentation_seq = self.host_presentation_seq.saturating_add(1);
            let seq = self.host_presentation_seq;
            for fb in feedbacks {
                if let Some(client) = fb.client() {
                    for wl_out in self.default_output.0.client_outputs(&client) {
                        fb.sync_output(&wl_out);
                    }
                }
                fb.presented(
                    (tv_sec >> 32) as u32,
                    tv_sec as u32,
                    tv_nsec,
                    refresh_ns,
                    (seq >> 32) as u32,
                    seq as u32,
                    wp_presentation_feedback::Kind::Vsync,
                );
                self.host_presentation_feedback_count += 1;
            }
        }
    }

    fn destroyed(&mut self, surface: &WlSurface) {
        for entry in self.xdg_toplevel_drags.values_mut() {
            if entry.attached_surface.as_ref() == Some(&surface.id()) {
                entry.attached_surface = None;
            }
        }
        if self.pc_constraints.remove(&surface.id()).is_some() {
            self.pc_destroyed_after_surface += 1;
        }
        if self.ii_active.remove(&surface.id()).is_some_and(|n| n > 0) {
            self.ii_destroyed_after_surface += 1;
        }
        if self.ksi_inhibitors.remove(&surface.id()).is_some() {
            self.ksi_destroyed_after_surface += 1;
        }
        if self.active_syncobj_surfaces.remove(&surface.id()) {
            self.syncobj_surface_destroyed_after_surface += 1;
        }
        if let Some(record) = self.surfaces.remove(&surface.id())
            && let Some(prev) = record.active_buffer
            && prev.is_alive()
        {
            prev.release();
        }
        self.decorated_surfaces.remove(&surface.id());
        self.requested_decoration_modes.remove(&surface.id());
        self.pending_toplevel_icons.remove(&surface.id());
    }
}

impl BufferHandler for MockHostState {
    fn buffer_destroyed(&mut self, buffer: &WlBuffer) {
        if single_pixel_buffer::get_single_pixel_buffer(buffer).is_ok() {
            self.single_pixel_buffers_destroyed += 1;
        }
        if get_dmabuf(buffer).is_ok() {
            self.dmabuf_buffers_destroyed += 1;
        }
        if self
            .active_icon_buffers
            .get(&buffer.id())
            .copied()
            .unwrap_or(0)
            > 0
        {
            self.toplevel_icon_buffer_destroyed_before_icon += 1;
        }
    }
}

impl FractionalScaleHandler for MockHostState {
    fn new_fractional_scale(&mut self, surface: WlSurface) {
        self.fractional_scale_created_count += 1;
        self.surfaces
            .entry(surface.id())
            .or_default()
            .has_fractional_scale = true;
        if let Some(scale) = self.initial_fractional_scale {
            compositor::with_states(&surface, |states| {
                fractional_scale::with_fractional_scale(states, |fs| {
                    fs.set_preferred_scale(scale);
                });
            });
        }
    }
}

impl ShmHandler for MockHostState {
    fn shm_state(&self) -> &ShmState {
        &self.shm_state
    }
}

impl DmabufHandler for MockHostState {
    fn dmabuf_state(&mut self) -> &mut DmabufState {
        &mut self.dmabuf_state
    }

    fn dmabuf_imported(
        &mut self,
        _global: &DmabufGlobal,
        _dmabuf: Dmabuf,
        notifier: ImportNotifier,
    ) {
        self.dmabuf_buffers_imported += 1;
        let _ = notifier.successful::<Self>();
    }

    fn new_surface_feedback(
        &mut self,
        surface: &WlSurface,
        _global: &DmabufGlobal,
    ) -> Option<DmabufFeedback> {
        self.surface_dmabuf_feedback_subscriptions += 1;
        self.surface_dmabuf_feedback_overrides
            .get(&surface.id())
            .cloned()
    }
}

struct MockSyncobjTimelineData {
    _fd: OwnedFd,
    ino: u64,
}

struct MockSyncobjSurfaceData {
    surface_id: ObjectId,
}

impl GlobalDispatch<WpLinuxDrmSyncobjManagerV1, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<WpLinuxDrmSyncobjManagerV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<WpLinuxDrmSyncobjManagerV1, ()> for MockHostState {
    fn request(
        state: &mut Self,
        client: &Client,
        _resource: &WpLinuxDrmSyncobjManagerV1,
        request: wp_linux_drm_syncobj_manager_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            wp_linux_drm_syncobj_manager_v1::Request::GetSurface { id, surface } => {
                state.active_syncobj_surfaces.insert(surface.id());
                state.syncobj_surfaces_created += 1;
                let res = data_init.init(
                    id,
                    MockSyncobjSurfaceData {
                        surface_id: surface.id(),
                    },
                );
                state
                    .protocol_monitor
                    .on_syncobj_get_surface(client.id(), res.id(), &surface.id());
            },
            wp_linux_drm_syncobj_manager_v1::Request::ImportTimeline { id, fd } => {
                let ino = stat::fstat(&fd).map_or(0, |st| st.st_ino);
                state.syncobj_timelines_imported += 1;
                data_init.init(id, MockSyncobjTimelineData { _fd: fd, ino });
            },
            wp_linux_drm_syncobj_manager_v1::Request::Destroy => {},
            _ => {},
        }
    }
}

impl Dispatch<WpLinuxDrmSyncobjSurfaceV1, MockSyncobjSurfaceData> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &WpLinuxDrmSyncobjSurfaceV1,
        request: wp_linux_drm_syncobj_surface_v1::Request,
        data: &MockSyncobjSurfaceData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            wp_linux_drm_syncobj_surface_v1::Request::SetAcquirePoint {
                timeline,
                point_hi,
                point_lo,
            } => {
                let ino = timeline
                    .data::<MockSyncobjTimelineData>()
                    .map_or(0, |d| d.ino);
                let point = (u64::from(point_hi) << 32) | u64::from(point_lo);
                state.protocol_monitor.on_syncobj_set_acquire_point(
                    &resource.id(),
                    &timeline.id(),
                    ino,
                    point,
                );
                state
                    .surfaces
                    .entry(data.surface_id.clone())
                    .or_default()
                    .pending_syncobj_acquire = Some((ino, point));
            },
            wp_linux_drm_syncobj_surface_v1::Request::SetReleasePoint {
                timeline,
                point_hi,
                point_lo,
            } => {
                let ino = timeline
                    .data::<MockSyncobjTimelineData>()
                    .map_or(0, |d| d.ino);
                let point = (u64::from(point_hi) << 32) | u64::from(point_lo);
                state.protocol_monitor.on_syncobj_set_release_point(
                    &resource.id(),
                    &timeline.id(),
                    ino,
                    point,
                );
                state
                    .surfaces
                    .entry(data.surface_id.clone())
                    .or_default()
                    .pending_syncobj_release = Some((ino, point));
            },
            wp_linux_drm_syncobj_surface_v1::Request::Destroy => {
                state
                    .protocol_monitor
                    .on_syncobj_destroy_surface(&resource.id());
                state.active_syncobj_surfaces.remove(&data.surface_id);
                state.syncobj_surfaces_destroyed += 1;
            },
            _ => {},
        }
    }

    fn destroyed(
        state: &mut Self,
        _client: ClientId,
        resource: &WpLinuxDrmSyncobjSurfaceV1,
        _data: &MockSyncobjSurfaceData,
    ) {
        state
            .protocol_monitor
            .on_syncobj_destroy_surface(&resource.id());
    }
}

impl Dispatch<WpLinuxDrmSyncobjTimelineV1, MockSyncobjTimelineData> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &WpLinuxDrmSyncobjTimelineV1,
        request: wp_linux_drm_syncobj_timeline_v1::Request,
        _data: &MockSyncobjTimelineData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if matches!(request, wp_linux_drm_syncobj_timeline_v1::Request::Destroy) {
            state.syncobj_timelines_destroyed += 1;
        }
    }
}

impl XdgShellHandler for MockHostState {
    fn xdg_shell_state(&mut self) -> &mut XdgShellState {
        &mut self.xdg_shell_state
    }

    fn new_toplevel(&mut self, surface: ToplevelSurface) {
        self.toplevels.push(surface);
    }

    fn new_popup(&mut self, surface: PopupSurface, positioner: PositionerState) {
        surface.with_pending_state(|state| {
            state.geometry = positioner.get_geometry();
        });
        self.popups.push(surface);
    }

    fn move_request(&mut self, surface: ToplevelSurface, _seat: WlSeat, serial: Serial) {
        self.move_requests
            .push((surface.wl_surface().id(), serial.into()));
    }

    fn maximize_request(&mut self, surface: ToplevelSurface) {
        self.send_toplevel_configure_tracked(&surface);
    }

    fn fullscreen_request(&mut self, surface: ToplevelSurface, output: Option<WlOutput>) {
        let wl_surface = surface.wl_surface().clone();
        let surface_id = wl_surface.id();
        let requested_output = output
            .as_ref()
            .and_then(|wl_out| Output::from_resource(wl_out).map(|out| out.name()));
        self.fullscreen_requests
            .push((surface_id.clone(), requested_output.clone(), true));
        if let Some(output_name) = requested_output {
            self.assign_toplevel_output(&wl_surface, output_name);
        }
        let target_size = self.output_size_for_surface(&surface_id);
        surface.with_pending_state(|state| {
            state.states.set(xdg_toplevel::State::Fullscreen);
            if let Some(size) = target_size {
                state.size = Some(size);
            }
        });
        if surface.is_initial_configure_sent() {
            self.send_toplevel_configure_tracked(&surface);
        }
    }

    fn unfullscreen_request(&mut self, surface: ToplevelSurface) {
        let surface_id = surface.wl_surface().id();
        self.fullscreen_requests.push((surface_id, None, false));
        surface.with_pending_state(|state| {
            state.states.unset(xdg_toplevel::State::Fullscreen);
            state.size = None;
        });
        if surface.is_initial_configure_sent() {
            self.send_toplevel_configure_tracked(&surface);
        }
    }

    fn grab(&mut self, surface: PopupSurface, _seat: WlSeat, serial: Serial) {
        self.popup_grabs
            .push((surface.wl_surface().id(), serial.into()));
    }

    fn reposition_request(
        &mut self,
        surface: PopupSurface,
        positioner: PositionerState,
        token: u32,
    ) {
        let geometry = positioner.get_geometry();
        surface.with_pending_state(|state| {
            state.positioner = positioner;
            state.geometry = geometry;
        });
        self.popup_reposition_requests
            .push((surface.wl_surface().id(), geometry, token));
        self.send_popup_repositioned_tracked(&surface, token);
    }

    fn toplevel_destroyed(&mut self, surface: ToplevelSurface) {
        let surface_id = surface.wl_surface().id();
        if self.xdg_dialogs.contains_key(&surface_id) {
            self.xdg_dialog_destroyed_after_toplevel += 1;
        }
        if let Some(ts_id) = self.xdg_toplevel_session_by_surface.remove(&surface_id)
            && self.xdg_toplevel_sessions.contains_key(&ts_id)
        {
            self.xdg_toplevel_session_destroyed_after_toplevel += 1;
        }
        for entry in self.xdg_toplevel_drags.values_mut() {
            if entry.attached_surface.as_ref() == Some(&surface_id) {
                entry.attached_surface = None;
            }
        }
        self.toplevel_outputs.remove(&surface_id);
        self.toplevels.retain(|tl| tl != &surface);
    }

    fn popup_destroyed(&mut self, surface: PopupSurface) {
        self.popups.retain(|p| p != &surface);
    }
}

impl XdgDecorationHandler for MockHostState {
    fn new_decoration(&mut self, toplevel: ToplevelSurface) {
        self.decorated_surfaces.insert(toplevel.wl_surface().id());
        if toplevel.is_initial_configure_sent() {
            let default_mode = self.default_decoration_mode;
            toplevel.with_pending_state(|state| {
                state.decoration_mode.get_or_insert(default_mode);
            });
            self.send_toplevel_configure_tracked(&toplevel);
        }
    }

    fn request_mode(&mut self, toplevel: ToplevelSurface, mode: XdgDecorationMode) {
        self.requested_decoration_modes
            .insert(toplevel.wl_surface().id(), mode);
        toplevel.with_pending_state(|state| {
            state.decoration_mode = Some(mode);
        });
        if toplevel.is_initial_configure_sent() {
            self.send_toplevel_configure_tracked(&toplevel);
        }
    }

    fn unset_mode(&mut self, toplevel: ToplevelSurface) {
        self.requested_decoration_modes
            .remove(&toplevel.wl_surface().id());
        let default_mode = self.default_decoration_mode;
        toplevel.with_pending_state(|state| {
            state.decoration_mode = Some(default_mode);
        });
        if toplevel.is_initial_configure_sent() {
            self.send_toplevel_configure_tracked(&toplevel);
        }
    }

    fn decoration_destroyed(&mut self, toplevel: ToplevelSurface) {
        self.decorated_surfaces.remove(&toplevel.wl_surface().id());
        self.requested_decoration_modes
            .remove(&toplevel.wl_surface().id());
    }
}

impl SeatHandler for MockHostState {
    type KeyboardFocus = WlSurface;
    type PointerFocus = WlSurface;
    type TouchFocus = WlSurface;

    fn seat_state(&mut self) -> &mut SeatState<Self> {
        &mut self.seat_state
    }

    fn cursor_image(&mut self, _seat: &Seat<Self>, image: CursorImageStatus) {
        let event = match image {
            CursorImageStatus::Hidden => HostCursorEvent::Hidden,
            CursorImageStatus::Named(icon) => HostCursorEvent::Named(icon),
            CursorImageStatus::Surface(surface) => {
                let hotspot = compositor::with_states(&surface, |states| {
                    states
                        .data_map
                        .get::<CursorImageSurfaceData>()
                        .map_or((0, 0).into(), |data| data.lock().unwrap().hotspot)
                });
                HostCursorEvent::Surface {
                    surface_id: surface.id(),
                    hotspot,
                }
            },
        };
        self.cursor_events.push(event);
    }
}

impl TabletSeatHandler for MockHostState {
    type ToolFocus = WlSurface;
}

impl PointerConstraintsHandler for MockHostState {}

impl OutputHandler for MockHostState {}

impl SelectionHandler for MockHostState {
    type SelectionUserData = Vec<u8>;

    fn new_selection(
        &mut self,
        ty: SelectionTarget,
        source: Option<SelectionSource>,
        _seat: Seat<Self>,
    ) {
        let mimes = source.map(|s| s.mime_types());
        match ty {
            SelectionTarget::Clipboard => {
                self.clipboard_new_selection_seq += 1;
                if mimes.is_some() {
                    self.client_clipboard_set_count += 1;
                }
                self.client_clipboard_mimes = mimes;
            },
            SelectionTarget::Primary => {
                self.primary_new_selection_seq += 1;
                if mimes.is_some() {
                    self.client_primary_set_count += 1;
                }
                self.client_primary_mimes = mimes;
            },
        }
    }

    fn send_selection(
        &mut self,
        _ty: SelectionTarget,
        _mime_type: String,
        fd: OwnedFd,
        _seat: Seat<Self>,
        user_data: &Self::SelectionUserData,
    ) {
        self.active_writers
            .push(AsyncPipeWriter::new(fd, user_data.clone()));
    }
}

impl DataDeviceHandler for MockHostState {
    fn data_device_state(&mut self) -> &mut DataDeviceState {
        &mut self.data_device_state
    }
}

impl WaylandDndGrabHandler for MockHostState {
    fn dnd_requested<S: DndSource>(
        &mut self,
        source: S,
        _icon: Option<WlSurface>,
        seat: Seat<Self>,
        serial: Serial,
        type_: DndGrabType,
    ) {
        if type_ == DndGrabType::Pointer
            && let Some(pointer) = seat.get_pointer()
            && let Some(start_data) = pointer.grab_start_data()
        {
            self.client_dnd_started_count += 1;
            for entry in self.xdg_toplevel_drags.values_mut() {
                if !entry.active && !entry.ended && entry.data_source.is_alive() {
                    entry.active = true;
                }
            }
            let before_focus = pointer.current_focus();
            let grab = DnDGrab::new_pointer(&self.dh, start_data, source, seat);
            pointer.set_grab(self, grab, serial, Focus::Clear);
            let after_focus = pointer.current_focus();
            self.protocol_monitor
                .on_pointer_focus_transition(before_focus.as_ref(), after_focus.as_ref());
        } else {
            source.cancel();
        }
    }
}

impl DndGrabHandler for MockHostState {
    fn dropped(
        &mut self,
        _target: Option<DndTarget<'_, Self>>,
        validated: bool,
        _seat: Seat<Self>,
        _location: smithay::utils::Point<f64, Logical>,
    ) {
        self.last_dnd_drop_validated = Some(validated);
        // Keep `self.active_dnd` alive across drop so `poll_transfers` can
        // still satisfy post-drop `wl_data_offer.receive` requests, while
        // marking the pointer drag grab itself ended.
        if let Some(active) = &mut self.active_dnd {
            active.grab_active = false;
        }
        for entry in self.xdg_toplevel_drags.values_mut() {
            if entry.active {
                entry.active = false;
                entry.ended = true;
                entry.attached_surface = None;
            }
        }
    }

    fn cancelled(&mut self, _seat: Seat<Self>, _location: smithay::utils::Point<f64, Logical>) {
        self.active_dnd = None;
        for entry in self.xdg_toplevel_drags.values_mut() {
            if entry.active {
                entry.active = false;
                entry.ended = true;
                entry.attached_surface = None;
            }
        }
    }
}

impl PrimarySelectionHandler for MockHostState {
    fn primary_selection_state(&mut self) -> &mut PrimarySelectionState {
        &mut self.primary_selection_state
    }
}

impl GlobalDispatch<ExtDataControlManagerV1, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<ExtDataControlManagerV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<ExtDataControlManagerV1, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &ExtDataControlManagerV1,
        request: ext_data_control_manager_v1::Request,
        _data: &(),
        dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            ext_data_control_manager_v1::Request::CreateDataSource { id } => {
                data_init.init(id, MockDcSourceData::new());
            },
            ext_data_control_manager_v1::Request::GetDataDevice { id, .. } => {
                let device = data_init.init(id, ());
                Self::send_ext_dc_selection(
                    dh,
                    &device,
                    SelectionKind::Clipboard,
                    state.dc_clipboard.as_ref(),
                );
                Self::send_ext_dc_selection(
                    dh,
                    &device,
                    SelectionKind::Primary,
                    state.dc_primary.as_ref(),
                );
                state.ext_dc_devices.push(device);
            },
            ext_data_control_manager_v1::Request::Destroy => {},
            _ => {},
        }
    }
}

impl Dispatch<ExtDataControlSourceV1, MockDcSourceData> for MockHostState {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &ExtDataControlSourceV1,
        request: ext_data_control_source_v1::Request,
        data: &MockDcSourceData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            ext_data_control_source_v1::Request::Offer { mime_type } => {
                data.mime_types.lock().unwrap().push(mime_type);
            },
            ext_data_control_source_v1::Request::Destroy => {
                data.alive.store(false, Ordering::Release);
            },
            _ => {},
        }
    }

    fn destroyed(
        state: &mut Self,
        _client: ClientId,
        resource: &ExtDataControlSourceV1,
        data: &MockDcSourceData,
    ) {
        data.alive.store(false, Ordering::Release);
        let id = resource.id();
        if state.active_client_clipboard_source.as_ref() == Some(&id) {
            state.active_client_clipboard_source = None;
            state.dc_clipboard = None;
        }
        if state.active_client_primary_source.as_ref() == Some(&id) {
            state.active_client_primary_source = None;
            state.dc_primary = None;
        }
    }
}

impl Dispatch<ExtDataControlDeviceV1, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &ExtDataControlDeviceV1,
        request: ext_data_control_device_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            ext_data_control_device_v1::Request::SetSelection { source } => {
                state.set_dc_client_selection(
                    SelectionKind::Clipboard,
                    source.map(MockHostDcSource::Ext),
                );
            },
            ext_data_control_device_v1::Request::SetPrimarySelection { source } => {
                state.set_dc_client_selection(
                    SelectionKind::Primary,
                    source.map(MockHostDcSource::Ext),
                );
            },
            ext_data_control_device_v1::Request::Destroy => {
                state.dc_device_destroy_count += 1;
                state.ext_dc_devices.retain(|d| d != resource);
            },
            _ => {},
        }
    }
}

impl Dispatch<ExtDataControlOfferV1, MockHostDcOfferData> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &ExtDataControlOfferV1,
        request: ext_data_control_offer_v1::Request,
        data: &MockHostDcOfferData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if let ext_data_control_offer_v1::Request::Receive { mime_type, fd } = request {
            match data {
                MockHostDcOfferData::HostPayload(bytes) => {
                    state
                        .active_writers
                        .push(AsyncPipeWriter::new(fd, bytes.clone()));
                },
                MockHostDcOfferData::ClientSource(src) => {
                    if src.is_alive() {
                        src.send(mime_type, fd);
                    }
                },
            }
        }
    }
}

impl GlobalDispatch<ZwlrDataControlManagerV1, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<ZwlrDataControlManagerV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<ZwlrDataControlManagerV1, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &ZwlrDataControlManagerV1,
        request: zwlr_data_control_manager_v1::Request,
        _data: &(),
        dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            zwlr_data_control_manager_v1::Request::CreateDataSource { id } => {
                data_init.init(id, MockDcSourceData::new());
            },
            zwlr_data_control_manager_v1::Request::GetDataDevice { id, .. } => {
                let device = data_init.init(id, ());
                Self::send_wlr_dc_selection(
                    dh,
                    &device,
                    SelectionKind::Clipboard,
                    state.dc_clipboard.as_ref(),
                );
                Self::send_wlr_dc_selection(
                    dh,
                    &device,
                    SelectionKind::Primary,
                    state.dc_primary.as_ref(),
                );
                state.wlr_dc_devices.push(device);
            },
            zwlr_data_control_manager_v1::Request::Destroy => {},
            _ => {},
        }
    }
}

impl Dispatch<ZwlrDataControlSourceV1, MockDcSourceData> for MockHostState {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &ZwlrDataControlSourceV1,
        request: zwlr_data_control_source_v1::Request,
        data: &MockDcSourceData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            zwlr_data_control_source_v1::Request::Offer { mime_type } => {
                data.mime_types.lock().unwrap().push(mime_type);
            },
            zwlr_data_control_source_v1::Request::Destroy => {
                data.alive.store(false, Ordering::Release);
            },
            _ => {},
        }
    }

    fn destroyed(
        state: &mut Self,
        _client: ClientId,
        resource: &ZwlrDataControlSourceV1,
        data: &MockDcSourceData,
    ) {
        data.alive.store(false, Ordering::Release);
        let id = resource.id();
        if state.active_client_clipboard_source.as_ref() == Some(&id) {
            state.active_client_clipboard_source = None;
            state.dc_clipboard = None;
        }
        if state.active_client_primary_source.as_ref() == Some(&id) {
            state.active_client_primary_source = None;
            state.dc_primary = None;
        }
    }
}

impl Dispatch<ZwlrDataControlDeviceV1, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &ZwlrDataControlDeviceV1,
        request: zwlr_data_control_device_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            zwlr_data_control_device_v1::Request::SetSelection { source } => {
                state.set_dc_client_selection(
                    SelectionKind::Clipboard,
                    source.map(MockHostDcSource::Wlr),
                );
            },
            zwlr_data_control_device_v1::Request::SetPrimarySelection { source } => {
                if resource.version()
                    >= zwlr_data_control_device_v1::REQ_SET_PRIMARY_SELECTION_SINCE
                {
                    state.set_dc_client_selection(
                        SelectionKind::Primary,
                        source.map(MockHostDcSource::Wlr),
                    );
                }
            },
            zwlr_data_control_device_v1::Request::Destroy => {
                state.dc_device_destroy_count += 1;
                state.wlr_dc_devices.retain(|d| d != resource);
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwlrDataControlOfferV1, MockHostDcOfferData> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &ZwlrDataControlOfferV1,
        request: zwlr_data_control_offer_v1::Request,
        data: &MockHostDcOfferData,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if let zwlr_data_control_offer_v1::Request::Receive { mime_type, fd } = request {
            match data {
                MockHostDcOfferData::HostPayload(bytes) => {
                    state
                        .active_writers
                        .push(AsyncPipeWriter::new(fd, bytes.clone()));
                },
                MockHostDcOfferData::ClientSource(src) => {
                    if src.is_alive() {
                        src.send(mime_type, fd);
                    }
                },
            }
        }
    }
}

impl GlobalDispatch<XdgToplevelIconManagerV1, Vec<i32>> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<XdgToplevelIconManagerV1>,
        sizes: &Vec<i32>,
        data_init: &mut DataInit<'_, Self>,
    ) {
        let mgr = data_init.init(resource, ());
        for &size in sizes {
            mgr.icon_size(size);
        }
        mgr.done();
    }
}

impl Dispatch<XdgToplevelIconManagerV1, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &XdgToplevelIconManagerV1,
        request: xdg_toplevel_icon_manager_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            xdg_toplevel_icon_manager_v1::Request::CreateIcon { id } => {
                state.toplevel_icon_created += 1;
                data_init.init(id, Mutex::new(MockHostToplevelIconData::default()));
            },
            xdg_toplevel_icon_manager_v1::Request::SetIcon { toplevel, icon } => {
                let surface_id = state
                    .xdg_shell_state
                    .get_toplevel(&toplevel)
                    .expect("MockHost set_icon received unknown xdg_toplevel.")
                    .wl_surface()
                    .id();
                let snapshot = icon.and_then(|icon| {
                    let mut guard = icon
                        .data::<Mutex<MockHostToplevelIconData>>()
                        .expect("Missing MockHostToplevelIconData.")
                        .lock()
                        .unwrap();
                    guard.immutable = true;
                    let icon = ToplevelIcon {
                        name: guard.name.clone(),
                        buffers: guard.buffers.iter().map(|(_, b)| b.clone()).collect(),
                    };
                    (!icon.is_empty()).then_some(icon)
                });
                state.toplevel_icon_set_count += 1;
                state.pending_toplevel_icons.insert(surface_id, snapshot);
            },
            xdg_toplevel_icon_manager_v1::Request::Destroy => {
                state.toplevel_icon_manager_destroyed += 1;
            },
            _ => {},
        }
    }
}

impl Dispatch<XdgToplevelIconV1, Mutex<MockHostToplevelIconData>> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &XdgToplevelIconV1,
        request: xdg_toplevel_icon_v1::Request,
        data: &Mutex<MockHostToplevelIconData>,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            xdg_toplevel_icon_v1::Request::SetName { icon_name } => {
                let mut guard = data.lock().unwrap();
                assert!(
                    !guard.immutable,
                    "MockHost received set_name on immutable icon."
                );
                guard.name = Some(icon_name);
            },
            xdg_toplevel_icon_v1::Request::AddBuffer { buffer, scale } => {
                let icon_buf = compositor_utils::with_buffer_contents(&buffer, |ptr, spec| {
                    assert!(
                        spec.width > 0 && spec.width == spec.height,
                        "MockHost icon buffer must be a positive square: {spec:?}",
                    );
                    assert!(
                        scale > 0 && spec.width % scale == 0,
                        "MockHost icon scale {scale} must evenly divide width {}",
                        spec.width,
                    );
                    let size = usize::try_from(spec.width).expect("Positive icon size.");
                    let stride = usize::try_from(spec.stride).expect("Non-negative stride.");
                    let row_bytes = size * 4;
                    let mut raw = vec![0u8; ptr.len()];
                    ptr.copy_to_nonoverlapping(&mut raw);
                    let mut packed = Vec::with_capacity(size * row_bytes);
                    for y in 0..size {
                        let start = y * stride;
                        packed.extend_from_slice(&raw[start..start + row_bytes]);
                    }
                    let format = BufferFormat::try_from_smithay(spec.format)
                        .expect("MockHost icon buffer must use ARGB8888 or XRGB8888.");
                    ToplevelIconBuffer {
                        size: spec.width as u32,
                        scale: scale as u32,
                        format,
                        data: packed,
                    }
                })
                .expect("MockHost failed to read wl_shm icon buffer.");

                let buf_id = buffer.id();
                let mut guard = data.lock().unwrap();
                assert!(
                    !guard.immutable,
                    "MockHost received add_buffer on immutable icon."
                );
                if let Some(existing) = guard
                    .buffers
                    .iter_mut()
                    .find(|(_, b)| b.size == icon_buf.size && b.scale == icon_buf.scale)
                {
                    let old_id = mem::replace(&mut existing.0, buf_id.clone());
                    existing.1 = icon_buf;
                    if let Some(count) = state.active_icon_buffers.get_mut(&old_id) {
                        *count = count.saturating_sub(1);
                    }
                } else {
                    guard.buffers.push((buf_id.clone(), icon_buf));
                }
                *state.active_icon_buffers.entry(buf_id).or_default() += 1;
            },
            xdg_toplevel_icon_v1::Request::Destroy => {
                state.toplevel_icon_destroyed += 1;
                for (buf_id, _) in data.lock().unwrap().buffers.drain(..) {
                    if let Some(count) = state.active_icon_buffers.get_mut(&buf_id) {
                        *count = count.saturating_sub(1);
                    }
                }
            },
            _ => {},
        }
    }
}

impl GlobalDispatch<XdgActivationV1, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<XdgActivationV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<XdgActivationV1, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &XdgActivationV1,
        request: xdg_activation_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            xdg_activation_v1::Request::GetActivationToken { id } => {
                state.activation_tokens_created += 1;
                data_init.init(id, Mutex::new(MockHostActivationTokenData::default()));
            },
            xdg_activation_v1::Request::Activate { token, surface } => {
                state.activation_requests.push((token, surface.id()));
            },
            xdg_activation_v1::Request::Destroy => {
                state.activation_manager_destroyed += 1;
            },
            _ => {},
        }
    }
}

impl Dispatch<XdgActivationTokenV1, Mutex<MockHostActivationTokenData>> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &XdgActivationTokenV1,
        request: xdg_activation_token_v1::Request,
        data: &Mutex<MockHostActivationTokenData>,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            xdg_activation_token_v1::Request::SetSerial { serial, seat } => {
                assert!(
                    Seat::<Self>::from_resource(&seat).is_some_and(|s| s == state.seat),
                    "MockHost xdg_activation_token_v1.set_serial received unknown seat.",
                );
                let mut guard = data.lock().unwrap();
                assert!(
                    !guard.committed,
                    "MockHost received set_serial after commit.",
                );
                guard.serial = Some(serial);
            },
            xdg_activation_token_v1::Request::SetSurface { surface } => {
                let mut guard = data.lock().unwrap();
                assert!(
                    !guard.committed,
                    "MockHost received set_surface after commit.",
                );
                guard.surface_id = Some(surface.id());
            },
            xdg_activation_token_v1::Request::SetAppId { app_id } => {
                let mut guard = data.lock().unwrap();
                assert!(
                    !guard.committed,
                    "MockHost received set_app_id after commit.",
                );
                guard.app_id = Some(app_id);
            },
            xdg_activation_token_v1::Request::Commit => {
                let (serial, surface_id, app_id) = {
                    let mut guard = data.lock().unwrap();
                    assert!(!guard.committed, "MockHost received commit after commit.");
                    guard.committed = true;
                    (guard.serial, guard.surface_id.clone(), guard.app_id.clone())
                };
                state.next_activation_token_seq += 1;
                let token = format!("host-tok-{}", state.next_activation_token_seq);
                state
                    .activation_token_commits
                    .push(MockHostActivationTokenCommit {
                        token: token.clone(),
                        serial,
                        surface_id,
                        app_id,
                    });
                if state.hold_activation_tokens {
                    state
                        .pending_activation_tokens
                        .push((resource.clone(), token));
                } else {
                    resource.done(token);
                }
            },
            xdg_activation_token_v1::Request::Destroy => {
                state.activation_tokens_destroyed += 1;
            },
            _ => {},
        }
    }
}

impl GlobalDispatch<ZwpPointerGesturesV1, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<ZwpPointerGesturesV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<ZwpPointerGesturesV1, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &ZwpPointerGesturesV1,
        request: zwp_pointer_gestures_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            zwp_pointer_gestures_v1::Request::GetSwipeGesture { id, .. } => {
                state.pg_swipe_created += 1;
                state.pg_swipes.push(data_init.init(id, ()));
            },
            zwp_pointer_gestures_v1::Request::GetPinchGesture { id, .. } => {
                state.pg_pinch_created += 1;
                state.pg_pinches.push(data_init.init(id, ()));
            },
            zwp_pointer_gestures_v1::Request::GetHoldGesture { id, .. } => {
                state.pg_hold_created += 1;
                state.pg_holds.push(data_init.init(id, ()));
            },
            zwp_pointer_gestures_v1::Request::Release => {
                state.pg_manager_released += 1;
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpPointerGestureSwipeV1, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &ZwpPointerGestureSwipeV1,
        request: zwp_pointer_gesture_swipe_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if matches!(request, zwp_pointer_gesture_swipe_v1::Request::Destroy) {
            state.pg_gestures_destroyed += 1;
            state.pg_swipes.retain(|g| g != resource);
        }
    }
}

impl Dispatch<ZwpPointerGesturePinchV1, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &ZwpPointerGesturePinchV1,
        request: zwp_pointer_gesture_pinch_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if matches!(request, zwp_pointer_gesture_pinch_v1::Request::Destroy) {
            state.pg_gestures_destroyed += 1;
            state.pg_pinches.retain(|g| g != resource);
        }
    }
}

impl Dispatch<ZwpPointerGestureHoldV1, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &ZwpPointerGestureHoldV1,
        request: zwp_pointer_gesture_hold_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if matches!(request, zwp_pointer_gesture_hold_v1::Request::Destroy) {
            state.pg_gestures_destroyed += 1;
            state.pg_holds.retain(|g| g != resource);
        }
    }
}

impl GlobalDispatch<ZwpRelativePointerManagerV1, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<ZwpRelativePointerManagerV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<ZwpRelativePointerManagerV1, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &ZwpRelativePointerManagerV1,
        request: zwp_relative_pointer_manager_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            zwp_relative_pointer_manager_v1::Request::GetRelativePointer { id, .. } => {
                state.rp_created += 1;
                state.rp_pointers.push(data_init.init(id, ()));
            },
            zwp_relative_pointer_manager_v1::Request::Destroy => {
                state.rp_manager_destroyed += 1;
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpRelativePointerV1, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &ZwpRelativePointerV1,
        request: zwp_relative_pointer_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if matches!(request, zwp_relative_pointer_v1::Request::Destroy) {
            state.rp_destroyed += 1;
            state.rp_pointers.retain(|rp| rp != resource);
        }
    }
}

impl GlobalDispatch<ZwpPointerConstraintsV1, ()> for MockHostState {
    fn bind(
        state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<ZwpPointerConstraintsV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        state.pc_managers.push(data_init.init(resource, ()));
    }
}

impl Dispatch<ZwpPointerConstraintsV1, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &ZwpPointerConstraintsV1,
        request: zwp_pointer_constraints_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            zwp_pointer_constraints_v1::Request::LockPointer {
                id,
                surface,
                region,
                lifetime,
                ..
            } => {
                let surface_id = surface.id();
                if state.pc_constraints.contains_key(&surface_id) {
                    state.pc_already_constrained_errors += 1;
                    resource.post_error(
                        zwp_pointer_constraints_v1::Error::AlreadyConstrained,
                        "Surface already has a pointer constraint.",
                    );
                    data_init.init(id, surface_id);
                    return;
                }
                let lifetime = match lifetime {
                    WEnum::Value(val) => PointerConstraintLifetime::try_from_smithay(val).unwrap(),
                    WEnum::Unknown(raw) => panic!("Unknown pointer constraint lifetime {raw}"),
                };
                let region = region
                    .as_ref()
                    .map(|r| Region::from_smithay(&compositor::get_region_attributes(r)));
                let locked = data_init.init(id, surface_id.clone());
                state.pc_created += 1;
                state.pc_constraints.insert(
                    surface_id.clone(),
                    HostPointerConstraintRecord {
                        surface_id,
                        kind: PointerConstraintKind::Locked,
                        lifetime,
                        active: false,
                        committed_region: region,
                        pending_region: None,
                        committed_cursor_position_hint: None,
                        pending_cursor_position_hint: None,
                        locked_resource: Some(locked),
                        confined_resource: None,
                    },
                );
            },
            zwp_pointer_constraints_v1::Request::ConfinePointer {
                id,
                surface,
                region,
                lifetime,
                ..
            } => {
                let surface_id = surface.id();
                if state.pc_constraints.contains_key(&surface_id) {
                    state.pc_already_constrained_errors += 1;
                    resource.post_error(
                        zwp_pointer_constraints_v1::Error::AlreadyConstrained,
                        "Surface already has a pointer constraint.",
                    );
                    data_init.init(id, surface_id);
                    return;
                }
                let lifetime = match lifetime {
                    WEnum::Value(val) => PointerConstraintLifetime::try_from_smithay(val).unwrap(),
                    WEnum::Unknown(raw) => panic!("Unknown pointer constraint lifetime {raw}"),
                };
                let region = region
                    .as_ref()
                    .map(|r| Region::from_smithay(&compositor::get_region_attributes(r)));
                let confined = data_init.init(id, surface_id.clone());
                state.pc_created += 1;
                state.pc_constraints.insert(
                    surface_id.clone(),
                    HostPointerConstraintRecord {
                        surface_id,
                        kind: PointerConstraintKind::Confined,
                        lifetime,
                        active: false,
                        committed_region: region,
                        pending_region: None,
                        committed_cursor_position_hint: None,
                        pending_cursor_position_hint: None,
                        locked_resource: None,
                        confined_resource: Some(confined),
                    },
                );
            },
            zwp_pointer_constraints_v1::Request::Destroy => {
                state.pc_manager_destroyed += 1;
                state.pc_managers.retain(|mgr| mgr != resource);
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpLockedPointerV1, ObjectId> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &ZwpLockedPointerV1,
        request: zwp_locked_pointer_v1::Request,
        surface_id: &ObjectId,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            zwp_locked_pointer_v1::Request::SetRegion { region } => {
                if let Some(rec) = state.pc_constraints.get_mut(surface_id)
                    && rec.locked_resource.as_ref() == Some(resource)
                {
                    let region = region
                        .as_ref()
                        .map(|r| Region::from_smithay(&compositor::get_region_attributes(r)));
                    rec.pending_region = Some(region);
                }
            },
            zwp_locked_pointer_v1::Request::SetCursorPositionHint {
                surface_x,
                surface_y,
            } => {
                if let Some(rec) = state.pc_constraints.get_mut(surface_id)
                    && rec.locked_resource.as_ref() == Some(resource)
                {
                    rec.pending_cursor_position_hint = Some((surface_x, surface_y));
                }
            },
            zwp_locked_pointer_v1::Request::Destroy => {
                state.pc_destroyed += 1;
                if state
                    .pc_constraints
                    .get(surface_id)
                    .is_some_and(|rec| rec.locked_resource.as_ref() == Some(resource))
                {
                    state.pc_constraints.remove(surface_id);
                }
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpConfinedPointerV1, ObjectId> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &ZwpConfinedPointerV1,
        request: zwp_confined_pointer_v1::Request,
        surface_id: &ObjectId,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            zwp_confined_pointer_v1::Request::SetRegion { region } => {
                if let Some(rec) = state.pc_constraints.get_mut(surface_id)
                    && rec.confined_resource.as_ref() == Some(resource)
                {
                    let region = region
                        .as_ref()
                        .map(|r| Region::from_smithay(&compositor::get_region_attributes(r)));
                    rec.pending_region = Some(region);
                }
            },
            zwp_confined_pointer_v1::Request::Destroy => {
                state.pc_destroyed += 1;
                if state
                    .pc_constraints
                    .get(surface_id)
                    .is_some_and(|rec| rec.confined_resource.as_ref() == Some(resource))
                {
                    state.pc_constraints.remove(surface_id);
                }
            },
            _ => {},
        }
    }
}

impl GlobalDispatch<ZwpTextInputManagerV3, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<ZwpTextInputManagerV3>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<ZwpTextInputManagerV3, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &ZwpTextInputManagerV3,
        request: zwp_text_input_manager_v3::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            zwp_text_input_manager_v3::Request::GetTextInput { id, .. } => {
                state.ti_created += 1;
                state
                    .ti_proxies
                    .push(data_init.init(id, Mutex::new(MockHostTextInputData::default())));
            },
            zwp_text_input_manager_v3::Request::Destroy => {
                state.ti_manager_destroyed += 1;
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpTextInputV3, Mutex<MockHostTextInputData>> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &ZwpTextInputV3,
        request: zwp_text_input_v3::Request,
        data: &Mutex<MockHostTextInputData>,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            zwp_text_input_v3::Request::Enable => {
                state.ti_enable_calls += 1;
                let mut d = data.lock().unwrap();
                d.pending_enable = true;
                d.pending_disable = false;
                d.pending_surrounding_text = None;
                d.pending_text_change_cause = None;
                d.pending_content_type = None;
                d.pending_cursor_rectangle = None;
            },
            zwp_text_input_v3::Request::Disable => {
                state.ti_disable_calls += 1;
                let mut d = data.lock().unwrap();
                d.pending_enable = false;
                d.pending_disable = true;
                d.pending_surrounding_text = None;
                d.pending_text_change_cause = None;
                d.pending_content_type = None;
                d.pending_cursor_rectangle = None;
            },
            zwp_text_input_v3::Request::SetSurroundingText {
                text,
                cursor,
                anchor,
            } => {
                let mut d = data.lock().unwrap();
                d.pending_surrounding_text = Some(TextInputSurroundingText {
                    text,
                    cursor: u32::try_from(cursor).expect("Non-negative cursor offset."),
                    anchor: u32::try_from(anchor).expect("Non-negative anchor offset."),
                });
            },
            zwp_text_input_v3::Request::SetTextChangeCause {
                cause: WEnum::Value(val),
            } => {
                data.lock().unwrap().pending_text_change_cause =
                    Some(TextInputChangeCause::from_smithay(val));
            },
            zwp_text_input_v3::Request::SetContentType {
                hint,
                purpose: WEnum::Value(purpose),
            } => {
                data.lock().unwrap().pending_content_type = Some(TextInputContentType {
                    hint: hint.into(),
                    purpose: TextInputContentPurpose::from_smithay(purpose),
                });
            },
            zwp_text_input_v3::Request::SetCursorRectangle {
                x,
                y,
                width,
                height,
            } => {
                data.lock().unwrap().pending_cursor_rectangle = Some(WireRectangle {
                    loc: (x, y).into(),
                    size: (width, height).into(),
                });
            },
            zwp_text_input_v3::Request::Commit => {
                let record = {
                    let mut d = data.lock().unwrap();
                    d.commit_serial = d.commit_serial.wrapping_add(1);
                    let enable_called = mem::take(&mut d.pending_enable);
                    let disable_called = mem::take(&mut d.pending_disable);
                    if enable_called {
                        d.enabled = true;
                    } else if disable_called {
                        d.enabled = false;
                    }
                    HostTextInputCommitRecord {
                        commit_serial: d.commit_serial,
                        enabled: d.enabled,
                        enable_called,
                        disable_called,
                        surrounding_text: d.pending_surrounding_text.take(),
                        text_change_cause: d.pending_text_change_cause.take(),
                        content_type: d.pending_content_type.take(),
                        cursor_rectangle: d.pending_cursor_rectangle.take(),
                    }
                };
                state.ti_commits.push(record);
            },
            zwp_text_input_v3::Request::Destroy => {
                state.ti_destroyed += 1;
                state.ti_proxies.retain(|ti| ti != resource);
            },
            _ => {},
        }
    }
}

impl GlobalDispatch<ZwpIdleInhibitManagerV1, ()> for MockHostState {
    fn bind(
        state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<ZwpIdleInhibitManagerV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        let mgr = data_init.init(resource, ());
        state.ii_managers.push(mgr);
    }
}

impl Dispatch<ZwpIdleInhibitManagerV1, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &ZwpIdleInhibitManagerV1,
        request: zwp_idle_inhibit_manager_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            zwp_idle_inhibit_manager_v1::Request::CreateInhibitor { id, surface } => {
                let surface_id = surface.id();
                state.ii_created += 1;
                *state.ii_active.entry(surface_id.clone()).or_default() += 1;
                data_init.init(id, surface_id);
            },
            zwp_idle_inhibit_manager_v1::Request::Destroy => {
                state.ii_manager_destroyed += 1;
                state.ii_managers.retain(|mgr| mgr != resource);
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpIdleInhibitorV1, ObjectId> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &ZwpIdleInhibitorV1,
        request: zwp_idle_inhibitor_v1::Request,
        surface_id: &ObjectId,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if let zwp_idle_inhibitor_v1::Request::Destroy = request {
            state.ii_destroyed += 1;
            if let Some(count) = state.ii_active.get_mut(surface_id) {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    state.ii_active.remove(surface_id);
                }
            }
        }
    }
}

impl GlobalDispatch<ExtIdleNotifierV1, ()> for MockHostState {
    fn bind(
        state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<ExtIdleNotifierV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        let mgr = data_init.init(resource, ());
        state.in_managers.push(mgr);
    }
}

impl Dispatch<ExtIdleNotifierV1, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &ExtIdleNotifierV1,
        request: ext_idle_notifier_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            ext_idle_notifier_v1::Request::GetIdleNotification { id, timeout, .. } => {
                let key = IdleNotifyKey {
                    timeout_ms: timeout,
                    ignore_inhibitors: false,
                };
                state.in_get_idle_calls += 1;
                let notif = data_init.init(id, key);
                state.in_notifications.push((key, notif));
            },
            ext_idle_notifier_v1::Request::GetInputIdleNotification { id, timeout, .. } => {
                let key = IdleNotifyKey {
                    timeout_ms: timeout,
                    ignore_inhibitors: true,
                };
                state.in_get_input_idle_calls += 1;
                let notif = data_init.init(id, key);
                state.in_notifications.push((key, notif));
            },
            ext_idle_notifier_v1::Request::Destroy => {
                state.in_manager_destroyed += 1;
                state.in_managers.retain(|mgr| mgr != resource);
            },
            _ => {},
        }
    }
}

impl Dispatch<ExtIdleNotificationV1, IdleNotifyKey> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &ExtIdleNotificationV1,
        request: ext_idle_notification_v1::Request,
        _key: &IdleNotifyKey,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if let ext_idle_notification_v1::Request::Destroy = request {
            state.in_destroyed += 1;
            if !state
                .in_managers
                .iter()
                .any(|mgr| mgr.is_alive() && mgr.client() == resource.client())
            {
                state.in_destroyed_after_manager += 1;
            }
            state
                .in_notifications
                .retain(|(_, notif)| notif != resource);
        }
    }

    fn destroyed(
        state: &mut Self,
        _client_id: ClientId,
        resource: &ExtIdleNotificationV1,
        _key: &IdleNotifyKey,
    ) {
        state
            .in_notifications
            .retain(|(_, notif)| notif != resource);
    }
}

impl GlobalDispatch<ZwpKeyboardShortcutsInhibitManagerV1, ()> for MockHostState {
    fn bind(
        state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<ZwpKeyboardShortcutsInhibitManagerV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        let mgr = data_init.init(resource, ());
        state.ksi_managers.push(mgr);
    }
}

impl Dispatch<ZwpKeyboardShortcutsInhibitManagerV1, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &ZwpKeyboardShortcutsInhibitManagerV1,
        request: zwp_keyboard_shortcuts_inhibit_manager_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            zwp_keyboard_shortcuts_inhibit_manager_v1::Request::InhibitShortcuts {
                id,
                surface,
                ..
            } => {
                let surface_id = surface.id();
                if state
                    .ksi_inhibitors
                    .get(&surface_id)
                    .is_some_and(Resource::is_alive)
                {
                    state.ksi_already_inhibited_errors += 1;
                    resource.post_error(
                        zwp_keyboard_shortcuts_inhibit_manager_v1::Error::AlreadyInhibited,
                        "keyboard shortcuts already inhibited for surface",
                    );
                    data_init.init(id, surface_id);
                    return;
                }
                state.ksi_created += 1;
                let inhibitor = data_init.init(id, surface_id.clone());
                state.ksi_inhibitors.insert(surface_id, inhibitor);
            },
            zwp_keyboard_shortcuts_inhibit_manager_v1::Request::Destroy => {
                state.ksi_manager_destroyed += 1;
                state.ksi_managers.retain(|mgr| mgr != resource);
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpKeyboardShortcutsInhibitorV1, ObjectId> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &ZwpKeyboardShortcutsInhibitorV1,
        request: zwp_keyboard_shortcuts_inhibitor_v1::Request,
        surface_id: &ObjectId,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if let zwp_keyboard_shortcuts_inhibitor_v1::Request::Destroy = request {
            state.ksi_destroyed += 1;
            if state.ksi_inhibitors.get(surface_id) == Some(resource) {
                state.ksi_inhibitors.remove(surface_id);
            }
        }
    }
}

impl GlobalDispatch<XdgSystemBellV1, ()> for MockHostState {
    fn bind(
        state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<XdgSystemBellV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        let bell = data_init.init(resource, ());
        state.sb_proxies.push(bell);
    }
}

impl Dispatch<XdgSystemBellV1, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &XdgSystemBellV1,
        request: xdg_system_bell_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            xdg_system_bell_v1::Request::Ring { surface } => {
                state.sb_rings.push(surface.map(|s| s.id()));
            },
            xdg_system_bell_v1::Request::Destroy => {
                state.sb_destroyed += 1;
                state.sb_proxies.retain(|bell| bell != resource);
            },
            _ => {},
        }
    }
}

/// Recorded `wp_pointer_warp_v1.warp_pointer` request received by [`MockHost`].
#[derive(Debug, Clone, PartialEq)]
pub struct HostPointerWarpRecord {
    pub surface: ObjectId,
    pub pointer: ObjectId,
    pub x: f64,
    pub y: f64,
    pub serial: u32,
}

impl GlobalDispatch<WpPointerWarpV1, ()> for MockHostState {
    fn bind(
        state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<WpPointerWarpV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        let mgr = data_init.init(resource, ());
        state.pw_proxies.push(mgr);
    }
}

impl Dispatch<WpPointerWarpV1, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &WpPointerWarpV1,
        request: wp_pointer_warp_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            wp_pointer_warp_v1::Request::WarpPointer {
                surface,
                pointer,
                x,
                y,
                serial,
            } => {
                state.pw_warps.push(HostPointerWarpRecord {
                    surface: surface.id(),
                    pointer: pointer.id(),
                    x,
                    y,
                    serial,
                });
            },
            wp_pointer_warp_v1::Request::Destroy => {
                state.pw_destroyed += 1;
                state.pw_proxies.retain(|mgr| mgr != resource);
            },
            _ => {},
        }
    }
}

impl GlobalDispatch<XdgToplevelTagManagerV1, ()> for MockHostState {
    fn bind(
        state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<XdgToplevelTagManagerV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        let mgr = data_init.init(resource, ());
        state.toplevel_tag_proxies.push(mgr);
    }
}

impl Dispatch<XdgToplevelTagManagerV1, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &XdgToplevelTagManagerV1,
        request: xdg_toplevel_tag_manager_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            xdg_toplevel_tag_manager_v1::Request::SetToplevelTag { toplevel, tag } => {
                let surface_id = state
                    .xdg_shell_state
                    .get_toplevel(&toplevel)
                    .expect("MockHost set_toplevel_tag received unknown xdg_toplevel.")
                    .wl_surface()
                    .id();
                let record = state.surfaces.entry(surface_id.clone()).or_default();
                if record.commit_count == 0 {
                    record.tag_set_before_initial_commit = true;
                }
                record.toplevel_tag = (!tag.is_empty()).then(|| tag.clone());
                state.toplevel_tag_sets.push((surface_id, tag));
            },
            xdg_toplevel_tag_manager_v1::Request::SetToplevelDescription {
                toplevel,
                description,
            } => {
                let surface_id = state
                    .xdg_shell_state
                    .get_toplevel(&toplevel)
                    .expect("MockHost set_toplevel_description received unknown xdg_toplevel.")
                    .wl_surface()
                    .id();
                let record = state.surfaces.entry(surface_id.clone()).or_default();
                if record.commit_count == 0 {
                    record.description_set_before_initial_commit = true;
                }
                record.toplevel_description =
                    (!description.is_empty()).then(|| description.clone());
                state
                    .toplevel_description_sets
                    .push((surface_id, description));
            },
            xdg_toplevel_tag_manager_v1::Request::Destroy => {
                state.toplevel_tag_manager_destroyed += 1;
                state.toplevel_tag_proxies.retain(|mgr| mgr != resource);
            },
            _ => {},
        }
    }
}

impl GlobalDispatch<XdgToplevelDragManagerV1, ()> for MockHostState {
    fn bind(
        state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<XdgToplevelDragManagerV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        let mgr = data_init.init(resource, ());
        state.xdg_toplevel_drag_bind_count += 1;
        state.xdg_toplevel_drag_proxies.push(mgr);
    }
}

impl Dispatch<XdgToplevelDragManagerV1, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &XdgToplevelDragManagerV1,
        request: xdg_toplevel_drag_manager_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            xdg_toplevel_drag_manager_v1::Request::GetXdgToplevelDrag { id, data_source } => {
                let source_id = data_source.id();
                if !data_source.is_alive()
                    || !state.xdg_toplevel_drag_used_sources.insert(source_id)
                {
                    state.xdg_toplevel_drag_invalid_source_errors += 1;
                    resource.post_error(
                        xdg_toplevel_drag_manager_v1::Error::InvalidSource,
                        "wl_data_source already used or invalid for toplevel drag",
                    );
                    data_init.init(id, ());
                    return;
                }
                let drag = data_init.init(id, ());
                state.xdg_toplevel_drag_created += 1;
                state.xdg_toplevel_drags.insert(
                    drag.id(),
                    MockHostXdgToplevelDragEntry {
                        data_source,
                        active: false,
                        ended: false,
                        attached_surface: None,
                    },
                );
            },
            xdg_toplevel_drag_manager_v1::Request::Destroy => {
                state.xdg_toplevel_drag_manager_destroyed += 1;
                state
                    .xdg_toplevel_drag_proxies
                    .retain(|mgr| mgr != resource);
            },
            _ => {},
        }
    }
}

impl Dispatch<XdgToplevelDragV1, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &XdgToplevelDragV1,
        request: xdg_toplevel_drag_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            xdg_toplevel_drag_v1::Request::Attach {
                toplevel,
                x_offset,
                y_offset,
            } => {
                let surface_id = state
                    .xdg_shell_state
                    .get_toplevel(&toplevel)
                    .expect("MockHost xdg_toplevel_drag.attach received unknown xdg_toplevel.")
                    .wl_surface()
                    .id();
                let before_initial_commit = state
                    .surfaces
                    .get(&surface_id)
                    .is_none_or(|rec| rec.total_commit_count == 0);
                let Some(entry) = state.xdg_toplevel_drags.get_mut(&resource.id()) else {
                    return;
                };
                if entry.ended {
                    return;
                }
                if entry.attached_surface.is_some() {
                    state.xdg_toplevel_drag_toplevel_attached_errors += 1;
                    resource.post_error(
                        xdg_toplevel_drag_v1::Error::ToplevelAttached,
                        "A toplevel is already attached to this xdg_toplevel_drag_v1.",
                    );
                    return;
                }
                let before_start_drag = !entry.active;
                entry.attached_surface = Some(surface_id.clone());
                state
                    .xdg_toplevel_drag_attaches
                    .push(HostXdgToplevelDragAttachRecord {
                        surface_id,
                        x_offset,
                        y_offset,
                        before_initial_commit,
                        before_start_drag,
                    });
            },
            xdg_toplevel_drag_v1::Request::Destroy => {
                if let Some(entry) = state.xdg_toplevel_drags.remove(&resource.id()) {
                    if entry.active && entry.data_source.is_alive() {
                        state.xdg_toplevel_drag_ongoing_drag_errors += 1;
                        resource.post_error(
                            xdg_toplevel_drag_v1::Error::OngoingDrag,
                            "xdg_toplevel_drag_v1 destroyed while drag is ongoing.",
                        );
                    }
                    state.xdg_toplevel_drag_destroyed += 1;
                }
            },
            _ => {},
        }
    }

    fn destroyed(state: &mut Self, _client: ClientId, resource: &XdgToplevelDragV1, _data: &()) {
        state.xdg_toplevel_drags.remove(&resource.id());
    }
}

impl GlobalDispatch<XdgWmDialogV1, ()> for MockHostState {
    fn bind(
        state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<XdgWmDialogV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        let mgr = data_init.init(resource, ());
        state.xdg_dialog_bind_count += 1;
        state.xdg_dialog_proxies.push(mgr);
    }
}

impl Dispatch<XdgWmDialogV1, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &XdgWmDialogV1,
        request: xdg_wm_dialog_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        use wprs_protocol::serialization::xdg_shell::DialogHint;

        match request {
            xdg_wm_dialog_v1::Request::GetXdgDialog { id, toplevel } => {
                let surface_id = state
                    .xdg_shell_state
                    .get_toplevel(&toplevel)
                    .expect("MockHost get_xdg_dialog received unknown xdg_toplevel.")
                    .wl_surface()
                    .id();
                if state.xdg_dialogs.contains_key(&surface_id) {
                    state.xdg_dialog_already_used_errors += 1;
                    resource.post_error(
                        xdg_wm_dialog_v1::Error::AlreadyUsed,
                        "xdg_toplevel already has an xdg_dialog_v1",
                    );
                    data_init.init(id, surface_id);
                    return;
                }
                let dialog = data_init.init(id, surface_id.clone());
                state.xdg_dialog_created += 1;
                state.xdg_dialogs.insert(surface_id.clone(), dialog);
                let record = state.surfaces.entry(surface_id.clone()).or_default();
                if record.commit_count == 0 {
                    record.dialog_set_before_initial_commit = true;
                }
                record.dialog_hint = DialogHint::Dialog;
                state
                    .xdg_dialog_events
                    .push((surface_id, DialogHint::Dialog));
            },
            xdg_wm_dialog_v1::Request::Destroy => {
                state.xdg_dialog_manager_destroyed += 1;
                state.xdg_dialog_proxies.retain(|mgr| mgr != resource);
            },
            _ => {},
        }
    }
}

impl Dispatch<XdgDialogV1, ObjectId> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &XdgDialogV1,
        request: xdg_dialog_v1::Request,
        surface_id: &ObjectId,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        use wprs_protocol::serialization::xdg_shell::DialogHint;

        match request {
            xdg_dialog_v1::Request::SetModal => {
                let record = state.surfaces.entry(surface_id.clone()).or_default();
                if record.commit_count == 0 {
                    record.dialog_set_before_initial_commit = true;
                }
                record.dialog_hint = DialogHint::Modal;
                state
                    .xdg_dialog_events
                    .push((surface_id.clone(), DialogHint::Modal));
            },
            xdg_dialog_v1::Request::UnsetModal => {
                let record = state.surfaces.entry(surface_id.clone()).or_default();
                record.dialog_hint = DialogHint::Dialog;
                state
                    .xdg_dialog_events
                    .push((surface_id.clone(), DialogHint::Dialog));
            },
            xdg_dialog_v1::Request::Destroy => {
                if state.xdg_dialogs.get(surface_id) == Some(resource) {
                    state.xdg_dialogs.remove(surface_id);
                }
                state.xdg_dialog_destroyed += 1;
                if let Some(record) = state.surfaces.get_mut(surface_id) {
                    record.dialog_hint = DialogHint::None;
                }
                state
                    .xdg_dialog_events
                    .push((surface_id.clone(), DialogHint::None));
            },
            _ => {},
        }
    }

    fn destroyed(
        state: &mut Self,
        _client: ClientId,
        resource: &XdgDialogV1,
        surface_id: &ObjectId,
    ) {
        if state.xdg_dialogs.get(surface_id) == Some(resource) {
            state.xdg_dialogs.remove(surface_id);
        }
    }
}

impl GlobalDispatch<XdgSessionManagerV1, ()> for MockHostState {
    fn bind(
        state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<XdgSessionManagerV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        let mgr = data_init.init(resource, ());
        state.xdg_session_manager_bind_count += 1;
        state.xdg_session_manager_proxies.push(mgr);
    }
}

impl Dispatch<XdgSessionManagerV1, ()> for MockHostState {
    fn request(
        state: &mut Self,
        client: &Client,
        resource: &XdgSessionManagerV1,
        request: xdg_session_manager_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            xdg_session_manager_v1::Request::Destroy => {
                state.xdg_session_manager_destroyed += 1;
                state
                    .xdg_session_manager_proxies
                    .retain(|mgr| mgr != resource);
            },
            xdg_session_manager_v1::Request::GetSession {
                id,
                reason,
                session_id,
            } => {
                let reason_val = match reason {
                    WEnum::Value(val) => val,
                    WEnum::Unknown(_) => {
                        state.xdg_session_invalid_reason_errors += 1;
                        state.protocol_monitor.on_session_invalid_reason();
                        resource.post_error(
                            xdg_session_manager_v1::Error::InvalidReason,
                            "Invalid xdg_session_manager_v1 reason.",
                        );
                        data_init.init(id, ());
                        return;
                    },
                };
                if let Some(sid) = session_id.as_deref()
                    && !is_valid_mock_session_string(sid)
                {
                    state.xdg_session_invalid_session_id_errors += 1;
                    state.protocol_monitor.on_session_invalid_id();
                    resource.post_error(
                        xdg_session_manager_v1::Error::InvalidSessionId,
                        "Invalid xdg_session_manager_v1 session_id.",
                    );
                    data_init.init(id, ());
                    return;
                }
                state
                    .xdg_session_get_calls
                    .push((reason_val, session_id.clone()));

                let caller_client_id = client.id();
                if let Some(requested_sid) = session_id.as_deref() {
                    let conflicting_id = state.xdg_sessions_active.iter().find_map(|(oid, s)| {
                        (!s.inert && s.session_id == requested_sid)
                            .then_some((oid.clone(), s.client_id.clone()))
                    });
                    if let Some((conflict_oid, conflict_client)) = conflicting_id {
                        if conflict_client == caller_client_id {
                            state.xdg_session_in_use_errors += 1;
                            state
                                .protocol_monitor
                                .on_session_in_use_conflict(requested_sid);
                            resource.post_error(
                                xdg_session_manager_v1::Error::InUse,
                                "Session is already in use by this client.",
                            );
                            data_init.init(id, ());
                            return;
                        }
                        if let Some(old) = state.xdg_sessions_active.get_mut(&conflict_oid) {
                            old.inert = true;
                            old.resource.replaced();
                            state.xdg_session_replaced_count += 1;
                        }
                        state.protocol_monitor.on_session_replaced(&conflict_oid);
                        for ts in state.xdg_toplevel_sessions.values_mut() {
                            if ts.session_res_id == conflict_oid {
                                ts.inert = true;
                            }
                        }
                    }
                }

                let session_res = data_init.init(id, ());
                let wrapped = MockHostSessionResource::Xdg(session_res.clone());
                let (resolved_sid, was_restored) = match session_id {
                    Some(sid) if state.xdg_sessions_persisted.contains_key(&sid) => (sid, true),
                    _ => {
                        state.next_xdg_session_seq += 1;
                        let sid = format!("mock-session-{}", state.next_xdg_session_seq);
                        state
                            .xdg_sessions_persisted
                            .insert(sid.clone(), MockHostPersistedSession::default());
                        (sid, false)
                    },
                };
                if state.defer_xdg_session_reply {
                    state.deferred_xdg_session_replies.push((
                        wrapped.clone(),
                        (!was_restored).then(|| resolved_sid.clone()),
                    ));
                } else if was_restored {
                    wrapped.restored();
                    state.xdg_session_restored_count += 1;
                } else {
                    wrapped.created(resolved_sid.clone());
                    state.xdg_session_created_count += 1;
                }
                state.protocol_monitor.on_session_created(
                    caller_client_id.clone(),
                    session_res.id(),
                    &resolved_sid,
                );
                state.xdg_sessions_active.insert(
                    session_res.id(),
                    MockHostActiveSession {
                        session_id: resolved_sid,
                        client_id: caller_client_id,
                        resource: wrapped,
                        inert: false,
                    },
                );
            },
            _ => {},
        }
    }
}

impl Dispatch<XdgSessionV1, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &XdgSessionV1,
        request: xdg_session_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        let session_res_id = resource.id();
        let is_restore = matches!(request, xdg_session_v1::Request::RestoreToplevel { .. });
        match request {
            xdg_session_v1::Request::Destroy => {
                state.xdg_session_destroyed_count += 1;
                state.protocol_monitor.on_session_destroyed(&session_res_id);
                state.xdg_sessions_active.remove(&session_res_id);
                for ts in state.xdg_toplevel_sessions.values_mut() {
                    if ts.session_res_id == session_res_id {
                        ts.inert = true;
                    }
                }
            },
            xdg_session_v1::Request::Remove => {
                state.xdg_session_removed_count += 1;
                state.protocol_monitor.on_session_removed(&session_res_id);
                if let Some(session) = state.xdg_sessions_active.remove(&session_res_id)
                    && !session.inert
                {
                    state.xdg_sessions_persisted.remove(&session.session_id);
                }
                for ts in state.xdg_toplevel_sessions.values_mut() {
                    if ts.session_res_id == session_res_id {
                        ts.inert = true;
                    }
                }
            },
            xdg_session_v1::Request::AddToplevel { id, toplevel, name }
            | xdg_session_v1::Request::RestoreToplevel { id, toplevel, name } => {
                let Some(active_session) = state.xdg_sessions_active.get(&session_res_id) else {
                    state.xdg_session_requests_on_inert += 1;
                    data_init.init(id, ());
                    return;
                };
                if active_session.inert {
                    state.xdg_session_requests_on_inert += 1;
                    data_init.init(id, ());
                    return;
                }
                let session_id = active_session.session_id.clone();

                let surface_id = state
                    .xdg_shell_state
                    .get_toplevel(&toplevel)
                    .expect("MockHost xdg_session_v1 received unknown xdg_toplevel.")
                    .wl_surface()
                    .id();
                state.protocol_monitor.on_session_bind_toplevel(
                    &session_res_id,
                    &name,
                    &surface_id,
                    is_restore,
                );
                if !is_valid_mock_session_string(&name) {
                    state.xdg_session_invalid_name_errors += 1;
                    resource.post_error(
                        xdg_session_v1::Error::InvalidName,
                        "Invalid toplevel session name.",
                    );
                    data_init.init(id, ());
                    return;
                }
                if state
                    .xdg_toplevel_session_by_surface
                    .contains_key(&surface_id)
                {
                    state.xdg_session_already_added_errors += 1;
                    resource.post_error(
                        xdg_session_v1::Error::AlreadyAdded,
                        "xdg_toplevel already added to a session.",
                    );
                    data_init.init(id, ());
                    return;
                }
                let before_initial_commit = state
                    .surfaces
                    .get(&surface_id)
                    .is_none_or(|rec| rec.total_commit_count == 0);
                if is_restore && !before_initial_commit {
                    state.xdg_session_already_mapped_errors += 1;
                    resource.post_error(
                        xdg_session_v1::Error::AlreadyMapped,
                        "xdg_session_v1.restore_toplevel called after initial commit.",
                    );
                    data_init.init(id, ());
                    return;
                }
                let active_name_conflict = state
                    .xdg_toplevel_sessions
                    .values()
                    .any(|ts| !ts.inert && ts.session_res_id == session_res_id && ts.name == name);
                let persisted_contains = state
                    .xdg_sessions_persisted
                    .get(&session_id)
                    .is_some_and(|s| s.toplevels.contains_key(&name));
                if active_name_conflict || (!is_restore && persisted_contains) {
                    state.xdg_session_name_in_use_errors += 1;
                    resource.post_error(
                        xdg_session_v1::Error::NameInUse,
                        "xdg_session_v1 toplevel name already in use.",
                    );
                    data_init.init(id, ());
                    return;
                }

                if is_restore {
                    state
                        .xdg_session_restore_toplevel_calls
                        .push((name.clone(), before_initial_commit));
                } else {
                    state
                        .xdg_session_add_toplevel_calls
                        .push((name.clone(), before_initial_commit));
                }
                let persisted = state
                    .xdg_sessions_persisted
                    .entry(session_id.clone())
                    .or_default();
                let restored_on_initial_configure = is_restore && persisted_contains;
                if !persisted_contains {
                    persisted
                        .toplevels
                        .insert(name.clone(), MockHostSavedToplevel::default());
                }

                let ts_res = data_init.init(id, ());
                let ts_id = ts_res.id();
                state.xdg_toplevel_session_created_count += 1;
                state
                    .xdg_toplevel_session_by_surface
                    .insert(surface_id.clone(), ts_id.clone());
                state.xdg_toplevel_sessions.insert(
                    ts_id,
                    MockHostActiveToplevelSession {
                        session_res_id,
                        session_id,
                        surface_id,
                        name,
                        resource: MockHostToplevelSessionResource::Xdg(ts_res),
                        restored_on_initial_configure,
                        inert: false,
                    },
                );
            },
            xdg_session_v1::Request::RemoveToplevel { name } => {
                let Some(active_session) = state.xdg_sessions_active.get(&session_res_id) else {
                    state.xdg_session_requests_on_inert += 1;
                    return;
                };
                if active_session.inert {
                    state.xdg_session_requests_on_inert += 1;
                    return;
                }
                let session_id = active_session.session_id.clone();
                state
                    .protocol_monitor
                    .on_session_remove_toplevel(&session_res_id, &name);
                state.xdg_session_remove_toplevel_calls.push(name.clone());
                if let Some(persisted) = state.xdg_sessions_persisted.get_mut(&session_id) {
                    persisted.toplevels.remove(&name);
                }
                let mut detached_surfaces = Vec::new();
                for ts in state.xdg_toplevel_sessions.values_mut() {
                    if ts.session_res_id == session_res_id && ts.name == name {
                        ts.inert = true;
                        detached_surfaces.push(ts.surface_id.clone());
                    }
                }
                for sid in detached_surfaces {
                    state.xdg_toplevel_session_by_surface.remove(&sid);
                }
            },
            _ => {},
        }
    }

    fn destroyed(state: &mut Self, _client: ClientId, resource: &XdgSessionV1, _data: &()) {
        let session_res_id = resource.id();
        state.protocol_monitor.on_session_destroyed(&session_res_id);
        state.xdg_sessions_active.remove(&session_res_id);
        for ts in state.xdg_toplevel_sessions.values_mut() {
            if ts.session_res_id == session_res_id {
                ts.inert = true;
            }
        }
    }
}

impl Dispatch<XdgToplevelSessionV1, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &XdgToplevelSessionV1,
        request: xdg_toplevel_session_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        let ts_id = resource.id();
        match request {
            xdg_toplevel_session_v1::Request::Destroy => {
                state.xdg_toplevel_session_destroyed_count += 1;
                if let Some(ts) = state.xdg_toplevel_sessions.remove(&ts_id) {
                    state
                        .protocol_monitor
                        .on_session_unbind_toplevel(&ts.surface_id);
                    if state.xdg_toplevel_session_by_surface.get(&ts.surface_id) == Some(&ts_id) {
                        state.xdg_toplevel_session_by_surface.remove(&ts.surface_id);
                    }
                }
            },
            xdg_toplevel_session_v1::Request::Rename { name } => {
                let Some((session_res_id, session_id, surface_id, old_name, inert)) =
                    state.xdg_toplevel_sessions.get(&ts_id).map(|ts| {
                        (
                            ts.session_res_id.clone(),
                            ts.session_id.clone(),
                            ts.surface_id.clone(),
                            ts.name.clone(),
                            ts.inert,
                        )
                    })
                else {
                    state.xdg_session_requests_on_inert += 1;
                    return;
                };
                if inert {
                    state.xdg_session_requests_on_inert += 1;
                    return;
                }
                state.protocol_monitor.on_session_rename_toplevel(
                    &session_res_id,
                    &surface_id,
                    &name,
                );
                if !is_valid_mock_session_string(&name) {
                    state.xdg_session_invalid_name_errors += 1;
                    if let Some(parent) = state.xdg_sessions_active.get(&session_res_id) {
                        parent.resource.post_xdg_error(
                            xdg_session_v1::Error::InvalidName,
                            "Invalid xdg_toplevel_session_v1 rename target.",
                        );
                    }
                    return;
                }
                if old_name == name {
                    return;
                }
                let active_name_conflict = state.xdg_toplevel_sessions.values().any(|other| {
                    !other.inert && other.session_res_id == session_res_id && other.name == name
                });
                let persisted_contains = state
                    .xdg_sessions_persisted
                    .get(&session_id)
                    .is_some_and(|s| s.toplevels.contains_key(&name));
                if active_name_conflict || persisted_contains {
                    state.xdg_session_name_in_use_errors += 1;
                    if let Some(parent) = state.xdg_sessions_active.get(&session_res_id) {
                        parent.resource.post_xdg_error(
                            xdg_session_v1::Error::NameInUse,
                            "xdg_toplevel_session_v1 rename target is already in use.",
                        );
                    }
                    return;
                }
                if let Some(ts) = state.xdg_toplevel_sessions.get_mut(&ts_id) {
                    ts.name = name.clone();
                }
                if let Some(persisted) = state.xdg_sessions_persisted.get_mut(&session_id) {
                    let saved = persisted.toplevels.remove(&old_name).unwrap_or_default();
                    persisted.toplevels.insert(name.clone(), saved);
                }
                state
                    .xdg_toplevel_session_rename_calls
                    .push((old_name, name));
            },
            _ => {},
        }
    }

    fn destroyed(state: &mut Self, _client: ClientId, resource: &XdgToplevelSessionV1, _data: &()) {
        let ts_id = resource.id();
        if let Some(ts) = state.xdg_toplevel_sessions.remove(&ts_id) {
            state
                .protocol_monitor
                .on_session_unbind_toplevel(&ts.surface_id);
            if state.xdg_toplevel_session_by_surface.get(&ts.surface_id) == Some(&ts_id) {
                state.xdg_toplevel_session_by_surface.remove(&ts.surface_id);
            }
        }
    }
}

impl GlobalDispatch<XxSessionManagerV1, ()> for MockHostState {
    fn bind(
        state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<XxSessionManagerV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        let mgr = data_init.init(resource, ());
        state.xx_session_manager_bind_count += 1;
        state.xx_session_manager_proxies.push(mgr);
    }
}

impl Dispatch<XxSessionManagerV1, ()> for MockHostState {
    fn request(
        state: &mut Self,
        client: &Client,
        resource: &XxSessionManagerV1,
        request: xx_session_manager_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            xx_session_manager_v1::Request::Destroy => {
                state.xx_session_manager_destroyed += 1;
                state
                    .xx_session_manager_proxies
                    .retain(|mgr| mgr != resource);
            },
            xx_session_manager_v1::Request::GetSession {
                id,
                reason,
                session: session_id,
            } => {
                let reason_val = match reason {
                    WEnum::Value(xx_session_manager_v1::Reason::Launch) => {
                        xdg_session_manager_v1::Reason::Launch
                    },
                    WEnum::Value(xx_session_manager_v1::Reason::Recover) => {
                        xdg_session_manager_v1::Reason::Recover
                    },
                    WEnum::Value(xx_session_manager_v1::Reason::SessionRestore) => {
                        xdg_session_manager_v1::Reason::SessionRestore
                    },
                    WEnum::Value(_) | WEnum::Unknown(_) => {
                        state.xdg_session_invalid_reason_errors += 1;
                        data_init.init(id, ());
                        return;
                    },
                };
                if let Some(sid) = session_id.as_deref()
                    && !is_valid_mock_session_string(sid)
                {
                    state.xdg_session_invalid_session_id_errors += 1;
                    data_init.init(id, ());
                    return;
                }
                state
                    .xdg_session_get_calls
                    .push((reason_val, session_id.clone()));

                let caller_client_id = client.id();
                if let Some(requested_sid) = session_id.as_deref() {
                    let conflicting_id = state.xdg_sessions_active.iter().find_map(|(oid, s)| {
                        (!s.inert && s.session_id == requested_sid)
                            .then_some((oid.clone(), s.client_id.clone()))
                    });
                    if let Some((conflict_oid, conflict_client)) = conflicting_id {
                        if conflict_client == caller_client_id {
                            state.xdg_session_in_use_errors += 1;
                            resource.post_error(
                                xx_session_manager_v1::Error::InUse,
                                "Session is already in use by this client.",
                            );
                            data_init.init(id, ());
                            return;
                        }
                        if let Some(old) = state.xdg_sessions_active.get_mut(&conflict_oid) {
                            old.inert = true;
                            old.resource.replaced();
                            state.xdg_session_replaced_count += 1;
                        }
                        for ts in state.xdg_toplevel_sessions.values_mut() {
                            if ts.session_res_id == conflict_oid {
                                ts.inert = true;
                            }
                        }
                    }
                }

                let session_res = data_init.init(id, ());
                let wrapped = MockHostSessionResource::Xx(session_res.clone());
                let (resolved_sid, was_restored) = match session_id {
                    Some(sid) if state.xdg_sessions_persisted.contains_key(&sid) => (sid, true),
                    _ => {
                        state.next_xdg_session_seq += 1;
                        let sid = format!("mock-xx-session-{}", state.next_xdg_session_seq);
                        state
                            .xdg_sessions_persisted
                            .insert(sid.clone(), MockHostPersistedSession::default());
                        (sid, false)
                    },
                };
                if state.defer_xdg_session_reply {
                    state.deferred_xdg_session_replies.push((
                        wrapped.clone(),
                        (!was_restored).then(|| resolved_sid.clone()),
                    ));
                } else if was_restored {
                    wrapped.restored();
                    state.xdg_session_restored_count += 1;
                } else {
                    wrapped.created(resolved_sid.clone());
                    state.xdg_session_created_count += 1;
                }
                state.xdg_sessions_active.insert(
                    session_res.id(),
                    MockHostActiveSession {
                        session_id: resolved_sid,
                        client_id: caller_client_id,
                        resource: wrapped,
                        inert: false,
                    },
                );
            },
            _ => {},
        }
    }
}

impl Dispatch<XxSessionV1, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &XxSessionV1,
        request: xx_session_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        let session_res_id = resource.id();
        let is_restore = matches!(request, xx_session_v1::Request::RestoreToplevel { .. });
        match request {
            xx_session_v1::Request::Destroy => {
                state.xdg_session_destroyed_count += 1;
                state.xdg_sessions_active.remove(&session_res_id);
                for ts in state.xdg_toplevel_sessions.values_mut() {
                    if ts.session_res_id == session_res_id {
                        ts.inert = true;
                    }
                }
            },
            xx_session_v1::Request::Remove => {
                state.xdg_session_removed_count += 1;
                if let Some(session) = state.xdg_sessions_active.remove(&session_res_id)
                    && !session.inert
                {
                    state.xdg_sessions_persisted.remove(&session.session_id);
                }
                for ts in state.xdg_toplevel_sessions.values_mut() {
                    if ts.session_res_id == session_res_id {
                        ts.inert = true;
                    }
                }
            },
            xx_session_v1::Request::AddToplevel { id, toplevel, name }
            | xx_session_v1::Request::RestoreToplevel { id, toplevel, name } => {
                let Some(active_session) = state.xdg_sessions_active.get(&session_res_id) else {
                    state.xdg_session_requests_on_inert += 1;
                    data_init.init(id, ());
                    return;
                };
                if active_session.inert {
                    state.xdg_session_requests_on_inert += 1;
                    data_init.init(id, ());
                    return;
                }
                let session_id = active_session.session_id.clone();

                if !is_valid_mock_session_string(&name) {
                    state.xdg_session_invalid_name_errors += 1;
                    data_init.init(id, ());
                    return;
                }
                let surface_id = state
                    .xdg_shell_state
                    .get_toplevel(&toplevel)
                    .expect("MockHost xx_session_v1 received unknown xdg_toplevel.")
                    .wl_surface()
                    .id();
                if state
                    .xdg_toplevel_session_by_surface
                    .contains_key(&surface_id)
                {
                    state.xdg_session_already_added_errors += 1;
                    resource.post_error(
                        xx_session_v1::Error::NameInUse,
                        "xdg_toplevel already added to a session.",
                    );
                    data_init.init(id, ());
                    return;
                }
                let before_initial_commit = state
                    .surfaces
                    .get(&surface_id)
                    .is_none_or(|rec| rec.total_commit_count == 0);
                if is_restore && !before_initial_commit {
                    state.xdg_session_already_mapped_errors += 1;
                    resource.post_error(
                        xx_session_v1::Error::AlreadyMapped,
                        "xx_session_v1.restore_toplevel called after initial commit.",
                    );
                    data_init.init(id, ());
                    return;
                }
                let active_name_conflict = state
                    .xdg_toplevel_sessions
                    .values()
                    .any(|ts| !ts.inert && ts.session_res_id == session_res_id && ts.name == name);
                if active_name_conflict {
                    state.xdg_session_name_in_use_errors += 1;
                    resource.post_error(
                        xx_session_v1::Error::NameInUse,
                        "xx_session_v1 toplevel name already in use.",
                    );
                    data_init.init(id, ());
                    return;
                }
                let persisted_contains = state
                    .xdg_sessions_persisted
                    .get(&session_id)
                    .is_some_and(|s| s.toplevels.contains_key(&name));
                if is_restore {
                    state
                        .xdg_session_restore_toplevel_calls
                        .push((name.clone(), before_initial_commit));
                } else {
                    state
                        .xdg_session_add_toplevel_calls
                        .push((name.clone(), before_initial_commit));
                }
                let persisted = state
                    .xdg_sessions_persisted
                    .entry(session_id.clone())
                    .or_default();
                let restored_on_initial_configure = is_restore && persisted_contains;
                if !persisted_contains {
                    persisted
                        .toplevels
                        .insert(name.clone(), MockHostSavedToplevel::default());
                }

                let ts_res = data_init.init(id, ());
                let ts_id = ts_res.id();
                state.xdg_toplevel_session_created_count += 1;
                state
                    .xdg_toplevel_session_by_surface
                    .insert(surface_id.clone(), ts_id.clone());
                state.xdg_toplevel_sessions.insert(
                    ts_id,
                    MockHostActiveToplevelSession {
                        session_res_id,
                        session_id,
                        surface_id,
                        name,
                        resource: MockHostToplevelSessionResource::Xx(ts_res),
                        restored_on_initial_configure,
                        inert: false,
                    },
                );
            },
            _ => {},
        }
    }

    fn destroyed(state: &mut Self, _client: ClientId, resource: &XxSessionV1, _data: &()) {
        let session_res_id = resource.id();
        state.xdg_sessions_active.remove(&session_res_id);
        for ts in state.xdg_toplevel_sessions.values_mut() {
            if ts.session_res_id == session_res_id {
                ts.inert = true;
            }
        }
    }
}

impl Dispatch<XxToplevelSessionV1, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &XxToplevelSessionV1,
        request: xx_toplevel_session_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        let ts_id = resource.id();
        match request {
            xx_toplevel_session_v1::Request::Destroy => {
                state.xdg_toplevel_session_destroyed_count += 1;
                if let Some(ts) = state.xdg_toplevel_sessions.remove(&ts_id)
                    && state.xdg_toplevel_session_by_surface.get(&ts.surface_id) == Some(&ts_id)
                {
                    state.xdg_toplevel_session_by_surface.remove(&ts.surface_id);
                }
            },
            xx_toplevel_session_v1::Request::Remove => {
                state.xdg_toplevel_session_destroyed_count += 1;
                if let Some(ts) = state.xdg_toplevel_sessions.remove(&ts_id) {
                    if state.xdg_toplevel_session_by_surface.get(&ts.surface_id) == Some(&ts_id) {
                        state.xdg_toplevel_session_by_surface.remove(&ts.surface_id);
                    }
                    if !ts.inert {
                        state
                            .xx_toplevel_session_removed_names
                            .push(ts.name.clone());
                        if let Some(persisted) =
                            state.xdg_sessions_persisted.get_mut(&ts.session_id)
                        {
                            persisted.toplevels.remove(&ts.name);
                        }
                    }
                }
            },
            _ => {},
        }
    }

    fn destroyed(state: &mut Self, _client: ClientId, resource: &XxToplevelSessionV1, _data: &()) {
        let ts_id = resource.id();
        if let Some(ts) = state.xdg_toplevel_sessions.remove(&ts_id)
            && state.xdg_toplevel_session_by_surface.get(&ts.surface_id) == Some(&ts_id)
        {
            state.xdg_toplevel_session_by_surface.remove(&ts.surface_id);
        }
    }
}

impl GlobalDispatch<ZwpTabletManagerV2, ()> for MockHostState {
    fn bind(
        state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<ZwpTabletManagerV2>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        let mgr = data_init.init(resource, ());
        state.tablet_managers.push(mgr);
    }
}

impl Dispatch<ZwpTabletManagerV2, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &ZwpTabletManagerV2,
        request: zwp_tablet_manager_v2::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            zwp_tablet_manager_v2::Request::GetTabletSeat { tablet_seat, .. } => {
                let seat = data_init.init(tablet_seat, ());
                state.tablet_seats.push(seat);
            },
            zwp_tablet_manager_v2::Request::Destroy => {
                state.tablet_manager_destroyed += 1;
                state.tablet_managers.retain(|mgr| mgr != resource);
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpTabletSeatV2, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        resource: &ZwpTabletSeatV2,
        request: zwp_tablet_seat_v2::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if let zwp_tablet_seat_v2::Request::Destroy = request {
            state.tablet_seat_destroyed += 1;
            state.tablet_seats.retain(|seat| seat != resource);
        }
    }
}

impl Dispatch<ZwpTabletV2, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &ZwpTabletV2,
        request: zwp_tablet_v2::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if let zwp_tablet_v2::Request::Destroy = request {
            state.tablet_destroyed += 1;
        }
    }
}

impl Dispatch<ZwpTabletToolV2, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &ZwpTabletToolV2,
        request: zwp_tablet_tool_v2::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            zwp_tablet_tool_v2::Request::SetCursor {
                serial,
                surface,
                hotspot_x,
                hotspot_y,
            } => {
                state.tablet_cursor_requests.push((
                    serial,
                    surface.map(|s| s.id()),
                    hotspot_x,
                    hotspot_y,
                ));
            },
            zwp_tablet_tool_v2::Request::Destroy => {
                state.tablet_tool_destroyed += 1;
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpTabletPadV2, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &ZwpTabletPadV2,
        request: zwp_tablet_pad_v2::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            zwp_tablet_pad_v2::Request::SetFeedback {
                button,
                description,
                serial,
            } => {
                state
                    .tablet_feedback_requests
                    .push(HostTabletFeedbackRecord::Button {
                        button,
                        description,
                        serial,
                    });
            },
            zwp_tablet_pad_v2::Request::Destroy => {
                state.tablet_pad_destroyed += 1;
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpTabletPadGroupV2, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &ZwpTabletPadGroupV2,
        request: zwp_tablet_pad_group_v2::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if let zwp_tablet_pad_group_v2::Request::Destroy = request {
            state.tablet_pad_group_destroyed += 1;
        }
    }
}

impl Dispatch<ZwpTabletPadRingV2, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &ZwpTabletPadRingV2,
        request: zwp_tablet_pad_ring_v2::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            zwp_tablet_pad_ring_v2::Request::SetFeedback {
                description,
                serial,
            } => {
                state
                    .tablet_feedback_requests
                    .push(HostTabletFeedbackRecord::Ring {
                        description,
                        serial,
                    });
            },
            zwp_tablet_pad_ring_v2::Request::Destroy => {
                state.tablet_pad_ring_destroyed += 1;
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpTabletPadStripV2, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &ZwpTabletPadStripV2,
        request: zwp_tablet_pad_strip_v2::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            zwp_tablet_pad_strip_v2::Request::SetFeedback {
                description,
                serial,
            } => {
                state
                    .tablet_feedback_requests
                    .push(HostTabletFeedbackRecord::Strip {
                        description,
                        serial,
                    });
            },
            zwp_tablet_pad_strip_v2::Request::Destroy => {
                state.tablet_pad_strip_destroyed += 1;
            },
            _ => {},
        }
    }
}

impl Dispatch<ZwpTabletPadDialV2, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &ZwpTabletPadDialV2,
        request: zwp_tablet_pad_dial_v2::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            zwp_tablet_pad_dial_v2::Request::SetFeedback {
                description,
                serial,
            } => {
                state
                    .tablet_feedback_requests
                    .push(HostTabletFeedbackRecord::Dial {
                        description,
                        serial,
                    });
            },
            zwp_tablet_pad_dial_v2::Request::Destroy => {
                state.tablet_pad_dial_destroyed += 1;
            },
            _ => {},
        }
    }
}

impl ExtBackgroundEffectHandler for MockHostState {
    fn capabilities(&self) -> BackgroundEffectCapability {
        self.background_effect_capabilities
    }
}

impl<I, UserData> Dispatch<I, UserData> for MockHostState
where
    I: Resource + 'static,
    I::Request: 'static,
    UserData: Dispatch2<I, Self>,
{
    fn request(
        state: &mut Self,
        client: &Client,
        resource: &I,
        request: I::Request,
        data: &UserData,
        dhandle: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        let pending_clip_source = (&request as &dyn Any)
            .downcast_ref::<wl_data_device::Request>()
            .and_then(|req| match req {
                wl_data_device::Request::SetSelection { source, .. } => {
                    Some(source.as_ref().map(Resource::id))
                },
                _ => None,
            });
        let pending_prim_source = (&request as &dyn Any)
            .downcast_ref::<zwp_primary_selection_device_v1::Request>()
            .and_then(|req| match req {
                zwp_primary_selection_device_v1::Request::SetSelection { source, .. } => {
                    Some(source.as_ref().map(Resource::id))
                },
                _ => None,
            });
        let prev_clip_seq = state.clipboard_new_selection_seq;
        let prev_prim_seq = state.primary_new_selection_seq;
        state
            .protocol_monitor
            .observe_request(client, resource, &request, dhandle);
        data.request(state, client, resource, request, dhandle, data_init);
        if let Some(src_id) = pending_clip_source
            && state.clipboard_new_selection_seq != prev_clip_seq
        {
            state.active_client_clipboard_source = src_id;
        }
        if let Some(src_id) = pending_prim_source
            && state.primary_new_selection_seq != prev_prim_seq
        {
            state.active_client_primary_source = src_id;
        }
    }

    fn destroyed(state: &mut Self, client: ClientId, resource: &I, data: &UserData) {
        if let Some(src) = (resource as &dyn Any).downcast_ref::<WlDataSource>()
            && state.active_client_clipboard_source.as_ref() == Some(&src.id())
        {
            state.active_client_clipboard_source = None;
        }
        if let Some(src) = (resource as &dyn Any).downcast_ref::<ZwpPrimarySelectionSourceV1>()
            && state.active_client_primary_source.as_ref() == Some(&src.id())
        {
            state.active_client_primary_source = None;
        }
        state.protocol_monitor.reap_disconnected_clients();
        data.destroyed(state, client, resource);
    }
}

impl<I, UserData> GlobalDispatch<I, UserData> for MockHostState
where
    I: Resource + 'static,
    UserData: GlobalDispatch2<I, Self>,
{
    fn bind(
        state: &mut Self,
        dhandle: &DisplayHandle,
        client: &Client,
        resource: New<I>,
        data: &UserData,
        data_init: &mut DataInit<'_, Self>,
    ) {
        data.bind(state, dhandle, client, resource, data_init);
    }

    fn can_view(client: Client, data: &UserData) -> bool {
        data.can_view(&client)
    }
}

/// Minimal Smithay mock host compositor driving the host end of `wprsc`.
pub struct MockHost {
    display: Display<MockHostState>,
    pub state: MockHostState,
}

impl MockHost {
    pub fn new() -> Self {
        Self::with_data_control(MockHostDataControl::None)
    }

    pub fn with_content_type(advertise_content_type: bool) -> Self {
        Self::with_options(
            MockHostDataControl::None,
            advertise_content_type,
            true,
            true,
            true,
            Some(vec![24, 48]),
            true,
            Some(3),
            true,
            true,
            true,
            true,
            true,
            None,
        )
    }

    pub fn with_cursor_shape(advertise_cursor_shape: bool) -> Self {
        Self::with_options(
            MockHostDataControl::None,
            true,
            advertise_cursor_shape,
            true,
            true,
            Some(vec![24, 48]),
            true,
            Some(3),
            true,
            true,
            true,
            true,
            true,
            None,
        )
    }

    pub fn with_fractional_scale(
        advertise_fractional_scale: bool,
        initial_scale120: Option<u32>,
    ) -> Self {
        Self::with_options(
            MockHostDataControl::None,
            true,
            true,
            advertise_fractional_scale,
            true,
            Some(vec![24, 48]),
            true,
            Some(3),
            true,
            true,
            true,
            true,
            true,
            initial_scale120,
        )
    }

    pub fn with_single_pixel_buffer(advertise_single_pixel_buffer: bool) -> Self {
        Self::with_options(
            MockHostDataControl::None,
            true,
            true,
            true,
            advertise_single_pixel_buffer,
            Some(vec![24, 48]),
            true,
            Some(3),
            true,
            true,
            true,
            true,
            true,
            None,
        )
    }

    pub fn with_toplevel_icon(toplevel_icon_sizes: Option<Vec<i32>>) -> Self {
        Self::with_options(
            MockHostDataControl::None,
            true,
            true,
            true,
            true,
            toplevel_icon_sizes,
            true,
            Some(3),
            true,
            true,
            true,
            true,
            true,
            None,
        )
    }

    pub fn with_xdg_activation(advertise_xdg_activation: bool) -> Self {
        Self::with_options(
            MockHostDataControl::None,
            true,
            true,
            true,
            true,
            Some(vec![24, 48]),
            advertise_xdg_activation,
            Some(3),
            true,
            true,
            true,
            true,
            true,
            None,
        )
    }

    pub fn with_pointer_gestures(pointer_gestures_version: Option<u32>) -> Self {
        Self::with_options(
            MockHostDataControl::None,
            true,
            true,
            true,
            true,
            Some(vec![24, 48]),
            true,
            pointer_gestures_version,
            true,
            true,
            true,
            true,
            true,
            None,
        )
    }

    pub fn with_relative_pointer(advertise_relative_pointer: bool) -> Self {
        Self::with_options(
            MockHostDataControl::None,
            true,
            true,
            true,
            true,
            Some(vec![24, 48]),
            true,
            Some(3),
            advertise_relative_pointer,
            true,
            true,
            true,
            true,
            None,
        )
    }

    pub fn with_pointer_constraints(advertise_pointer_constraints: bool) -> Self {
        Self::with_options(
            MockHostDataControl::None,
            true,
            true,
            true,
            true,
            Some(vec![24, 48]),
            true,
            Some(3),
            true,
            advertise_pointer_constraints,
            true,
            true,
            true,
            None,
        )
    }

    pub fn with_text_input(advertise_text_input: bool) -> Self {
        Self::with_options(
            MockHostDataControl::None,
            true,
            true,
            true,
            true,
            Some(vec![24, 48]),
            true,
            Some(3),
            true,
            true,
            advertise_text_input,
            true,
            true,
            None,
        )
    }

    pub fn with_idle_inhibit(advertise_idle_inhibit: bool) -> Self {
        Self::with_options(
            MockHostDataControl::None,
            true,
            true,
            true,
            true,
            Some(vec![24, 48]),
            true,
            Some(3),
            true,
            true,
            true,
            advertise_idle_inhibit,
            true,
            None,
        )
    }

    pub fn with_system_bell(advertise_system_bell: bool) -> Self {
        Self::with_options(
            MockHostDataControl::None,
            true,
            true,
            true,
            true,
            Some(vec![24, 48]),
            true,
            Some(3),
            true,
            true,
            true,
            true,
            advertise_system_bell,
            None,
        )
    }

    pub fn without_primary_selection_or_data_control() -> Self {
        let host = Self::with_data_control(MockHostDataControl::None);
        let global = host.state.primary_selection_state.global();
        host.display.handle().remove_global::<MockHostState>(global);
        host
    }

    pub fn with_touch(advertise_touch: bool) -> Self {
        let mut host = Self::new();
        if advertise_touch {
            host.add_touch();
        }
        host
    }

    pub fn with_keyboard_shortcuts_inhibit(advertise_keyboard_shortcuts_inhibit: bool) -> Self {
        let mut host = Self::new();
        if !advertise_keyboard_shortcuts_inhibit
            && let Some(global) = host.state.keyboard_shortcuts_inhibit_global.take()
        {
            host.display.handle().remove_global::<MockHostState>(global);
        }
        host
    }

    pub fn with_alpha_modifier(advertise_alpha_modifier: bool) -> Self {
        let mut host = Self::new();
        if !advertise_alpha_modifier
            && let Some(alpha_state) = host.state.alpha_modifier_state.take()
        {
            host.display
                .handle()
                .remove_global::<MockHostState>(alpha_state.global());
        }
        host
    }

    pub fn with_background_effect(advertise_background_effect: bool) -> Self {
        let mut host = Self::new();
        if !advertise_background_effect
            && let Some(be_state) = host.state.background_effect_state.take()
        {
            host.display
                .handle()
                .remove_global::<MockHostState>(be_state.global());
        }
        host
    }

    pub fn with_background_effect_capabilities(capabilities: BackgroundEffectCapability) -> Self {
        let mut host = Self::new();
        host.state.background_effect_capabilities = capabilities;
        host
    }

    pub fn with_toplevel_tag(advertise_toplevel_tag: bool) -> Self {
        let mut host = Self::new();
        if !advertise_toplevel_tag && let Some(global) = host.state.toplevel_tag_global.take() {
            host.display.handle().remove_global::<MockHostState>(global);
        }
        host
    }

    pub fn with_xdg_dialog(advertise_xdg_dialog: bool) -> Self {
        let mut host = Self::new();
        if !advertise_xdg_dialog && let Some(global) = host.state.xdg_dialog_global.take() {
            host.display.handle().remove_global::<MockHostState>(global);
        }
        host
    }

    pub fn with_xdg_session_manager(advertise_xdg_session_manager: bool) -> Self {
        Self::with_session_managers(advertise_xdg_session_manager, false)
    }

    pub fn with_session_managers(advertise_xdg: bool, advertise_xx: bool) -> Self {
        let mut host = Self::new();
        if !advertise_xdg && let Some(global) = host.state.xdg_session_manager_global.take() {
            host.display.handle().remove_global::<MockHostState>(global);
        }
        if advertise_xx && host.state.xx_session_manager_global.is_none() {
            host.state.xx_session_manager_global = Some(
                host.display
                    .handle()
                    .create_global::<MockHostState, XxSessionManagerV1, _>(1, ()),
            );
        }
        host
    }

    pub fn with_xdg_toplevel_drag(advertise_xdg_toplevel_drag: bool) -> Self {
        let mut host = Self::new();
        if !advertise_xdg_toplevel_drag
            && let Some(global) = host.state.xdg_toplevel_drag_global.take()
        {
            host.display.handle().remove_global::<MockHostState>(global);
        }
        host
    }

    pub fn with_default_decoration_mode(mode: XdgDecorationMode) -> Self {
        let mut host = Self::new();
        host.state.default_decoration_mode = mode;
        host
    }

    pub fn without_gated_optional_globals() -> Self {
        let mut host = Self::with_options(
            MockHostDataControl::None,
            true,
            false,
            true,
            true,
            Some(vec![24, 48]),
            true,
            Some(3),
            true,
            true,
            false,
            true,
            false,
            None,
        );
        if let Some(dec) = host.state.xdg_decoration_state.take() {
            host.display
                .handle()
                .remove_global::<MockHostState>(dec.global());
        }
        if let Some(be) = host.state.background_effect_state.take() {
            host.display
                .handle()
                .remove_global::<MockHostState>(be.global());
        }
        if let Some(global) = host.state.pointer_warp_global.take() {
            host.display.handle().remove_global::<MockHostState>(global);
        }
        if let Some(global) = host.state.xdg_toplevel_drag_global.take() {
            host.display.handle().remove_global::<MockHostState>(global);
        }
        host
    }

    pub fn with_pointer_warp(advertise_pointer_warp: bool) -> Self {
        let mut host = Self::new();
        if !advertise_pointer_warp && let Some(global) = host.state.pointer_warp_global.take() {
            host.display.handle().remove_global::<MockHostState>(global);
        }
        host
    }

    pub fn with_fixes(advertise_fixes: bool) -> Self {
        let mut host = Self::new();
        if !advertise_fixes && let Some(fixes) = host.state.fixes_state.take() {
            host.display
                .handle()
                .remove_global::<MockHostState>(fixes.global());
        }
        host
    }

    pub fn with_idle_notify(version: Option<u32>) -> Self {
        let mut host = Self::new();
        if let Some(global) = host.state.idle_notify_global.take() {
            host.display.handle().remove_global::<MockHostState>(global);
        }
        if let Some(version) = version {
            host.state.idle_notify_global = Some(
                host.display
                    .handle()
                    .create_global::<MockHostState, ExtIdleNotifierV1, _>(version, ()),
            );
        }
        host
    }

    pub fn with_tablet(version: Option<u32>) -> Self {
        let mut host = Self::new();
        if let Some(global) = host.state.tablet_manager_global.take() {
            host.display.handle().remove_global::<MockHostState>(global);
        }
        if let Some(version) = version {
            host.state.tablet_manager_global = Some(
                host.display
                    .handle()
                    .create_global::<MockHostState, ZwpTabletManagerV2, _>(version, ()),
            );
        }
        host
    }

    pub fn with_data_control(data_control: MockHostDataControl) -> Self {
        Self::with_options(
            data_control,
            true,
            true,
            true,
            true,
            Some(vec![24, 48]),
            true,
            Some(3),
            true,
            true,
            true,
            true,
            true,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn with_options(
        data_control: MockHostDataControl,
        advertise_content_type: bool,
        advertise_cursor_shape: bool,
        advertise_fractional_scale: bool,
        advertise_single_pixel_buffer: bool,
        toplevel_icon_sizes: Option<Vec<i32>>,
        advertise_xdg_activation: bool,
        pointer_gestures_version: Option<u32>,
        advertise_relative_pointer: bool,
        advertise_pointer_constraints: bool,
        advertise_text_input: bool,
        advertise_idle_inhibit: bool,
        advertise_system_bell: bool,
        initial_fractional_scale120: Option<u32>,
    ) -> Self {
        let display: Display<MockHostState> =
            Display::new().expect("Failed to create mock host Wayland display.");
        let dh = display.handle();

        let mut seat_state = SeatState::new();
        let mut seat = seat_state.new_wl_seat(&dh, "mock-host-seat");
        seat.add_keyboard(Default::default(), 200, 25)
            .expect("Failed to add keyboard to mock host seat.");
        seat.add_pointer();

        let output_manager_state = OutputManagerState::new_with_xdg_output::<MockHostState>(&dh);
        let output = Output::new(
            "MOCK-1".to_string(),
            PhysicalProperties {
                size: (600, 340).into(),
                subpixel: Subpixel::HorizontalRgb,
                make: "MockVendor".to_string(),
                model: "MockDisplay".to_string(),
                serial_number: String::new(),
            },
        );
        let mode = OutputMode {
            size: (1920, 1080).into(),
            refresh: 60_000,
        };
        output.change_current_state(
            Some(mode),
            Some(Transform::Normal),
            Some(OutputScale::Integer(1)),
            Some((0, 0).into()),
        );
        output.set_preferred(mode);
        let output_global = output.create_global::<MockHostState>(&dh);

        let (ext_dc_global, wlr_dc_global) = match data_control {
            MockHostDataControl::None => (None, None),
            MockHostDataControl::ExtV1 => (
                Some(dh.create_global::<MockHostState, ExtDataControlManagerV1, _>(1, ())),
                None,
            ),
            MockHostDataControl::WlrV2 => (
                None,
                Some(dh.create_global::<MockHostState, ZwlrDataControlManagerV1, _>(2, ())),
            ),
            MockHostDataControl::WlrV1 => (
                None,
                Some(dh.create_global::<MockHostState, ZwlrDataControlManagerV1, _>(1, ())),
            ),
            MockHostDataControl::BothExtAndWlr => (
                Some(dh.create_global::<MockHostState, ExtDataControlManagerV1, _>(1, ())),
                Some(dh.create_global::<MockHostState, ZwlrDataControlManagerV1, _>(2, ())),
            ),
        };

        let mut dmabuf_state = DmabufState::new();
        let dmabuf_formats = [
            Format {
                code: Fourcc::Argb8888,
                modifier: Modifier::Linear,
            },
            Format {
                code: Fourcc::Xrgb8888,
                modifier: Modifier::Linear,
            },
        ];
        let dmabuf_feedback = DmabufFeedbackBuilder::new(1, dmabuf_formats)
            .build()
            .expect("MockHost DmabufFeedbackBuilder should succeed.");
        let dmabuf_global = dmabuf_state
            .create_global_with_default_feedback::<MockHostState>(&dh, &dmabuf_feedback);
        let syncobj_global =
            dh.create_global::<MockHostState, WpLinuxDrmSyncobjManagerV1, _>(1, ());

        let state = MockHostState {
            dh: dh.clone(),
            start_time: Instant::now(),
            compositor_state: CompositorState::new::<MockHostState>(&dh),
            shm_state: ShmState::new::<MockHostState>(&dh, Vec::new()),
            dmabuf_state,
            _dmabuf_global: Some(dmabuf_global),
            _syncobj_global: Some(syncobj_global),
            xdg_shell_state: XdgShellState::new::<MockHostState>(&dh),
            xdg_decoration_state: Some(XdgDecorationState::new::<MockHostState>(&dh)),
            seat_state,
            _output_manager_state: output_manager_state,
            default_output: (output, output_global),
            extra_outputs: Vec::new(),
            data_device_state: DataDeviceState::new::<MockHostState>(&dh),
            primary_selection_state: PrimarySelectionState::new::<MockHostState>(&dh),
            _ext_dc_global: ext_dc_global,
            _wlr_dc_global: wlr_dc_global,
            _viewporter_state: ViewporterState::new::<MockHostState>(&dh),
            _content_type_state: advertise_content_type
                .then(|| ContentTypeState::new::<MockHostState>(&dh)),
            alpha_modifier_state: Some(AlphaModifierState::new::<MockHostState>(&dh)),
            background_effect_state: Some(BackgroundEffectState::new::<MockHostState>(&dh)),
            background_effect_capabilities: BackgroundEffectCapability::Blur,
            _cursor_shape_manager_state: advertise_cursor_shape
                .then(|| CursorShapeManagerState::new::<MockHostState>(&dh)),
            _fractional_scale_manager_state: advertise_fractional_scale
                .then(|| FractionalScaleManagerState::new::<MockHostState>(&dh)),
            _single_pixel_buffer_state: advertise_single_pixel_buffer
                .then(|| SinglePixelBufferState::new::<MockHostState>(&dh)),
            toplevel_icon_global: toplevel_icon_sizes.map(|sizes| {
                dh.create_global::<MockHostState, XdgToplevelIconManagerV1, _>(1, sizes)
            }),
            toplevel_tag_global: Some(
                dh.create_global::<MockHostState, XdgToplevelTagManagerV1, _>(1, ()),
            ),
            xdg_dialog_global: Some(dh.create_global::<MockHostState, XdgWmDialogV1, _>(1, ())),
            xdg_session_manager_global: Some(
                dh.create_global::<MockHostState, XdgSessionManagerV1, _>(1, ()),
            ),
            xx_session_manager_global: None,
            xdg_toplevel_drag_global: Some(
                dh.create_global::<MockHostState, XdgToplevelDragManagerV1, _>(1, ()),
            ),
            _activation_global: advertise_xdg_activation
                .then(|| dh.create_global::<MockHostState, XdgActivationV1, _>(1, ())),
            pointer_gestures_global: pointer_gestures_version.map(|version| {
                dh.create_global::<MockHostState, ZwpPointerGesturesV1, _>(version, ())
            }),
            pointer_gestures_version,
            relative_pointer_global: advertise_relative_pointer
                .then(|| dh.create_global::<MockHostState, ZwpRelativePointerManagerV1, _>(1, ())),
            pointer_constraints_global: advertise_pointer_constraints
                .then(|| dh.create_global::<MockHostState, ZwpPointerConstraintsV1, _>(1, ())),
            pointer_warp_global: Some(dh.create_global::<MockHostState, WpPointerWarpV1, _>(1, ())),
            fixes_state: Some(FixesState::new::<MockHostState>(&dh)),
            text_input_global: advertise_text_input
                .then(|| dh.create_global::<MockHostState, ZwpTextInputManagerV3, _>(1, ())),
            idle_inhibit_global: advertise_idle_inhibit
                .then(|| dh.create_global::<MockHostState, ZwpIdleInhibitManagerV1, _>(1, ())),
            idle_notify_global: Some(
                dh.create_global::<MockHostState, ExtIdleNotifierV1, _>(2, ()),
            ),
            tablet_manager_global: Some(
                dh.create_global::<MockHostState, ZwpTabletManagerV2, _>(2, ()),
            ),
            keyboard_shortcuts_inhibit_global: Some(
                dh.create_global::<MockHostState, ZwpKeyboardShortcutsInhibitManagerV1, _>(1, ()),
            ),
            system_bell_global: advertise_system_bell
                .then(|| dh.create_global::<MockHostState, XdgSystemBellV1, _>(1, ())),
            _presentation_global: Some(dh.create_global::<MockHostState, WpPresentation, _>(2, ())),
            _fifo_manager_global: Some(
                dh.create_global::<MockHostState, WpFifoManagerV1, _>(1, ()),
            ),
            _commit_timing_manager_global: Some(
                dh.create_global::<MockHostState, WpCommitTimingManagerV1, _>(1, ()),
            ),
            pending_presentation_feedbacks: HashMap::new(),
            host_presentation_refresh_override: None,
            host_presentation_seq: 0,
            host_presentation_feedback_count: 0,
            host_fifo_set_barrier_count: 0,
            host_fifo_wait_barrier_count: 0,
            host_commit_timing_timestamps: Vec::new(),
            initial_fractional_scale: initial_fractional_scale120.map(|scale120| {
                fractional_scale_to_f64(scale120).expect("Non-zero initial fractional scale.")
            }),
            initial_toplevel_bounds: None,
            ignore_unmapped_window_geometry: false,
            seat,
            created_surfaces: 0,
            fractional_scale_created_count: 0,
            single_pixel_buffers_destroyed: 0,
            dmabuf_buffers_imported: 0,
            dmabuf_buffers_destroyed: 0,
            syncobj_timelines_imported: 0,
            syncobj_timelines_destroyed: 0,
            syncobj_surfaces_created: 0,
            syncobj_surfaces_destroyed: 0,
            syncobj_surface_destroyed_after_surface: 0,
            syncobj_protocol_violations: 0,
            surface_dmabuf_feedback_subscriptions: 0,
            active_syncobj_surfaces: HashSet::new(),
            surface_dmabuf_feedback_overrides: HashMap::new(),
            toplevel_icon_created: 0,
            toplevel_icon_destroyed: 0,
            toplevel_icon_manager_destroyed: 0,
            toplevel_icon_set_count: 0,
            toplevel_icon_buffer_destroyed_before_icon: 0,
            pending_toplevel_icons: HashMap::new(),
            active_icon_buffers: HashMap::new(),
            hold_activation_tokens: false,
            next_activation_token_seq: 0,
            activation_tokens_created: 0,
            activation_tokens_destroyed: 0,
            activation_manager_destroyed: 0,
            activation_token_commits: Vec::new(),
            pending_activation_tokens: Vec::new(),
            activation_requests: Vec::new(),
            pg_swipes: Vec::new(),
            pg_pinches: Vec::new(),
            pg_holds: Vec::new(),
            pg_swipe_created: 0,
            pg_pinch_created: 0,
            pg_hold_created: 0,
            pg_gestures_destroyed: 0,
            pg_manager_released: 0,
            last_pointer_gesture_serial: None,
            rp_pointers: Vec::new(),
            rp_created: 0,
            rp_destroyed: 0,
            rp_manager_destroyed: 0,
            pc_managers: Vec::new(),
            pc_constraints: HashMap::new(),
            pc_created: 0,
            pc_destroyed: 0,
            pc_manager_destroyed: 0,
            pc_already_constrained_errors: 0,
            pc_destroyed_after_surface: 0,
            ti_proxies: Vec::new(),
            ti_created: 0,
            ti_destroyed: 0,
            ti_manager_destroyed: 0,
            ti_enable_calls: 0,
            ti_disable_calls: 0,
            ti_commits: Vec::new(),
            ii_managers: Vec::new(),
            ii_active: HashMap::new(),
            ii_created: 0,
            ii_destroyed: 0,
            ii_manager_destroyed: 0,
            ii_destroyed_after_surface: 0,
            in_managers: Vec::new(),
            in_notifications: Vec::new(),
            in_get_idle_calls: 0,
            in_get_input_idle_calls: 0,
            in_destroyed: 0,
            in_manager_destroyed: 0,
            in_destroyed_after_manager: 0,
            ksi_managers: Vec::new(),
            ksi_inhibitors: HashMap::new(),
            ksi_created: 0,
            ksi_destroyed: 0,
            ksi_manager_destroyed: 0,
            ksi_destroyed_after_surface: 0,
            ksi_already_inhibited_errors: 0,
            sb_proxies: Vec::new(),
            sb_rings: Vec::new(),
            sb_destroyed: 0,
            pw_proxies: Vec::new(),
            pw_warps: Vec::new(),
            pw_destroyed: 0,
            toplevel_tag_proxies: Vec::new(),
            toplevel_tag_sets: Vec::new(),
            toplevel_description_sets: Vec::new(),
            toplevel_tag_manager_destroyed: 0,
            xdg_dialog_proxies: Vec::new(),
            xdg_dialogs: HashMap::new(),
            xdg_dialog_bind_count: 0,
            xdg_dialog_created: 0,
            xdg_dialog_destroyed: 0,
            xdg_dialog_manager_destroyed: 0,
            xdg_dialog_destroyed_after_toplevel: 0,
            xdg_dialog_already_used_errors: 0,
            xdg_dialog_events: Vec::new(),
            xdg_session_manager_proxies: Vec::new(),
            xx_session_manager_proxies: Vec::new(),
            next_xdg_session_seq: 0,
            xdg_sessions_persisted: HashMap::new(),
            xdg_sessions_active: HashMap::new(),
            xdg_toplevel_sessions: HashMap::new(),
            xdg_toplevel_session_by_surface: HashMap::new(),
            defer_xdg_session_reply: false,
            deferred_xdg_session_replies: Vec::new(),
            xdg_session_manager_bind_count: 0,
            xdg_session_manager_destroyed: 0,
            xx_session_manager_bind_count: 0,
            xx_session_manager_destroyed: 0,
            xdg_session_created_count: 0,
            xdg_session_restored_count: 0,
            xdg_session_replaced_count: 0,
            xdg_session_destroyed_count: 0,
            xdg_session_removed_count: 0,
            xdg_toplevel_session_created_count: 0,
            xdg_toplevel_session_restored_event_count: 0,
            xdg_toplevel_session_destroyed_count: 0,
            xx_toplevel_session_removed_names: Vec::new(),
            xdg_session_get_calls: Vec::new(),
            xdg_session_add_toplevel_calls: Vec::new(),
            xdg_session_restore_toplevel_calls: Vec::new(),
            xdg_session_remove_toplevel_calls: Vec::new(),
            xdg_toplevel_session_rename_calls: Vec::new(),
            xdg_session_in_use_errors: 0,
            xdg_session_invalid_session_id_errors: 0,
            xdg_session_invalid_reason_errors: 0,
            xdg_session_name_in_use_errors: 0,
            xdg_session_already_mapped_errors: 0,
            xdg_session_invalid_name_errors: 0,
            xdg_session_already_added_errors: 0,
            xdg_toplevel_session_destroyed_after_toplevel: 0,
            xdg_session_requests_on_inert: 0,
            xdg_toplevel_drag_proxies: Vec::new(),
            xdg_toplevel_drags: HashMap::new(),
            xdg_toplevel_drag_used_sources: HashSet::new(),
            xdg_toplevel_drag_bind_count: 0,
            xdg_toplevel_drag_created: 0,
            xdg_toplevel_drag_destroyed: 0,
            xdg_toplevel_drag_manager_destroyed: 0,
            xdg_toplevel_drag_invalid_source_errors: 0,
            xdg_toplevel_drag_toplevel_attached_errors: 0,
            xdg_toplevel_drag_ongoing_drag_errors: 0,
            xdg_toplevel_drag_attaches: Vec::new(),
            client_dnd_started_count: 0,
            tablet_managers: Vec::new(),
            tablet_seats: Vec::new(),
            tablet_cursor_requests: Vec::new(),
            tablet_feedback_requests: Vec::new(),
            tablet_manager_destroyed: 0,
            tablet_seat_destroyed: 0,
            tablet_destroyed: 0,
            tablet_tool_destroyed: 0,
            tablet_pad_destroyed: 0,
            tablet_pad_group_destroyed: 0,
            tablet_pad_ring_destroyed: 0,
            tablet_pad_strip_destroyed: 0,
            tablet_pad_dial_destroyed: 0,
            last_pointer_enter_serial: None,
            last_pointer_button_serial: None,
            cursor_events: Vec::new(),
            surfaces: HashMap::new(),
            buffer_commit_order: Vec::new(),
            toplevels: Vec::new(),
            popups: Vec::new(),
            decorated_surfaces: HashSet::new(),
            default_decoration_mode: XdgDecorationMode::ClientSide,
            fullscreen_requests: Vec::new(),
            toplevel_outputs: HashMap::new(),
            requested_decoration_modes: HashMap::new(),
            popup_reposition_requests: Vec::new(),
            move_requests: Vec::new(),
            popup_grabs: Vec::new(),
            client_clipboard_mimes: None,
            client_primary_mimes: None,
            active_client_clipboard_source: None,
            active_client_primary_source: None,
            clipboard_new_selection_seq: 0,
            primary_new_selection_seq: 0,
            client_clipboard_set_count: 0,
            client_primary_set_count: 0,
            dc_ext_set_count: 0,
            dc_wlr_set_count: 0,
            dc_device_destroy_count: 0,
            last_dnd_drop_validated: None,
            ext_dc_devices: Vec::new(),
            wlr_dc_devices: Vec::new(),
            dc_clipboard: None,
            dc_primary: None,
            active_dnd: None,
            active_writers: Vec::new(),
            withhold_frame_callbacks: false,
            held_frame_callbacks: Vec::new(),
            protocol_monitor: LiveProtocolMonitor::new(),
        };

        Self { display, state }
    }

    pub fn insert_client(&mut self, stream: UnixStream) -> Client {
        let disconnected_clients = self.state.protocol_monitor.disconnected_clients_handle();
        self.display
            .handle()
            .insert_client(
                stream,
                Arc::new(MockClientData {
                    compositor_state: CompositorClientState::default(),
                    disconnected_clients,
                }),
            )
            .expect("Failed to insert client into mock host display.")
    }

    pub fn dispatch(&mut self) {
        self.display
            .dispatch_clients(&mut self.state)
            .expect("Mock host dispatch_clients failed.");
        self.state.protocol_monitor.reap_disconnected_clients();
        self.state.poll_transfers();
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn protocol_oracle(&self) -> &WaylandHostOracle {
        self.state.protocol_monitor.oracle()
    }

    pub fn protocol_oracle_error(&self) -> Option<WaylandHostError> {
        self.state.protocol_monitor.first_error()
    }

    pub fn observed_protocol_requests(&self) -> usize {
        self.state.protocol_monitor.observed_request_count()
    }

    pub fn active_pointer_constraint_count(&self) -> usize {
        self.state.pc_constraints.len()
    }

    pub fn active_dnd_grab_count(&self) -> usize {
        let host_dnd = usize::from(
            self.state
                .active_dnd
                .as_ref()
                .is_some_and(|active| active.grab_active),
        );
        let pointer_grabbed = usize::from(
            self.state
                .seat
                .get_pointer()
                .is_some_and(|p| p.is_grabbed()),
        );
        let toplevel_drags = self
            .state
            .xdg_toplevel_drags
            .values()
            .filter(|entry| entry.active)
            .count();
        host_dnd.max(pointer_grabbed) + toplevel_drags
    }

    pub fn has_active_client_selection(&self) -> bool {
        self.state.active_client_clipboard_source.is_some()
            || self.state.active_client_primary_source.is_some()
    }

    pub fn live_surface_count(&self) -> usize {
        self.state.protocol_monitor.oracle().live_surface_count()
    }

    pub fn live_subsurface_count(&self) -> usize {
        self.state.protocol_monitor.oracle().live_subsurface_count()
    }

    pub fn total_host_protocol_errors(&self) -> usize {
        usize::from(self.protocol_oracle_error().is_some())
            + self.total_xdg_session_protocol_errors()
            + self.state.pc_already_constrained_errors
            + self.state.pc_destroyed_after_surface
            + self.state.ksi_already_inhibited_errors
            + self.state.ksi_destroyed_after_surface
            + self.state.ii_destroyed_after_surface
            + self.state.xdg_dialog_already_used_errors
            + self.state.xdg_dialog_destroyed_after_toplevel
            + self.state.xdg_toplevel_drag_invalid_source_errors
            + self.state.xdg_toplevel_drag_toplevel_attached_errors
            + self.state.xdg_toplevel_drag_ongoing_drag_errors
            + self.state.syncobj_protocol_violations
            + self.state.syncobj_surface_destroyed_after_surface
    }

    pub fn client_has_bound_seat_devices(&self, client: &Client) -> bool {
        let has_pointer = self
            .state
            .seat
            .get_pointer()
            .is_some_and(|pointer| pointer.client_pointers(client).next().is_some());
        let has_keyboard = self
            .state
            .seat
            .get_keyboard()
            .is_some_and(|keyboard| keyboard.client_keyboards(client).next().is_some());
        has_pointer && has_keyboard
    }

    pub fn advertises_touch(&self) -> bool {
        self.state.seat.get_touch().is_some()
    }

    pub fn add_touch(&mut self) {
        if self.state.seat.get_touch().is_none() {
            self.state.seat.add_touch();
        }
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn remove_touch(&mut self) {
        self.state.seat.remove_touch();
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn touch_resource_count(&self, client: &Client) -> usize {
        self.state.seat.get_touch().map_or(0, |touch| {
            touch
                .client_touch(client)
                .filter(Resource::is_alive)
                .count()
        })
    }

    pub fn client_has_bound_touch(&self, client: &Client) -> bool {
        self.touch_resource_count(client) > 0
    }

    pub fn touch_down(&mut self, surface: &WlSurface, time: u32, id: i32, x: f64, y: f64) -> u32 {
        let touch = self
            .state
            .seat
            .get_touch()
            .expect("Mock host seat missing touch.");
        let client = surface
            .client()
            .expect("Mock host touch surface missing client.");
        let serial: u32 = SERIAL_COUNTER.next_serial().into();
        for res in touch.client_touch(&client) {
            if res.is_alive() {
                res.down(serial, time, surface, id, x, y);
            }
        }
        serial
    }

    pub fn touch_motion(&mut self, surface: &WlSurface, time: u32, id: i32, x: f64, y: f64) {
        let touch = self
            .state
            .seat
            .get_touch()
            .expect("Mock host seat missing touch.");
        let client = surface
            .client()
            .expect("Mock host touch surface missing client.");
        for res in touch.client_touch(&client) {
            if res.is_alive() {
                res.motion(time, id, x, y);
            }
        }
    }

    pub fn touch_shape(&mut self, surface: &WlSurface, id: i32, major: f64, minor: f64) {
        let touch = self
            .state
            .seat
            .get_touch()
            .expect("Mock host seat missing touch.");
        let client = surface
            .client()
            .expect("Mock host touch surface missing client.");
        for res in touch.client_touch(&client) {
            if res.is_alive() {
                res.shape(id, major, minor);
            }
        }
    }

    pub fn touch_orientation(&mut self, surface: &WlSurface, id: i32, orientation: f64) {
        let touch = self
            .state
            .seat
            .get_touch()
            .expect("Mock host seat missing touch.");
        let client = surface
            .client()
            .expect("Mock host touch surface missing client.");
        for res in touch.client_touch(&client) {
            if res.is_alive() {
                res.orientation(id, orientation);
            }
        }
    }

    pub fn touch_up(&mut self, surface: &WlSurface, time: u32, id: i32) -> u32 {
        let touch = self
            .state
            .seat
            .get_touch()
            .expect("Mock host seat missing touch.");
        let client = surface
            .client()
            .expect("Mock host touch surface missing client.");
        let serial: u32 = SERIAL_COUNTER.next_serial().into();
        for res in touch.client_touch(&client) {
            if res.is_alive() {
                res.up(serial, time, id);
            }
        }
        serial
    }

    pub fn touch_frame(&mut self, surface: &WlSurface) {
        let touch = self
            .state
            .seat
            .get_touch()
            .expect("Mock host seat missing touch.");
        let client = surface
            .client()
            .expect("Mock host touch surface missing client.");
        for res in touch.client_touch(&client) {
            if res.is_alive() {
                res.frame();
            }
        }
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn touch_cancel(&mut self, surface: &WlSurface) {
        let touch = self
            .state
            .seat
            .get_touch()
            .expect("Mock host seat missing touch.");
        let client = surface
            .client()
            .expect("Mock host touch surface missing client.");
        for res in touch.client_touch(&client) {
            if res.is_alive() {
                res.cancel();
            }
        }
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn set_data_device_focus(&mut self, client: Option<Client>) {
        data_device::set_data_device_focus(&self.state.dh, &self.state.seat, client.clone());
        primary_selection::set_primary_focus(&self.state.dh, &self.state.seat, client);
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn toplevel_count(&self) -> usize {
        self.state.toplevels.len()
    }

    pub fn toplevel_surface(&self, idx: usize) -> WlSurface {
        self.state.toplevels[idx].wl_surface().clone()
    }

    pub fn toplevel_xdg_id(&self, idx: usize) -> ObjectId {
        self.state.toplevels[idx].xdg_toplevel().id()
    }

    pub fn toplevel_child_surface_count(&self, idx: usize) -> usize {
        let root = self.state.toplevels[idx].wl_surface();
        let mut count = 0usize;
        compositor::with_surface_tree_downward(
            root,
            (),
            |_, _, _| TraversalAction::DoChildren(()),
            |surface, _, _| {
                if surface != root {
                    count += 1;
                }
            },
            |_, _, _| true,
        );
        count
    }

    pub fn toplevel_child_surface(&self, idx: usize, child_idx: usize) -> WlSurface {
        let root = self.state.toplevels[idx].wl_surface();
        let mut children = Vec::new();
        compositor::with_surface_tree_downward(
            root,
            (),
            |_, _, _| TraversalAction::DoChildren(()),
            |surface, _, _| {
                if surface != root {
                    children.push(surface.clone());
                }
            },
            |_, _, _| true,
        );
        children[child_idx].clone()
    }

    pub fn toplevel_title(&self, idx: usize) -> Option<String> {
        let surface = self.state.toplevels[idx].wl_surface();
        compositor::with_states(surface, |data| {
            data.data_map
                .get::<XdgToplevelSurfaceData>()
                .expect("Toplevel missing XdgToplevelSurfaceData.")
                .lock()
                .unwrap()
                .title
                .clone()
        })
    }

    pub fn toplevel_app_id(&self, idx: usize) -> Option<String> {
        let surface = self.state.toplevels[idx].wl_surface();
        compositor::with_states(surface, |data| {
            data.data_map
                .get::<XdgToplevelSurfaceData>()
                .expect("Toplevel missing XdgToplevelSurfaceData.")
                .lock()
                .unwrap()
                .app_id
                .clone()
        })
    }

    pub fn toplevel_parent_surface_id(&self, idx: usize) -> Option<ObjectId> {
        let surface = self.state.toplevels[idx].wl_surface();
        compositor::with_states(surface, |data| {
            data.data_map
                .get::<XdgToplevelSurfaceData>()
                .expect("Toplevel missing XdgToplevelSurfaceData.")
                .lock()
                .unwrap()
                .parent
                .as_ref()
                .map(Resource::id)
        })
    }

    pub fn toplevel_surface_id(&self, idx: usize) -> ObjectId {
        self.state.toplevels[idx].wl_surface().id()
    }

    pub fn toplevel_has_decoration(&self, idx: usize) -> bool {
        let id = self.state.toplevels[idx].wl_surface().id();
        self.state.decorated_surfaces.contains(&id)
    }

    pub fn toplevel_total_commit_count(&self, idx: usize) -> usize {
        let id = self.state.toplevels[idx].wl_surface().id();
        self.state
            .surfaces
            .get(&id)
            .map_or(0, |rec| rec.total_commit_count)
    }

    pub fn toplevel_requested_decoration_mode(&self, idx: usize) -> Option<XdgDecorationMode> {
        let id = self.state.toplevels[idx].wl_surface().id();
        self.state.requested_decoration_modes.get(&id).copied()
    }

    pub fn toplevel_output_name(&self, idx: usize) -> Option<String> {
        let id = self.state.toplevels.get(idx)?.wl_surface().id();
        self.state.toplevel_outputs.get(&id).cloned()
    }

    pub fn toplevel_is_fullscreen(&self, idx: usize) -> bool {
        self.state.toplevels.get(idx).is_some_and(|tl| {
            tl.with_pending_state(|state| state.states.contains(xdg_toplevel::State::Fullscreen))
        })
    }

    pub fn fullscreen_requests(&self) -> &[(ObjectId, Option<String>, bool)] {
        &self.state.fullscreen_requests
    }

    pub fn toplevel_buffer(&self, idx: usize) -> Option<&HostBufferSnapshot> {
        let id = self.state.toplevels[idx].wl_surface().id();
        self.state.surfaces.get(&id)?.buffer.as_ref()
    }

    pub fn toplevel_single_pixel_buffer(&self, idx: usize) -> Option<&HostSinglePixelSnapshot> {
        let id = self.state.toplevels[idx].wl_surface().id();
        self.state.surfaces.get(&id)?.single_pixel_buffer.as_ref()
    }

    pub fn advertises_toplevel_icon(&self) -> bool {
        self.state.toplevel_icon_global.is_some()
    }

    pub fn advertises_pointer_gestures(&self) -> bool {
        self.state.pointer_gestures_global.is_some()
    }

    pub fn client_has_bound_pointer_gestures(&self, client: &Client) -> bool {
        let Some(version) = self.state.pointer_gestures_version else {
            return true;
        };
        let has_swipe = self
            .state
            .pg_swipes
            .iter()
            .any(|g| g.is_alive() && g.client().as_ref() == Some(client));
        let has_pinch = self
            .state
            .pg_pinches
            .iter()
            .any(|g| g.is_alive() && g.client().as_ref() == Some(client));
        let has_hold = version < 3
            || self
                .state
                .pg_holds
                .iter()
                .any(|g| g.is_alive() && g.client().as_ref() == Some(client));
        has_swipe && has_pinch && has_hold
    }

    pub fn send_swipe_begin(&mut self, surface: &WlSurface, time: u32, fingers: u32) -> u32 {
        let serial: u32 = SERIAL_COUNTER.next_serial().into();
        self.state.last_pointer_gesture_serial = Some(serial);
        let target_client = surface.client();
        for g in &self.state.pg_swipes {
            if g.is_alive() && g.client() == target_client {
                g.begin(serial, time, surface, fingers);
            }
        }
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
        serial
    }

    pub fn send_swipe_update(&mut self, surface: &WlSurface, time: u32, dx: f64, dy: f64) {
        let target_client = surface.client();
        for g in &self.state.pg_swipes {
            if g.is_alive() && g.client() == target_client {
                g.update(time, dx, dy);
            }
        }
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn send_swipe_end(&mut self, surface: &WlSurface, time: u32, cancelled: bool) -> u32 {
        let serial: u32 = SERIAL_COUNTER.next_serial().into();
        self.state.last_pointer_gesture_serial = Some(serial);
        let target_client = surface.client();
        for g in &self.state.pg_swipes {
            if g.is_alive() && g.client() == target_client {
                g.end(serial, time, i32::from(cancelled));
            }
        }
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
        serial
    }

    pub fn send_pinch_begin(&mut self, surface: &WlSurface, time: u32, fingers: u32) -> u32 {
        let serial: u32 = SERIAL_COUNTER.next_serial().into();
        self.state.last_pointer_gesture_serial = Some(serial);
        let target_client = surface.client();
        for g in &self.state.pg_pinches {
            if g.is_alive() && g.client() == target_client {
                g.begin(serial, time, surface, fingers);
            }
        }
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
        serial
    }

    pub fn send_pinch_update(
        &mut self,
        surface: &WlSurface,
        time: u32,
        dx: f64,
        dy: f64,
        scale: f64,
        rotation: f64,
    ) {
        let target_client = surface.client();
        for g in &self.state.pg_pinches {
            if g.is_alive() && g.client() == target_client {
                g.update(time, dx, dy, scale, rotation);
            }
        }
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn send_pinch_end(&mut self, surface: &WlSurface, time: u32, cancelled: bool) -> u32 {
        let serial: u32 = SERIAL_COUNTER.next_serial().into();
        self.state.last_pointer_gesture_serial = Some(serial);
        let target_client = surface.client();
        for g in &self.state.pg_pinches {
            if g.is_alive() && g.client() == target_client {
                g.end(serial, time, i32::from(cancelled));
            }
        }
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
        serial
    }

    pub fn send_hold_begin(&mut self, surface: &WlSurface, time: u32, fingers: u32) -> u32 {
        let serial: u32 = SERIAL_COUNTER.next_serial().into();
        self.state.last_pointer_gesture_serial = Some(serial);
        let target_client = surface.client();
        for g in &self.state.pg_holds {
            if g.is_alive() && g.client() == target_client {
                g.begin(serial, time, surface, fingers);
            }
        }
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
        serial
    }

    pub fn send_hold_end(&mut self, surface: &WlSurface, time: u32, cancelled: bool) -> u32 {
        let serial: u32 = SERIAL_COUNTER.next_serial().into();
        self.state.last_pointer_gesture_serial = Some(serial);
        let target_client = surface.client();
        for g in &self.state.pg_holds {
            if g.is_alive() && g.client() == target_client {
                g.end(serial, time, i32::from(cancelled));
            }
        }
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
        serial
    }

    pub fn advertises_relative_pointer(&self) -> bool {
        self.state.relative_pointer_global.is_some()
    }

    pub fn client_has_bound_relative_pointer(&self, client: &Client) -> bool {
        if self.state.relative_pointer_global.is_none() {
            return true;
        }
        self.state
            .rp_pointers
            .iter()
            .any(|rp| rp.is_alive() && rp.client().as_ref() == Some(client))
    }

    fn emit_relative_motion_unflushed(
        &self,
        surface: &WlSurface,
        utime: u64,
        dx: f64,
        dy: f64,
        dx_unaccel: f64,
        dy_unaccel: f64,
    ) {
        let utime_hi = (utime >> 32) as u32;
        let utime_lo = utime as u32;
        let target_client = surface.client();
        for rp in &self.state.rp_pointers {
            if rp.is_alive() && rp.client() == target_client {
                rp.relative_motion(utime_hi, utime_lo, dx, dy, dx_unaccel, dy_unaccel);
            }
        }
    }

    /// Sends a standalone `zwp_relative_pointer_v1.relative_motion` with NO
    /// trailing `wl_pointer.frame` (explicitly permitted by the protocol spec).
    pub fn send_relative_motion(
        &mut self,
        surface: &WlSurface,
        utime: u64,
        dx: f64,
        dy: f64,
        dx_unaccel: f64,
        dy_unaccel: f64,
    ) {
        self.emit_relative_motion_unflushed(surface, utime, dx, dy, dx_unaccel, dy_unaccel);
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    /// Sends `wl_pointer.enter` (or `motion`), then
    /// `zwp_relative_pointer_v1.relative_motion`, then `wl_pointer.frame` in
    /// one atomic Wayland frame.
    #[allow(clippy::too_many_arguments)]
    pub fn pointer_motion_with_relative(
        &mut self,
        surface: &WlSurface,
        x: f64,
        y: f64,
        utime: u64,
        dx: f64,
        dy: f64,
        dx_unaccel: f64,
        dy_unaccel: f64,
    ) {
        let pointer = self
            .state
            .seat
            .get_pointer()
            .expect("Mock host seat missing pointer.");
        let before_focus = pointer.current_focus();
        let serial = SERIAL_COUNTER.next_serial();
        if before_focus.as_ref() != Some(surface) {
            self.state.last_pointer_enter_serial = Some(serial.into());
        }
        let time = self.state.now_input_time();
        pointer.motion(
            &mut self.state,
            Some((surface.clone(), (0.0, 0.0).into())),
            &MotionEvent {
                location: (x, y).into(),
                serial,
                time,
            },
        );
        let after_focus = pointer.current_focus();
        self.state
            .protocol_monitor
            .on_pointer_focus_transition(before_focus.as_ref(), after_focus.as_ref());
        self.emit_relative_motion_unflushed(surface, utime, dx, dy, dx_unaccel, dy_unaccel);
        pointer.frame(&mut self.state);
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    /// Sends `wl_pointer.button`, then
    /// `zwp_relative_pointer_v1.relative_motion`, then `wl_pointer.frame` in
    /// one atomic Wayland frame.
    #[allow(clippy::too_many_arguments)]
    pub fn pointer_button_with_relative(
        &mut self,
        surface: &WlSurface,
        button: u32,
        pressed: bool,
        utime: u64,
        dx: f64,
        dy: f64,
        dx_unaccel: f64,
        dy_unaccel: f64,
    ) {
        let pointer = self
            .state
            .seat
            .get_pointer()
            .expect("Mock host seat missing pointer.");
        let serial = SERIAL_COUNTER.next_serial();
        self.state.last_pointer_button_serial = Some(serial.into());
        let time = self.state.now_input_time();
        pointer.button(
            &mut self.state,
            &ButtonEvent {
                button,
                state: if pressed {
                    ButtonState::Pressed
                } else {
                    ButtonState::Released
                },
                serial,
                time,
            },
        );
        self.emit_relative_motion_unflushed(surface, utime, dx, dy, dx_unaccel, dy_unaccel);
        pointer.frame(&mut self.state);
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn advertises_pointer_constraints(&self) -> bool {
        self.state.pointer_constraints_global.is_some()
    }

    pub fn client_has_bound_pointer_constraints(&self, client: &Client) -> bool {
        if self.state.pointer_constraints_global.is_none() {
            return true;
        }
        self.state
            .pc_managers
            .iter()
            .any(|mgr| mgr.is_alive() && mgr.client().as_ref() == Some(client))
    }

    pub fn advertises_pointer_warp(&self) -> bool {
        self.state.pointer_warp_global.is_some()
    }

    pub fn client_has_bound_pointer_warp(&self, client: &Client) -> bool {
        if self.state.pointer_warp_global.is_none() {
            return true;
        }
        self.state
            .pw_proxies
            .iter()
            .any(|mgr| mgr.is_alive() && mgr.client().as_ref() == Some(client))
    }

    pub fn advertises_fixes(&self) -> bool {
        self.state.fixes_state.is_some()
    }

    pub fn client_object_count(&self, client: &Client, iface: &str) -> usize {
        let mut count = 0;
        if self
            .display
            .handle()
            .backend_handle()
            .with_all_objects_for(client.id(), |obj| {
                if obj.interface().name == iface {
                    count += 1;
                }
            })
            .is_err()
        {
            return 0;
        }
        count
    }

    pub fn client_has_bound_fixes(&self, client: &Client) -> bool {
        if self.state.fixes_state.is_none() {
            return true;
        }
        self.client_object_count(client, "wl_fixes") > 0
    }

    pub fn add_extra_output(&mut self, name: &str) -> (Output, GlobalId) {
        self.add_extra_output_at(name, (1920, 0))
    }

    pub fn add_extra_output_at(&mut self, name: &str, location: (i32, i32)) -> (Output, GlobalId) {
        let output = Output::new(
            name.to_string(),
            PhysicalProperties {
                size: (400, 300).into(),
                subpixel: Subpixel::HorizontalRgb,
                make: "MockVendor".to_string(),
                model: "MockExtra".to_string(),
                serial_number: String::new(),
            },
        );
        let mode = OutputMode {
            size: (1280, 720).into(),
            refresh: 60_000,
        };
        output.change_current_state(
            Some(mode),
            Some(Transform::Normal),
            Some(OutputScale::Integer(1)),
            Some(location.into()),
        );
        output.set_preferred(mode);
        let global = output.create_global::<MockHostState>(&self.display.handle());
        self.state
            .extra_outputs
            .push((output.clone(), global.clone()));
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
        (output, global)
    }

    pub fn remove_extra_output(&mut self, global: GlobalId) {
        self.state.extra_outputs.retain(|(_, id)| id != &global);
        self.display.handle().remove_global::<MockHostState>(global);
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn advertises_text_input(&self) -> bool {
        self.state.text_input_global.is_some()
    }

    pub fn client_has_bound_text_input(&self, client: &Client) -> bool {
        if self.state.text_input_global.is_none() {
            return true;
        }
        self.state
            .ti_proxies
            .iter()
            .any(|ti| ti.is_alive() && ti.client().as_ref() == Some(client))
    }

    pub fn advertises_idle_inhibit(&self) -> bool {
        self.state.idle_inhibit_global.is_some()
    }

    pub fn client_has_bound_idle_inhibit(&self, client: &Client) -> bool {
        if self.state.idle_inhibit_global.is_none() {
            return true;
        }
        self.state
            .ii_managers
            .iter()
            .any(|mgr| mgr.is_alive() && mgr.client().as_ref() == Some(client))
    }

    pub fn is_surface_idle_inhibited(&self, surface: &WlSurface) -> bool {
        self.surface_idle_inhibitor_count(surface) > 0
    }

    pub fn surface_idle_inhibitor_count(&self, surface: &WlSurface) -> usize {
        self.state
            .ii_active
            .get(&surface.id())
            .copied()
            .unwrap_or(0)
    }

    pub fn active_idle_inhibitor_count(&self) -> usize {
        self.state.ii_active.values().copied().sum()
    }

    pub fn advertises_idle_notify(&self) -> bool {
        self.state.idle_notify_global.is_some()
    }

    pub fn client_has_bound_idle_notify(&self, client: &Client) -> bool {
        if self.state.idle_notify_global.is_none() {
            return true;
        }
        self.state
            .in_managers
            .iter()
            .any(|mgr| mgr.is_alive() && mgr.client().as_ref() == Some(client))
    }

    pub fn active_idle_notification_count(&self) -> usize {
        self.state
            .in_notifications
            .iter()
            .filter(|(_, notif)| notif.is_alive())
            .count()
    }

    pub fn has_idle_notification(&self, timeout_ms: u32, ignore_inhibitors: bool) -> bool {
        let target = IdleNotifyKey {
            timeout_ms,
            ignore_inhibitors,
        };
        self.state
            .in_notifications
            .iter()
            .any(|(key, notif)| *key == target && notif.is_alive())
    }

    pub fn send_idle_notify_idled(&mut self, timeout_ms: u32, ignore_inhibitors: bool) {
        let target = IdleNotifyKey {
            timeout_ms,
            ignore_inhibitors,
        };
        let mut sent = 0usize;
        for (key, notif) in &self.state.in_notifications {
            if *key == target && notif.is_alive() {
                notif.idled();
                sent += 1;
            }
        }
        assert!(
            sent > 0,
            "Mock host missing live ext_idle_notification_v1 for {target:?}.",
        );
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn send_idle_notify_resumed(&mut self, timeout_ms: u32, ignore_inhibitors: bool) {
        let target = IdleNotifyKey {
            timeout_ms,
            ignore_inhibitors,
        };
        let mut sent = 0usize;
        for (key, notif) in &self.state.in_notifications {
            if *key == target && notif.is_alive() {
                notif.resumed();
                sent += 1;
            }
        }
        assert!(
            sent > 0,
            "Mock host missing live ext_idle_notification_v1 for {target:?}.",
        );
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn advertises_tablet(&self) -> bool {
        self.state.tablet_manager_global.is_some()
    }

    pub fn client_has_bound_tablet(&self, client: &Client) -> bool {
        if self.state.tablet_manager_global.is_none() {
            return true;
        }
        self.state
            .tablet_seats
            .iter()
            .any(|seat| seat.is_alive() && seat.client().as_ref() == Some(client))
    }

    pub fn next_serial(&self) -> u32 {
        SERIAL_COUNTER.next_serial().into()
    }

    pub fn flush_clients(&mut self) {
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn create_tablet(&mut self) -> ZwpTabletV2 {
        let seat = self
            .state
            .tablet_seats
            .iter()
            .find(|s| s.is_alive())
            .cloned()
            .expect("Mock host missing live zwp_tablet_seat_v2.");
        let client = seat
            .client()
            .expect("Mock host zwp_tablet_seat_v2 missing client.");
        let tablet = client
            .create_resource::<ZwpTabletV2, _, MockHostState>(&self.state.dh, seat.version(), ())
            .expect("Failed to create mock host zwp_tablet_v2.");
        seat.tablet_added(&tablet);
        tablet
    }

    pub fn create_tablet_tool(&mut self) -> ZwpTabletToolV2 {
        let seat = self
            .state
            .tablet_seats
            .iter()
            .find(|s| s.is_alive())
            .cloned()
            .expect("Mock host missing live zwp_tablet_seat_v2.");
        let client = seat
            .client()
            .expect("Mock host zwp_tablet_seat_v2 missing client.");
        let tool = client
            .create_resource::<ZwpTabletToolV2, _, MockHostState>(
                &self.state.dh,
                seat.version(),
                (),
            )
            .expect("Failed to create mock host zwp_tablet_tool_v2.");
        seat.tool_added(&tool);
        tool
    }

    pub fn create_tablet_pad(
        &mut self,
        path: &str,
        buttons: u32,
        group_specs: &[(Vec<u32>, u32, u32, u32, u32)],
    ) -> MockHostPad {
        let seat = self
            .state
            .tablet_seats
            .iter()
            .find(|s| s.is_alive())
            .cloned()
            .expect("Mock host missing live zwp_tablet_seat_v2.");
        let client = seat
            .client()
            .expect("Mock host zwp_tablet_seat_v2 missing client.");
        let version = seat.version();
        let pad = client
            .create_resource::<ZwpTabletPadV2, _, MockHostState>(&self.state.dh, version, ())
            .expect("Failed to create mock host zwp_tablet_pad_v2.");
        seat.pad_added(&pad);
        pad.path(path.to_string());
        pad.buttons(buttons);

        let mut groups = Vec::with_capacity(group_specs.len());
        for (group_buttons, ring_count, strip_count, dial_count, modes) in group_specs {
            let group = client
                .create_resource::<ZwpTabletPadGroupV2, _, MockHostState>(
                    &self.state.dh,
                    version,
                    (),
                )
                .expect("Failed to create mock host zwp_tablet_pad_group_v2.");
            pad.group(&group);
            let mut raw_buttons = Vec::with_capacity(group_buttons.len() * 4);
            for button in group_buttons {
                raw_buttons.extend_from_slice(&button.to_ne_bytes());
            }
            group.buttons(raw_buttons);

            let mut rings = Vec::with_capacity(*ring_count as usize);
            for _ in 0..*ring_count {
                let ring = client
                    .create_resource::<ZwpTabletPadRingV2, _, MockHostState>(
                        &self.state.dh,
                        version,
                        (),
                    )
                    .expect("Failed to create mock host zwp_tablet_pad_ring_v2.");
                group.ring(&ring);
                rings.push(ring);
            }

            let mut strips = Vec::with_capacity(*strip_count as usize);
            for _ in 0..*strip_count {
                let strip = client
                    .create_resource::<ZwpTabletPadStripV2, _, MockHostState>(
                        &self.state.dh,
                        version,
                        (),
                    )
                    .expect("Failed to create mock host zwp_tablet_pad_strip_v2.");
                group.strip(&strip);
                strips.push(strip);
            }

            let mut dials = Vec::new();
            if version >= 2 {
                for _ in 0..*dial_count {
                    let dial = client
                        .create_resource::<ZwpTabletPadDialV2, _, MockHostState>(
                            &self.state.dh,
                            version,
                            (),
                        )
                        .expect("Failed to create mock host zwp_tablet_pad_dial_v2.");
                    group.dial(&dial);
                    dials.push(dial);
                }
            }

            group.modes(*modes);
            group.done();
            groups.push(MockHostPadGroup {
                group,
                rings,
                strips,
                dials,
            });
        }

        pad.done();
        self.flush_clients();
        MockHostPad { pad, groups }
    }

    pub fn advertises_keyboard_shortcuts_inhibit(&self) -> bool {
        self.state.keyboard_shortcuts_inhibit_global.is_some()
    }

    pub fn client_has_bound_keyboard_shortcuts_inhibit(&self, client: &Client) -> bool {
        if self.state.keyboard_shortcuts_inhibit_global.is_none() {
            return true;
        }
        self.state
            .ksi_managers
            .iter()
            .any(|mgr| mgr.is_alive() && mgr.client().as_ref() == Some(client))
    }

    pub fn is_surface_keyboard_shortcuts_inhibited(&self, surface: &WlSurface) -> bool {
        self.state
            .ksi_inhibitors
            .get(&surface.id())
            .is_some_and(Resource::is_alive)
    }

    pub fn active_keyboard_shortcuts_inhibitor_count(&self) -> usize {
        self.state
            .ksi_inhibitors
            .values()
            .filter(|res| res.is_alive())
            .count()
    }

    pub fn activate_keyboard_shortcuts_inhibitor(&mut self, surface: &WlSurface) {
        let inhibitor = self
            .state
            .ksi_inhibitors
            .get(&surface.id())
            .expect("Mock host missing keyboard shortcuts inhibitor for surface.");
        inhibitor.active();
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn deactivate_keyboard_shortcuts_inhibitor(&mut self, surface: &WlSurface) {
        let inhibitor = self
            .state
            .ksi_inhibitors
            .get(&surface.id())
            .expect("Mock host missing keyboard shortcuts inhibitor for surface.");
        inhibitor.inactive();
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn advertises_system_bell(&self) -> bool {
        self.state.system_bell_global.is_some()
    }

    pub fn client_has_bound_system_bell(&self, client: &Client) -> bool {
        if self.state.system_bell_global.is_none() {
            return true;
        }
        self.state
            .sb_proxies
            .iter()
            .any(|bell| bell.is_alive() && bell.client().as_ref() == Some(client))
    }

    pub fn advertises_toplevel_tag(&self) -> bool {
        self.state.toplevel_tag_global.is_some()
    }

    pub fn client_has_bound_toplevel_tag(&self, client: &Client) -> bool {
        if self.state.toplevel_tag_global.is_none() {
            return true;
        }
        self.state
            .toplevel_tag_proxies
            .iter()
            .any(|mgr| mgr.is_alive() && mgr.client().as_ref() == Some(client))
    }

    pub fn advertises_xdg_dialog(&self) -> bool {
        self.state.xdg_dialog_global.is_some()
    }

    pub fn client_has_bound_xdg_dialog(&self, client: &Client) -> bool {
        if self.state.xdg_dialog_global.is_none() {
            return true;
        }
        self.state
            .xdg_dialog_proxies
            .iter()
            .any(|mgr| mgr.is_alive() && mgr.client().as_ref() == Some(client))
    }

    pub fn advertises_xdg_session_manager(&self) -> bool {
        self.state.xdg_session_manager_global.is_some()
            || self.state.xx_session_manager_global.is_some()
    }

    pub fn client_has_bound_xdg_session_manager(&self, client: &Client) -> bool {
        if self.state.xdg_session_manager_global.is_some() {
            return self
                .state
                .xdg_session_manager_proxies
                .iter()
                .any(|mgr| mgr.is_alive() && mgr.client().as_ref() == Some(client));
        }
        if self.state.xx_session_manager_global.is_some() {
            return self
                .state
                .xx_session_manager_proxies
                .iter()
                .any(|mgr| mgr.is_alive() && mgr.client().as_ref() == Some(client));
        }
        true
    }

    pub fn flush_deferred_xdg_session_replies(&mut self) -> usize {
        let replies = mem::take(&mut self.state.deferred_xdg_session_replies);
        let count = replies.len();
        for (res, created_sid) in replies {
            if let Some(sid) = created_sid {
                res.created(sid);
                self.state.xdg_session_created_count += 1;
            } else {
                res.restored();
                self.state.xdg_session_restored_count += 1;
            }
        }
        if count > 0 {
            self.display
                .flush_clients()
                .expect("Mock host flush_clients failed.");
        }
        count
    }

    pub fn remove_xdg_session_manager_global(&mut self) {
        if let Some(global) = self.state.xdg_session_manager_global.take() {
            self.display.handle().remove_global::<MockHostState>(global);
            self.display
                .flush_clients()
                .expect("Mock host flush_clients failed.");
        }
    }

    pub fn replace_active_xdg_session(&mut self, session_id: &str) -> bool {
        let target_oid = self
            .state
            .xdg_sessions_active
            .iter()
            .find_map(|(oid, s)| (!s.inert && s.session_id == session_id).then(|| oid.clone()));
        let Some(target_oid) = target_oid else {
            return false;
        };
        if let Some(session) = self.state.xdg_sessions_active.get_mut(&target_oid) {
            session.inert = true;
            session.resource.replaced();
            self.state.xdg_session_replaced_count += 1;
        }
        self.state.protocol_monitor.on_session_replaced(&target_oid);
        for ts in self.state.xdg_toplevel_sessions.values_mut() {
            if ts.session_res_id == target_oid {
                ts.inert = true;
            }
        }
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
        true
    }

    pub fn set_saved_toplevel_placement(
        &mut self,
        session_id: &str,
        name: &str,
        restored_size: Option<(i32, i32)>,
        restored_maximized: bool,
    ) {
        self.state
            .protocol_monitor
            .seed_persisted_session_name(session_id, name);
        let session = self
            .state
            .xdg_sessions_persisted
            .entry(session_id.to_owned())
            .or_default();
        session.toplevels.insert(
            name.to_owned(),
            MockHostSavedToplevel {
                restored_size,
                restored_maximized,
                restored_output_name: None,
                override_fullscreen_on_restore: false,
            },
        );
    }

    pub fn set_saved_toplevel_output_placement(
        &mut self,
        session_id: &str,
        name: &str,
        restored_size: Option<(i32, i32)>,
        restored_output_name: Option<&str>,
        override_fullscreen_on_restore: bool,
    ) {
        self.state
            .protocol_monitor
            .seed_persisted_session_name(session_id, name);
        let session = self
            .state
            .xdg_sessions_persisted
            .entry(session_id.to_owned())
            .or_default();
        session.toplevels.insert(
            name.to_owned(),
            MockHostSavedToplevel {
                restored_size,
                restored_maximized: false,
                restored_output_name: restored_output_name.map(str::to_owned),
                override_fullscreen_on_restore,
            },
        );
    }

    pub fn saved_toplevel_placement(
        &self,
        session_id: &str,
        name: &str,
    ) -> Option<(Option<(i32, i32)>, bool)> {
        self.state
            .xdg_sessions_persisted
            .get(session_id)
            .and_then(|s| s.toplevels.get(name))
            .map(|saved| (saved.restored_size, saved.restored_maximized))
    }

    pub fn persisted_session_toplevel_names(&self, session_id: &str) -> Vec<String> {
        let mut names: Vec<String> = self
            .state
            .xdg_sessions_persisted
            .get(session_id)
            .map(|s| s.toplevels.keys().cloned().collect())
            .unwrap_or_default();
        names.sort();
        names
    }

    pub fn total_xdg_session_protocol_errors(&self) -> usize {
        self.state.xdg_session_in_use_errors
            + self.state.xdg_session_invalid_session_id_errors
            + self.state.xdg_session_invalid_reason_errors
            + self.state.xdg_session_name_in_use_errors
            + self.state.xdg_session_already_mapped_errors
            + self.state.xdg_session_invalid_name_errors
            + self.state.xdg_session_already_added_errors
            + self.state.xdg_toplevel_session_destroyed_after_toplevel
            + self.state.xdg_session_requests_on_inert
    }

    pub fn advertises_xdg_toplevel_drag(&self) -> bool {
        self.state.xdg_toplevel_drag_global.is_some()
    }

    pub fn client_has_bound_xdg_toplevel_drag(&self, client: &Client) -> bool {
        if self.state.xdg_toplevel_drag_global.is_none() {
            return true;
        }
        self.state
            .xdg_toplevel_drag_proxies
            .iter()
            .any(|mgr| mgr.is_alive() && mgr.client().as_ref() == Some(client))
    }

    pub fn send_text_input_enter(&mut self, surface: &WlSurface) {
        let target_client = surface.client();
        for ti in &self.state.ti_proxies {
            if ti.is_alive() && ti.client() == target_client {
                ti.enter(surface);
            }
        }
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn send_text_input_leave(&mut self, surface: &WlSurface) {
        let target_client = surface.client();
        for ti in &self.state.ti_proxies {
            if ti.is_alive() && ti.client() == target_client {
                ti.leave(surface);
            }
        }
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn send_text_input_done(
        &mut self,
        surface: &WlSurface,
        preedit: Option<(Option<&str>, i32, i32)>,
        commit_string: Option<Option<&str>>,
        delete_surrounding: Option<(u32, u32)>,
        serial: u32,
    ) {
        let target_client = surface.client();
        for ti in &self.state.ti_proxies {
            if ti.is_alive() && ti.client() == target_client {
                if let Some((text, cursor_begin, cursor_end)) = preedit {
                    ti.preedit_string(text.map(str::to_string), cursor_begin, cursor_end);
                }
                if let Some(text) = commit_string {
                    ti.commit_string(text.map(str::to_string));
                }
                if let Some((before, after)) = delete_surrounding {
                    ti.delete_surrounding_text(before, after);
                }
                ti.done(serial);
            }
        }
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn pointer_constraint(&self, surface: &WlSurface) -> Option<&HostPointerConstraintRecord> {
        self.state.pc_constraints.get(&surface.id())
    }

    fn emit_constraint_active_unflushed(&mut self, surface: &WlSurface) {
        let rec = self
            .state
            .pc_constraints
            .get_mut(&surface.id())
            .expect("Mock host missing pointer constraint for surface.");
        rec.active = true;
        if let Some(locked) = &rec.locked_resource {
            locked.locked();
        } else if let Some(confined) = &rec.confined_resource {
            confined.confined();
        }
    }

    pub fn activate_pointer_constraint(&mut self, surface: &WlSurface) {
        self.emit_constraint_active_unflushed(surface);
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn deactivate_pointer_constraint(&mut self, surface: &WlSurface) {
        let rec = self
            .state
            .pc_constraints
            .get_mut(&surface.id())
            .expect("Mock host missing pointer constraint for surface.");
        rec.active = false;
        if let Some(locked) = &rec.locked_resource {
            locked.unlocked();
        } else if let Some(confined) = &rec.confined_resource {
            confined.unconfined();
        }
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    /// Sends `wl_pointer.enter` (or `motion`), then `locked`/`confined`, then
    /// `wl_pointer.frame` in one atomic Wayland frame.
    pub fn pointer_enter_and_activate_constraint(&mut self, surface: &WlSurface, x: f64, y: f64) {
        let pointer = self
            .state
            .seat
            .get_pointer()
            .expect("Mock host seat missing pointer.");
        let before_focus = pointer.current_focus();
        let serial = SERIAL_COUNTER.next_serial();
        if before_focus.as_ref() != Some(surface) {
            self.state.last_pointer_enter_serial = Some(serial.into());
        }
        let time = self.state.now_input_time();
        pointer.motion(
            &mut self.state,
            Some((surface.clone(), (0.0, 0.0).into())),
            &MotionEvent {
                location: (x, y).into(),
                serial,
                time,
            },
        );
        let after_focus = pointer.current_focus();
        self.state
            .protocol_monitor
            .on_pointer_focus_transition(before_focus.as_ref(), after_focus.as_ref());
        self.emit_constraint_active_unflushed(surface);
        pointer.frame(&mut self.state);
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn toplevel_icon(&self, idx: usize) -> Option<&ToplevelIcon> {
        let id = self.state.toplevels[idx].wl_surface().id();
        self.state.surfaces.get(&id)?.toplevel_icon.as_ref()
    }

    pub fn set_initial_toplevel_bounds(&mut self, bounds: Option<(i32, i32)>) {
        self.state.initial_toplevel_bounds = bounds;
    }

    pub fn set_ignore_unmapped_window_geometry(&mut self, ignore: bool) {
        self.state.ignore_unmapped_window_geometry = ignore;
    }

    pub fn toplevel_window_geometry(&self, idx: usize) -> Option<Rectangle<i32, Logical>> {
        let id = self.state.toplevels[idx].wl_surface().id();
        self.state.surfaces.get(&id)?.window_geometry
    }

    pub fn toplevel_window_geometry_on_bufferless_commit(
        &self,
        idx: usize,
    ) -> Option<Rectangle<i32, Logical>> {
        let id = self.state.toplevels[idx].wl_surface().id();
        self.state
            .surfaces
            .get(&id)?
            .window_geometry_on_bufferless_commit
    }

    pub fn toplevel_content_type(&self, idx: usize) -> ContentType {
        let id = self.state.toplevels[idx].wl_surface().id();
        self.state
            .surfaces
            .get(&id)
            .map_or(ContentType::None, |record| record.content_type)
    }

    pub fn toplevel_has_content_type_state(&self, idx: usize) -> bool {
        let id = self.state.toplevels[idx].wl_surface().id();
        self.state
            .surfaces
            .get(&id)
            .is_some_and(|record| record.has_content_type_state)
    }

    pub fn toplevel_alpha_multiplier(&self, idx: usize) -> Option<u32> {
        let id = self.state.toplevels[idx].wl_surface().id();
        self.surface_alpha_multiplier(&id)
    }

    pub fn surface_alpha_multiplier(&self, id: &ObjectId) -> Option<u32> {
        self.state
            .surfaces
            .get(id)
            .and_then(|record| record.alpha_multiplier)
    }

    pub fn toplevel_has_alpha_modifier_state(&self, idx: usize) -> bool {
        let id = self.state.toplevels[idx].wl_surface().id();
        self.state
            .surfaces
            .get(&id)
            .is_some_and(|record| record.has_alpha_modifier_state)
    }

    pub fn toplevel_blur_region(&self, idx: usize) -> Option<Region> {
        let id = self.state.toplevels[idx].wl_surface().id();
        self.state
            .surfaces
            .get(&id)
            .and_then(|record| record.blur_region.clone())
    }

    pub fn toplevel_has_background_effect_state(&self, idx: usize) -> bool {
        let id = self.state.toplevels[idx].wl_surface().id();
        self.state
            .surfaces
            .get(&id)
            .is_some_and(|record| record.has_background_effect_state)
    }

    pub fn toplevel_tag(&self, idx: usize) -> Option<String> {
        let id = self.state.toplevels[idx].wl_surface().id();
        self.state
            .surfaces
            .get(&id)
            .and_then(|record| record.toplevel_tag.clone())
    }

    pub fn toplevel_description(&self, idx: usize) -> Option<String> {
        let id = self.state.toplevels[idx].wl_surface().id();
        self.state
            .surfaces
            .get(&id)
            .and_then(|record| record.toplevel_description.clone())
    }

    pub fn toplevel_tag_set_before_initial_commit(&self, idx: usize) -> bool {
        let id = self.state.toplevels[idx].wl_surface().id();
        self.state
            .surfaces
            .get(&id)
            .is_some_and(|record| record.tag_set_before_initial_commit)
    }

    pub fn toplevel_description_set_before_initial_commit(&self, idx: usize) -> bool {
        let id = self.state.toplevels[idx].wl_surface().id();
        self.state
            .surfaces
            .get(&id)
            .is_some_and(|record| record.description_set_before_initial_commit)
    }

    pub fn toplevel_dialog_hint(
        &self,
        idx: usize,
    ) -> wprs_protocol::serialization::xdg_shell::DialogHint {
        let id = self.state.toplevels[idx].wl_surface().id();
        self.state.surfaces.get(&id).map_or(
            wprs_protocol::serialization::xdg_shell::DialogHint::None,
            |record| record.dialog_hint,
        )
    }

    pub fn toplevel_dialog_set_before_initial_commit(&self, idx: usize) -> bool {
        let id = self.state.toplevels[idx].wl_surface().id();
        self.state
            .surfaces
            .get(&id)
            .is_some_and(|record| record.dialog_set_before_initial_commit)
    }

    pub fn toplevel_has_fractional_scale(&self, idx: usize) -> bool {
        let id = self.state.toplevels[idx].wl_surface().id();
        self.state
            .surfaces
            .get(&id)
            .is_some_and(|record| record.has_fractional_scale)
    }

    pub fn toplevel_viewport_src(&self, idx: usize) -> Option<Rectangle<f64, Logical>> {
        let id = self.state.toplevels[idx].wl_surface().id();
        self.state.surfaces.get(&id)?.viewport_src
    }

    pub fn toplevel_viewport_dst(&self, idx: usize) -> Option<Size<i32, Logical>> {
        let id = self.state.toplevels[idx].wl_surface().id();
        self.state.surfaces.get(&id)?.viewport_dst
    }

    pub fn toplevel_buffer_scale(&self, idx: usize) -> i32 {
        let id = self.state.toplevels[idx].wl_surface().id();
        self.state
            .surfaces
            .get(&id)
            .map_or(1, |record| record.buffer_scale)
    }

    pub fn set_toplevel_fractional_scale(&mut self, idx: usize, scale120: u32) {
        let scale = fractional_scale_to_f64(scale120).expect("Non-zero fractional scale120.");
        let surface = self.state.toplevels[idx].wl_surface().clone();
        compositor::with_states(&surface, |states| {
            fractional_scale::with_fractional_scale(states, |fs| {
                fs.set_preferred_scale(scale);
            });
        });
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn enter_toplevel_on_default_output(&mut self, idx: usize) {
        let surface = self.state.toplevels[idx].wl_surface().clone();
        self.state.default_output.0.enter(&surface);
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn set_default_output_scale(&mut self, scale: i32) {
        self.state.default_output.0.change_current_state(
            None,
            None,
            Some(OutputScale::Integer(scale)),
            None,
        );
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn set_default_output_refresh(&mut self, refresh_mhz: i32) {
        let output = &self.state.default_output.0;
        let old_mode = output
            .current_mode()
            .expect("MockHost default output must have a current mode.");
        let new_mode = OutputMode {
            size: old_mode.size,
            refresh: refresh_mhz,
        };
        if old_mode != new_mode {
            output.delete_mode(old_mode);
        }
        output.set_preferred(new_mode);
        output.change_current_state(Some(new_mode), None, None, None);
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn set_host_presentation_refresh_override(&mut self, refresh_ns: Option<u32>) {
        self.state.host_presentation_refresh_override = refresh_ns;
    }

    pub fn host_presentation_feedback_count(&self) -> usize {
        self.state.host_presentation_feedback_count
    }

    pub fn host_fifo_counts(&self) -> (usize, usize) {
        (
            self.state.host_fifo_set_barrier_count,
            self.state.host_fifo_wait_barrier_count,
        )
    }

    pub fn host_commit_timing_timestamps(&self) -> &[(u64, u32)] {
        &self.state.host_commit_timing_timestamps
    }

    pub fn toplevel_z_order(&self, idx: usize) -> &[ObjectId] {
        let id = self.state.toplevels[idx].wl_surface().id();
        self.state
            .surfaces
            .get(&id)
            .map_or(&[], |record| record.z_order.as_slice())
    }

    pub fn surface_record(&self, id: &ObjectId) -> Option<&HostSurfaceRecord> {
        self.state.surfaces.get(id)
    }

    pub fn toplevel_dmabuf(&self, idx: usize) -> Option<&HostDmabufSnapshot> {
        let id = self.state.toplevels.get(idx)?.wl_surface().id();
        self.state.surfaces.get(&id)?.dmabuf_buffer.as_ref()
    }

    pub fn release_toplevel_active_buffer(&mut self, idx: usize) -> bool {
        let Some(toplevel) = self.state.toplevels.get(idx) else {
            return false;
        };
        let id = toplevel.wl_surface().id();
        let Some(buf) = self
            .state
            .surfaces
            .get_mut(&id)
            .and_then(|record| record.active_buffer.take())
        else {
            return false;
        };
        if buf.is_alive() {
            buf.release();
        }
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
        true
    }

    pub fn set_toplevel_dmabuf_feedback(
        &mut self,
        idx: usize,
        main_device: u64,
        target_device: u64,
        scanout: bool,
        formats: &[Format],
        fallback: &[Format],
    ) {
        let toplevel = self.state.toplevels[idx].clone();
        let surface = toplevel.wl_surface();
        let flags = if scanout {
            HostDmabufTrancheFlags::Scanout
        } else {
            HostDmabufTrancheFlags::Sampling
        };
        let feedback =
            DmabufFeedbackBuilder::new(main_device as libc::dev_t, fallback.iter().copied())
                .add_preference_tranche(
                    target_device as libc::dev_t,
                    flags,
                    formats.iter().copied(),
                    3..=6,
                )
                .build()
                .expect("MockHost per-surface DmabufFeedbackBuilder should succeed.");
        self.state
            .surface_dmabuf_feedback_overrides
            .insert(surface.id(), feedback.clone());
        compositor::with_states(surface, |states| {
            if let Some(surface_feedback) = SurfaceDmabufFeedbackState::from_states(states) {
                surface_feedback.set_feedback(&feedback);
            }
        });
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn send_toplevel_configure(
        &mut self,
        idx: usize,
        size: Option<(i32, i32)>,
        states: &[xdg_toplevel::State],
    ) {
        let toplevel = self.state.toplevels[idx].clone();
        toplevel.with_pending_state(|state| {
            state.size = size.map(Into::into);
            state.states = Default::default();
            for &s in states {
                state.states.set(s);
            }
        });
        self.state.send_toplevel_configure_tracked(&toplevel);
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn send_toplevel_configure_with_bounds(
        &mut self,
        idx: usize,
        size: Option<(i32, i32)>,
        bounds: Option<(i32, i32)>,
        states: &[xdg_toplevel::State],
    ) {
        let toplevel = self.state.toplevels[idx].clone();
        toplevel.with_pending_state(|state| {
            state.size = size.map(Into::into);
            state.bounds = bounds.map(Into::into);
            state.states = Default::default();
            for &s in states {
                state.states.set(s);
            }
        });
        self.state.send_toplevel_configure_tracked(&toplevel);
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn send_toplevel_close(&mut self, idx: usize) {
        self.state.toplevels[idx].send_close();
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn popup_count(&self) -> usize {
        self.state.popups.len()
    }

    pub fn popup_buffer(&self, idx: usize) -> Option<&HostBufferSnapshot> {
        let id = self.state.popups[idx].wl_surface().id();
        self.state.surfaces.get(&id)?.buffer.as_ref()
    }

    pub fn popup_geometry(&self, idx: usize) -> Rectangle<i32, Logical> {
        self.state.popups[idx].with_pending_state(|state| state.geometry)
    }

    pub fn dismiss_popup(&mut self, idx: usize) {
        self.state.popups[idx].send_popup_done();
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn cursor_events(&self) -> &[HostCursorEvent] {
        &self.state.cursor_events
    }

    pub fn clear_cursor_events(&mut self) {
        self.state.cursor_events.clear();
    }

    pub fn pointer_motion(&mut self, surface: &WlSurface, x: f64, y: f64) {
        let pointer = self
            .state
            .seat
            .get_pointer()
            .expect("Mock host seat missing pointer.");
        let before_focus = pointer.current_focus();
        let serial = SERIAL_COUNTER.next_serial();
        if before_focus.as_ref() != Some(surface) {
            self.state.last_pointer_enter_serial = Some(serial.into());
        }
        let time = self.state.now_input_time();
        pointer.motion(
            &mut self.state,
            Some((surface.clone(), (0.0, 0.0).into())),
            &MotionEvent {
                location: (x, y).into(),
                serial,
                time,
            },
        );
        let after_focus = pointer.current_focus();
        self.state
            .protocol_monitor
            .on_pointer_focus_transition(before_focus.as_ref(), after_focus.as_ref());
        pointer.frame(&mut self.state);
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    /// Emits `wl_pointer.leave` on the current focus followed immediately by
    /// `wl_pointer.enter` on `next_surface` within a single `wl_pointer.frame`.
    pub fn pointer_leave_and_enter_same_frame(&mut self, next_surface: &WlSurface, x: f64, y: f64) {
        let pointer = self
            .state
            .seat
            .get_pointer()
            .expect("Mock host seat missing pointer.");
        let time = self.state.now_input_time();

        let before_leave = pointer.current_focus();
        if before_leave.is_some() {
            let leave_serial = SERIAL_COUNTER.next_serial();
            pointer.motion(
                &mut self.state,
                None,
                &MotionEvent {
                    location: (0.0, 0.0).into(),
                    serial: leave_serial,
                    time,
                },
            );
            let after_leave = pointer.current_focus();
            self.state
                .protocol_monitor
                .on_pointer_focus_transition(before_leave.as_ref(), after_leave.as_ref());
        }

        let before_enter = pointer.current_focus();
        let enter_serial = SERIAL_COUNTER.next_serial();
        self.state.last_pointer_enter_serial = Some(enter_serial.into());
        pointer.motion(
            &mut self.state,
            Some((next_surface.clone(), (0.0, 0.0).into())),
            &MotionEvent {
                location: (x, y).into(),
                serial: enter_serial,
                time,
            },
        );
        let after_enter = pointer.current_focus();
        self.state
            .protocol_monitor
            .on_pointer_focus_transition(before_enter.as_ref(), after_enter.as_ref());

        pointer.frame(&mut self.state);
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn pointer_leave(&mut self) {
        let pointer = self
            .state
            .seat
            .get_pointer()
            .expect("Mock host seat missing pointer.");
        let before_focus = pointer.current_focus();
        let serial = SERIAL_COUNTER.next_serial();
        let time = self.state.now_input_time();
        pointer.motion(
            &mut self.state,
            None,
            &MotionEvent {
                location: (0.0, 0.0).into(),
                serial,
                time,
            },
        );
        let after_focus = pointer.current_focus();
        self.state
            .protocol_monitor
            .on_pointer_focus_transition(before_focus.as_ref(), after_focus.as_ref());
        pointer.frame(&mut self.state);
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn pointer_button(&mut self, button: u32, pressed: bool) {
        let pointer = self
            .state
            .seat
            .get_pointer()
            .expect("Mock host seat missing pointer.");
        let serial = SERIAL_COUNTER.next_serial();
        self.state.last_pointer_button_serial = Some(serial.into());
        let time = self.state.now_input_time();
        pointer.button(
            &mut self.state,
            &ButtonEvent {
                button,
                state: if pressed {
                    ButtonState::Pressed
                } else {
                    ButtonState::Released
                },
                serial,
                time,
            },
        );
        pointer.frame(&mut self.state);
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn pointer_axis_v120(&mut self, axis: Axis, value: f64, v120: i32) {
        let pointer = self
            .state
            .seat
            .get_pointer()
            .expect("Mock host seat missing pointer.");
        let time = self.state.now_input_time();
        let frame = AxisFrame::new(time)
            .source(AxisSource::Wheel)
            .value(axis, value)
            .v120(axis, v120);
        pointer.axis(&mut self.state, frame);
        pointer.frame(&mut self.state);
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn keyboard_focus(&mut self, surface: Option<&WlSurface>) {
        let keyboard = self
            .state
            .seat
            .get_keyboard()
            .expect("Mock host seat missing keyboard.");
        let before_focus = keyboard.current_focus();
        let client = surface.and_then(Resource::client);
        let serial = SERIAL_COUNTER.next_serial();
        if client.is_some() {
            // Deliver selection offers immediately before `wl_keyboard.enter`
            // per wayland.xml.
            data_device::set_data_device_focus(&self.state.dh, &self.state.seat, client.clone());
            primary_selection::set_primary_focus(&self.state.dh, &self.state.seat, client);
            keyboard.set_focus(&mut self.state, surface.cloned(), serial);
        } else {
            keyboard.set_focus(&mut self.state, None, serial);
            data_device::set_data_device_focus(&self.state.dh, &self.state.seat, None);
            primary_selection::set_primary_focus(&self.state.dh, &self.state.seat, None);
        }
        let after_focus = keyboard.current_focus();
        self.state
            .protocol_monitor
            .on_keyboard_focus_transition(before_focus.as_ref(), after_focus.as_ref());
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    /// Sends a raw `wl_keyboard.enter` on `surface` without a preceding
    /// `wl_keyboard.leave` to emulate missed-leave surface switches.
    pub fn keyboard_enter_without_leave(&mut self, surface: &WlSurface) {
        let keyboard = self
            .state
            .seat
            .get_keyboard()
            .expect("Mock host seat missing keyboard.");
        let client = surface
            .client()
            .expect("Mock host keyboard focus surface missing client.");
        let serial = u32::from(SERIAL_COUNTER.next_serial());
        for kbd in keyboard.client_keyboards(&client) {
            if kbd.is_alive() {
                kbd.enter(serial, surface, Vec::new());
            }
        }
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn keyboard_key(&mut self, evdev_keycode: u32, pressed: bool) {
        let keyboard = self
            .state
            .seat
            .get_keyboard()
            .expect("Mock host seat missing keyboard.");
        let serial = SERIAL_COUNTER.next_serial();
        let time = self.state.now_input_time();
        let x11_keycode = Keycode::new(evdev_keycode + 8);
        keyboard.input::<(), _>(
            &mut self.state,
            x11_keycode,
            if pressed {
                KeyState::Pressed
            } else {
                KeyState::Released
            },
            serial,
            time,
            |_, _, _| FilterResult::Forward,
        );
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn keyboard_set_repeat_info(&mut self, rate: i32, delay: i32) {
        let keyboard = self
            .state
            .seat
            .get_keyboard()
            .expect("Mock host seat missing keyboard.");
        keyboard.change_repeat_info(rate, delay);
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn keyboard_repeat_key(&mut self, surface: &WlSurface, evdev_keycode: u32) {
        let keyboard = self
            .state
            .seat
            .get_keyboard()
            .expect("Mock host seat missing keyboard.");
        let client = surface
            .client()
            .expect("Mock host surface missing owning client.");
        let serial = u32::from(SERIAL_COUNTER.next_serial());
        let time = self.state.start_time.elapsed().as_millis() as u32;
        let mut sent = false;
        for kbd in keyboard.client_keyboards(&client) {
            kbd.key(serial, time, evdev_keycode, wl_keyboard::KeyState::Repeated);
            sent = true;
        }
        assert!(sent, "Mock host client has no bound wl_keyboard.");
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn keyboard_set_modifiers(
        &mut self,
        depressed: u32,
        latched: u32,
        locked: u32,
        layout: u32,
    ) {
        let keyboard = self
            .state
            .seat
            .get_keyboard()
            .expect("Mock host seat missing keyboard.");
        keyboard.with_xkb_state(&mut self.state, |mut ctx: XkbContext<'_>| {
            ctx.set_modifier_mask(depressed, latched, locked, layout);
        });
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn client_clipboard_mime_types(&self) -> Option<&[String]> {
        self.state.client_clipboard_mimes.as_deref()
    }

    pub fn client_primary_mime_types(&self) -> Option<&[String]> {
        self.state.client_primary_mimes.as_deref()
    }

    pub fn client_clipboard_set_count(&self) -> usize {
        self.state.client_clipboard_set_count
    }

    pub fn client_primary_set_count(&self) -> usize {
        self.state.client_primary_set_count
    }

    pub fn has_bound_data_control_device(&self) -> bool {
        !self.state.ext_dc_devices.is_empty() || !self.state.wlr_dc_devices.is_empty()
    }

    pub fn revoke_data_control(&mut self) {
        for dev in self.state.ext_dc_devices.drain(..) {
            dev.finished();
        }
        for dev in self.state.wlr_dc_devices.drain(..) {
            dev.finished();
        }
        self.state.dc_clipboard = None;
        self.state.dc_primary = None;
        self.state.active_client_clipboard_source = None;
        self.state.active_client_primary_source = None;
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn request_client_clipboard(&mut self, mime_type: &str) -> AsyncPipeReader {
        let (reader, write_fd) = AsyncPipeReader::pipe();
        if let Some(MockHostDcSelection::Client(src)) = &self.state.dc_clipboard {
            src.send(mime_type.to_string(), write_fd);
        } else {
            data_device::request_data_device_client_selection(
                &self.state.seat,
                mime_type.to_string(),
                write_fd,
            )
            .expect("Failed to request client clipboard selection on mock host.");
        }
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
        reader
    }

    pub fn request_client_primary(&mut self, mime_type: &str) -> AsyncPipeReader {
        let (reader, write_fd) = AsyncPipeReader::pipe();
        if let Some(MockHostDcSelection::Client(src)) = &self.state.dc_primary {
            src.send(mime_type.to_string(), write_fd);
        } else {
            primary_selection::request_primary_client_selection(
                &self.state.seat,
                mime_type.to_string(),
                write_fd,
            )
            .expect("Failed to request client primary selection on mock host.");
        }
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
        reader
    }

    /// Simulates a host compositor emitting an extra `xdg_popup.configure`
    /// without `repositioned` for an already-mapped non-reactive popup.
    pub fn send_spurious_popup_configure(
        &mut self,
        idx: usize,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
    ) {
        let popup = self.state.popups[idx].clone();
        popup.with_pending_state(|state| {
            state.geometry = Rectangle::new((x, y).into(), (width, height).into());
        });
        let prev_reactive = compositor::with_states(popup.wl_surface(), |states| {
            let mut cached = states.cached_state.get::<PopupCachedState>();
            let last_acked = cached
                .current()
                .last_acked
                .as_mut()
                .expect("Popup must be mapped before sending an extra configure.");
            mem::replace(&mut last_acked.state.positioner.reactive, true)
        });
        self.state.send_popup_configure_tracked(&popup);
        compositor::with_states(popup.wl_surface(), |states| {
            let mut cached = states.cached_state.get::<PopupCachedState>();
            if let Some(last_acked) = cached.current().last_acked.as_mut() {
                last_acked.state.positioner.reactive = prev_reactive;
            }
        });
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn set_host_clipboard(&mut self, mime_types: Vec<String>, payload: Vec<u8>) {
        if let Some(MockHostDcSelection::Client(old)) =
            self.state.dc_clipboard.replace(MockHostDcSelection::Host {
                mime_types: mime_types.clone(),
                payload: payload.clone(),
            })
            && old.is_alive()
        {
            old.cancelled();
        }
        data_device::set_data_device_selection(
            &self.state.dh,
            &self.state.seat,
            mime_types,
            payload,
        );
        self.state.active_client_clipboard_source = None;
        self.state.broadcast_dc_selection(SelectionKind::Clipboard);
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn clear_host_clipboard(&mut self) {
        if let Some(MockHostDcSelection::Client(old)) = self.state.dc_clipboard.take()
            && old.is_alive()
        {
            old.cancelled();
        }
        data_device::clear_data_device_selection(&self.state.dh, &self.state.seat);
        self.state.active_client_clipboard_source = None;
        self.state.broadcast_dc_selection(SelectionKind::Clipboard);
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn set_host_primary(&mut self, mime_types: Vec<String>, payload: Vec<u8>) {
        if let Some(MockHostDcSelection::Client(old)) =
            self.state.dc_primary.replace(MockHostDcSelection::Host {
                mime_types: mime_types.clone(),
                payload: payload.clone(),
            })
            && old.is_alive()
        {
            old.cancelled();
        }
        primary_selection::set_primary_selection(
            &self.state.dh,
            &self.state.seat,
            mime_types,
            payload,
        );
        self.state.active_client_primary_source = None;
        self.state.broadcast_dc_selection(SelectionKind::Primary);
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn clear_host_primary(&mut self) {
        if let Some(MockHostDcSelection::Client(old)) = self.state.dc_primary.take()
            && old.is_alive()
        {
            old.cancelled();
        }
        primary_selection::clear_primary_selection(&self.state.dh, &self.state.seat);
        self.state.active_client_primary_source = None;
        self.state.broadcast_dc_selection(SelectionKind::Primary);
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }

    pub fn start_host_dnd(
        &mut self,
        mime_types: Vec<String>,
        dnd_actions: &[SmithayDndAction],
        payload: Vec<u8>,
    ) -> MockDndHandle {
        const BTN_LEFT: u32 = 0x110;
        let pointer = self
            .state
            .seat
            .get_pointer()
            .expect("Mock host seat missing pointer.");
        let press_serial = SERIAL_COUNTER.next_serial();
        let time = self.state.now_input_time();
        pointer.button(
            &mut self.state,
            &ButtonEvent {
                button: BTN_LEFT,
                state: ButtonState::Pressed,
                serial: press_serial,
                time,
            },
        );
        pointer.frame(&mut self.state);

        let inner = Arc::new(Mutex::new(MockDndSourceInner::default()));
        let source = MockDndSource {
            alive: AtomicBool::new(true),
            mime_types,
            dnd_actions: dnd_actions.to_vec(),
            inner: Arc::clone(&inner),
        };
        let start_data = GrabStartData {
            focus: None,
            button: BTN_LEFT,
            location: (0.0, 0.0).into(),
        };
        let grab =
            DnDGrab::new_pointer(&self.state.dh, start_data, source, self.state.seat.clone());
        self.state.last_dnd_drop_validated = None;
        self.state.active_dnd = Some(ActiveHostDnd {
            payload,
            inner: Arc::clone(&inner),
            grab_active: true,
        });
        let before_focus = pointer.current_focus();
        pointer.set_grab(&mut self.state, grab, press_serial, Focus::Clear);
        let after_focus = pointer.current_focus();
        self.state
            .protocol_monitor
            .on_pointer_focus_transition(before_focus.as_ref(), after_focus.as_ref());
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
        MockDndHandle { inner }
    }

    pub fn dnd_drop(&mut self) {
        const BTN_LEFT: u32 = 0x110;
        self.pointer_button(BTN_LEFT, false);
    }

    pub fn set_withhold_frame_callbacks(&mut self, withhold: bool) {
        self.state.withhold_frame_callbacks = withhold;
    }

    pub fn held_frame_callback_count(&self) -> usize {
        self.state.held_frame_callbacks.len()
    }

    pub fn release_held_frame_callbacks(&mut self) {
        let now_ms = self.state.start_time.elapsed().as_millis() as u32;
        for callback in self.state.held_frame_callbacks.drain(..) {
            callback.done(now_ms);
        }
        self.display
            .flush_clients()
            .expect("Mock host flush_clients failed.");
    }
}

impl GlobalDispatch<WpPresentation, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<WpPresentation>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        let pres = data_init.init(resource, ());
        pres.clock_id(libc::CLOCK_MONOTONIC as u32);
    }
}

impl Dispatch<WpPresentation, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &WpPresentation,
        request: wp_presentation::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let wp_presentation::Request::Feedback { surface, callback } = request {
            let fb = data_init.init(callback, ());
            state
                .pending_presentation_feedbacks
                .entry(surface.id())
                .or_default()
                .push(fb);
        }
    }
}

impl Dispatch<WpPresentationFeedback, ()> for MockHostState {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &WpPresentationFeedback,
        _request: wp_presentation_feedback::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
    }
}

impl GlobalDispatch<WpFifoManagerV1, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<WpFifoManagerV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<WpFifoManagerV1, ()> for MockHostState {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &WpFifoManagerV1,
        request: wp_fifo_manager_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let wp_fifo_manager_v1::Request::GetFifo { id, .. } = request {
            data_init.init(id, ());
        }
    }
}

impl Dispatch<WpFifoV1, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &WpFifoV1,
        request: wp_fifo_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            wp_fifo_v1::Request::SetBarrier => {
                state.host_fifo_set_barrier_count += 1;
            },
            wp_fifo_v1::Request::WaitBarrier => {
                state.host_fifo_wait_barrier_count += 1;
            },
            wp_fifo_v1::Request::Destroy => {},
            _ => {},
        }
    }
}

impl GlobalDispatch<WpCommitTimingManagerV1, ()> for MockHostState {
    fn bind(
        _state: &mut Self,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<WpCommitTimingManagerV1>,
        _global_data: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl Dispatch<WpCommitTimingManagerV1, ()> for MockHostState {
    fn request(
        _state: &mut Self,
        _client: &Client,
        _resource: &WpCommitTimingManagerV1,
        request: wp_commit_timing_manager_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        if let wp_commit_timing_manager_v1::Request::GetTimer { id, .. } = request {
            data_init.init(id, ());
        }
    }
}

impl Dispatch<WpCommitTimerV1, ()> for MockHostState {
    fn request(
        state: &mut Self,
        _client: &Client,
        _resource: &WpCommitTimerV1,
        request: wp_commit_timer_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, Self>,
    ) {
        if let wp_commit_timer_v1::Request::SetTimestamp {
            tv_sec_hi,
            tv_sec_lo,
            tv_nsec,
        } = request
        {
            let tv_sec = (u64::from(tv_sec_hi) << 32) | u64::from(tv_sec_lo);
            state.host_commit_timing_timestamps.push((tv_sec, tv_nsec));
        }
    }
}
