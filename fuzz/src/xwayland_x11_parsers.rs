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

use std::hint::black_box;

use smithay::xwayland::xwm::MwmDecorationsHint;
use smithay::xwayland::xwm::MwmFunctionsHint;
use smithay::xwayland::xwm::MwmHints;
use smithay::xwayland::xwm::WmWindowType;
use smithay_client_toolkit::reexports::client::protocol::wl_output::Transform as SctkTransform;
use smithay_client_toolkit::reexports::csd_frame::WindowManagerCapabilities;
use x11rb::protocol::xproto::Rectangle as X11Rectangle;
use xwayland_xdg_shell::types::BufferFormat;
use xwayland_xdg_shell::types::BufferMetadata;
use xwayland_xdg_shell::types::Region;
use xwayland_xdg_shell::xwayland_xdg_shell as xws;
use xwayland_xdg_shell::xwayland_xdg_shell::MAX_FRAME_TITLE_CHARS;
use xwayland_xdg_shell::xwayland_xdg_shell::MAX_WAYLAND_METADATA_BYTES;
use xwayland_xdg_shell::xwayland_xdg_shell::MAX_WAYLAND_MIME_BYTES;
use xwayland_xdg_shell::xwayland_xdg_shell::MAX_WAYLAND_MIME_COUNT;
use xwayland_xdg_shell::xwayland_xdg_shell::X11RoleHints;
use xwayland_xdg_shell::xwayland_xdg_shell::client;
use xwayland_xdg_shell::xwayland_xdg_shell::decoration::MotifDecorationPolicy;
use xwayland_xdg_shell::xwayland_xdg_shell::reconnect::RetainedBuffer;
use xwayland_xdg_shell::xwayland_xdg_shell::scaling;
use xwayland_xdg_shell::xwayland_xdg_shell::scaling::InnerViewportState;
use xwayland_xdg_shell::xwayland_xdg_shell::shape;
use xwayland_xdg_shell::xwayland_xdg_shell::window_extras;
use xwayland_xdg_shell::xwayland_xdg_shell::xsettings;
use xwayland_xdg_shell::xwayland_xdg_shell::xsettings::XSettingsByteOrder;
use xwayland_xdg_shell::xwayland_xdg_shell::xsettings::XSettingsStore;
use xwayland_xdg_shell::xwayland_xdg_shell::xsettings::XSettingsValue;

fn parse_x11_rects(bytes: &[u8], max_count: usize) -> Vec<X11Rectangle> {
    let mut rects = Vec::new();
    for chunk in bytes.as_chunks::<8>().0.iter().take(max_count) {
        rects.push(X11Rectangle {
            x: i16::from_le_bytes([chunk[0], chunk[1]]),
            y: i16::from_le_bytes([chunk[2], chunk[3]]),
            width: u16::from_le_bytes([chunk[4], chunk[5]]),
            height: u16::from_le_bytes([chunk[6], chunk[7]]),
        });
    }
    rects
}

fn decode_window_type(tag: u8) -> Option<WmWindowType> {
    match tag % 15 {
        0 => None,
        1 => Some(WmWindowType::Normal),
        2 => Some(WmWindowType::Dialog),
        3 => Some(WmWindowType::Utility),
        4 => Some(WmWindowType::Toolbar),
        5 => Some(WmWindowType::Splash),
        6 => Some(WmWindowType::Menu),
        7 => Some(WmWindowType::DropdownMenu),
        8 => Some(WmWindowType::PopupMenu),
        9 => Some(WmWindowType::Tooltip),
        10 => Some(WmWindowType::Notification),
        11 => Some(WmWindowType::Combo),
        12 => Some(WmWindowType::Dnd),
        13 => Some(WmWindowType::Desktop),
        _ => Some(WmWindowType::Dock),
    }
}

fn fuzz_strings_and_mimes(data: &[u8]) {
    let text = String::from_utf8_lossy(data);

    let sanitized = xws::sanitize_wayland_string(&text, MAX_WAYLAND_METADATA_BYTES);
    assert!(sanitized.len() <= MAX_WAYLAND_METADATA_BYTES);
    assert!(!sanitized.contains('\0'));
    assert!(!sanitized.chars().any(char::is_control));

    let title = xws::truncate_frame_title(&text);
    assert!(title.chars().count() <= MAX_FRAME_TITLE_CHARS);
    assert!(!title.contains('\0'));

    if let Some(mime) = xws::sanitize_wayland_mime(&text) {
        assert!(!mime.is_empty() && mime.len() <= MAX_WAYLAND_MIME_BYTES);
        assert!(
            !mime
                .chars()
                .any(|c| c == '\0' || c.is_control() || c.is_whitespace())
        );
    }

    let mimes = xws::sanitize_wayland_mimes(text.split(['\n', ',', ';']));
    assert!(mimes.len() <= MAX_WAYLAND_MIME_COUNT);
    for m in &mimes {
        assert!(!m.is_empty() && m.len() <= MAX_WAYLAND_MIME_BYTES);
        assert!(!m.contains('\0'));
    }

    if let Some(tok) = window_extras::validate_activation_token(&text) {
        assert!(!tok.is_empty() && tok.len() <= MAX_WAYLAND_METADATA_BYTES);
        assert!(!tok.chars().any(|c| c == '\0' || c.is_control()));
    }

    black_box(xws::utf8_to_latin1(data));

    let merged =
        xsettings::merge_resource_manager(&text, &[("Xft.dpi", "96"), ("Xft.rgba", &text)]);
    let rgba_line = merged
        .lines()
        .find(|line| line.starts_with("Xft.rgba:\t"))
        .expect("merged RESOURCE_MANAGER must include Xft.rgba entry");
    assert!(!rgba_line.contains('\0') && !rgba_line.contains('\r'));
    let mut store = XSettingsStore::default();
    store.sync_entries(&[
        ("Xft/HintStyle", Some(XSettingsValue::String(title))),
        ("Xft/DPI", Some(XSettingsValue::Integer(98304))),
    ]);
    black_box(store.encode(XSettingsByteOrder::LsbFirst));
    black_box(store.encode(XSettingsByteOrder::MsbFirst));
}

fn fuzz_gtk_extents_and_icon(data: &[u8]) {
    if data.len() >= 24 {
        let i32_at = |off: usize| -> i32 {
            i32::from_le_bytes(data[off..off + 4].try_into().expect("4 bytes"))
        };
        let left = i32_at(0);
        let right = i32_at(4);
        let top = i32_at(8);
        let bottom = i32_at(12);
        let width = i32_at(16);
        let height = i32_at(20);
        let (l, r, t, b) =
            client::validated_gtk_frame_extents(left, right, top, bottom, width, height);
        assert!(l >= 0 && r >= 0 && t >= 0 && b >= 0);
        if (l, r, t, b) != (0, 0, 0, 0) {
            assert!(width > 0 && height > 0);
            assert!(l.saturating_add(r) < width);
            assert!(t.saturating_add(b) < height);
        }

        let (min_sz, max_sz) =
            client::sanitize_xdg_size_hints(Some((left, right)), Some((top, bottom)));
        if let (Some((min_w, min_h)), Some((max_w, max_h))) = (min_sz, max_sz) {
            assert!(max_w == 0 || max_w >= min_w);
            assert!(max_h == 0 || max_h >= min_h);
        }
        let (adj_min, adj_max) = client::adjust_xdg_size_hints_delta(min_sz, max_sz, width, height);
        if let (Some((min_w, min_h)), Some((max_w, max_h))) = (adj_min, adj_max) {
            assert!(max_w == 0 || max_w >= min_w);
            assert!(max_h == 0 || max_h >= min_h);
        }
    }

    let words: Vec<u32> = data
        .as_chunks::<4>()
        .0
        .iter()
        .take(4096)
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    if let Some(icon) = window_extras::parse_best_net_wm_icon(&words, Some(&[32, 64])) {
        assert!(icon.size > 0);
        assert_eq!(
            icon.argb8888.len(),
            (icon.size as usize) * (icon.size as usize) * 4
        );
    }
    if let Some(icon) = window_extras::parse_best_net_wm_icon(&words, None) {
        assert_eq!(
            icon.argb8888.len(),
            (icon.size as usize) * (icon.size as usize) * 4
        );
    }
}

fn fuzz_shape_and_regions(data: &[u8]) {
    if data.len() < 12 {
        return;
    }
    let width = i32::from(data[0]) + 1;
    let height = i32::from(data[1]) + 1;
    let flags = data[2];
    let scale_raw = f64::from_le_bytes(data[3..11].try_into().expect("8 bytes"));
    let split = usize::from(data[11]);
    let rest = &data[12..];

    let all_rects = parse_x11_rects(rest, shape::MAX_SHAPE_RECTS + 64);
    let capped = shape::cap_shape_rects(all_rects.clone());
    assert!(capped.len() <= shape::MAX_SHAPE_RECTS);

    let mid = split.min(all_rects.len());
    let bounding = &all_rects[..mid];
    let input = &all_rects[mid..];

    let has_bounding = (flags & 0x01) != 0;
    let has_input = (flags & 0x02) != 0;
    let force_opaque = (flags & 0x04) != 0;
    let is_dnd = (flags & 0x08) != 0;

    black_box(shape::plan_frame_input_shape(
        has_bounding.then_some(42),
        7,
        has_bounding,
        has_input,
    ));

    let stride = width * 4;
    let byte_len = (width as usize) * (height as usize) * 4;
    let src = vec![0x7Fu8; byte_len];
    let mut dst = vec![0xAAu8; byte_len];
    shape::apply_bounding_shape_mask(
        &src,
        &mut dst,
        width,
        height,
        stride,
        force_opaque,
        bounding,
    );

    let retained = RetainedBuffer {
        metadata: BufferMetadata {
            width,
            height,
            stride,
            format: if force_opaque {
                BufferFormat::Xrgb8888
            } else {
                BufferFormat::Argb8888
            },
        },
        pixels: src,
    };
    if let Some(masked) = shape::masked_retained_buffer(&retained, bounding) {
        assert_eq!(masked.metadata.format, BufferFormat::Argb8888);
        assert_eq!(masked.pixels.len(), byte_len);
    }

    let shape_region = shape::x11_shape_input_region(
        has_bounding.then_some(bounding),
        has_input.then_some(input),
        scale_raw,
    );
    if let Some(region) = &shape_region {
        assert!(region.rects().len() <= shape::MAX_SHAPE_RECTS);
    }
    let resolved_input =
        xws::resolve_surface_input_region(Some(Region::new()), shape_region, is_dnd);
    black_box(resolved_input);
    black_box(xws::normalize_surface_opaque_region(
        Some(Region::new()),
        has_bounding,
    ));
}

fn fuzz_motif_role_and_viewport(data: &[u8]) {
    if data.len() < 20 {
        return;
    }
    let decor_bits = u32::from_le_bytes(data[0..4].try_into().expect("4 bytes"));
    let func_bits = u32::from_le_bytes(data[4..8].try_into().expect("4 bytes"));
    let flags = data[8];
    let win_type = decode_window_type(data[9]);
    let w = i32::from_le_bytes(data[10..14].try_into().expect("4 bytes"));
    let h = i32::from_le_bytes(data[14..18].try_into().expect("4 bytes"));
    let scale = i32::from(data[18]);
    let transform = match data[19] % 8 {
        0 => SctkTransform::Normal,
        1 => SctkTransform::_90,
        2 => SctkTransform::_180,
        3 => SctkTransform::_270,
        4 => SctkTransform::Flipped,
        5 => SctkTransform::Flipped90,
        6 => SctkTransform::Flipped180,
        _ => SctkTransform::Flipped270,
    };

    let hints = MwmHints {
        decorations: ((flags & 0x01) != 0)
            .then(|| MwmDecorationsHint::from_bits_truncate(decor_bits)),
        functions: ((flags & 0x02) != 0).then(|| MwmFunctionsHint::from_bits_truncate(func_bits)),
        ..MwmHints::default()
    };
    let policy = MotifDecorationPolicy::from_hints(&hints);
    let filtered = policy.filter_wm_capabilities(WindowManagerCapabilities::all());
    black_box(filtered);

    let wm_class = String::from_utf8_lossy(&data[20..]);
    let role = xws::classify_wayland_window_type(&X11RoleHints {
        window_type: win_type,
        is_override_redirect: (flags & 0x04) != 0,
        has_transient_for: (flags & 0x08) != 0,
        motif_hints: &hints,
        forced_size: (flags & 0x10) != 0,
        accepts_input: (flags & 0x20) != 0,
        wm_class: &wm_class,
        dims: (w, h),
        output_sizes: &[(1920, 1080), (3840, 2160)],
    });
    let dialog = xws::classify_dialog_hint(win_type, (flags & 0x08) != 0, (flags & 0x40) != 0);
    black_box((role, dialog));

    let src = scaling::validate_set_source(
        f64::from(w),
        f64::from(h),
        f64::from(decor_bits as i32),
        f64::from(func_bits as i32),
    )
    .ok()
    .flatten();
    let dst = scaling::validate_set_destination(w, h).ok().flatten();
    let vp = InnerViewportState { src, dst };
    black_box(scaling::validate_committed_viewport(&vp, w, h, scale, transform).is_ok());
}

pub fn fuzz(data: &[u8]) {
    let Some((&selector, rest)) = data.split_first() else {
        return;
    };
    match selector % 4 {
        0 => fuzz_strings_and_mimes(rest),
        1 => fuzz_gtk_extents_and_icon(rest),
        2 => fuzz_shape_and_regions(rest),
        _ => fuzz_motif_role_and_viewport(rest),
    }
}
