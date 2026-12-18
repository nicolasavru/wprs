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

use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

use super::*;
use crate::font::glyph_8x16;

#[test]
fn cancel_button_rect_hit_testing() {
    let rect = cancel_button_rect(PROMPT_WIDTH, PROMPT_HEIGHT);
    assert!(rect.width > 0 && rect.height > 0);
    assert!(rect.x + rect.width <= PROMPT_WIDTH);
    assert!(rect.y + rect.height <= PROMPT_HEIGHT);

    assert!(rect.contains(f64::from(rect.x), f64::from(rect.y)));
    assert!(rect.contains(
        f64::from(rect.x + rect.width / 2),
        f64::from(rect.y + rect.height / 2),
    ));
    assert!(!rect.contains(f64::from(rect.x) - 0.5, f64::from(rect.y)));
    assert!(!rect.contains(f64::from(rect.x + rect.width), f64::from(rect.y)));
    assert!(!rect.contains(f64::from(rect.x), f64::from(rect.y + rect.height)));
}

#[test]
fn render_prompt_card_draws_card_text_hover_and_hidpi() {
    // Use compact logical dimensions under Miri so all code paths (card fill,
    // rounded corners, text rendering, hover delta, and 2x HiDPI scaling) run
    // well under 30s in Tree Borrows.
    let (w, h) = if cfg!(miri) {
        (48, 48)
    } else {
        (PROMPT_WIDTH, PROMPT_HEIGHT)
    };
    let mut normal = vec![0u8; (w * h * 4) as usize];
    render_prompt_card(
        &mut normal,
        w,
        h,
        1,
        "Touch security key",
        Some("github.com"),
        Some("Sign in / authenticate"),
        false,
    );

    // Top-left corner pixel outside rounded radius must be transparent.
    assert_eq!(&normal[0..4], &[0, 0, 0, 0]);
    // Center card pixel must be opaque.
    let mid_off = (((h / 2) * w + (w / 2)) * 4) as usize;
    assert_eq!(normal[mid_off + 3], 0xFF);

    // Hovering the Cancel button changes pixels inside the button rect.
    let mut hovered = vec![0u8; (w * h * 4) as usize];
    render_prompt_card(
        &mut hovered,
        w,
        h,
        1,
        "Touch security key",
        Some("github.com"),
        Some("Sign in / authenticate"),
        true,
    );
    assert_ne!(normal, hovered);

    // Scale 2x renders cleanly without panicking and matches pixel size.
    let (hw, hh) = if cfg!(miri) { (32, 48) } else { (w, h) };
    let mut hidpi = vec![0u8; (hw * 2 * hh * 2 * 4) as usize];
    render_prompt_card(
        &mut hidpi,
        hw,
        hh,
        2,
        "Touch security key",
        None,
        None,
        false,
    );
    assert_eq!(&hidpi[0..4], &[0, 0, 0, 0]);

    // Non-ASCII character returns fallback box glyph without panicking.
    assert_ne!(glyph_8x16('🔑'), glyph_8x16(' '));
}

#[test]
fn wayland_prompt_controller_falls_back_gracefully_when_display_unavailable() {
    let mut controller =
        WaylandPromptController::with_connector(|| Err(anyhow::anyhow!("no WAYLAND_DISPLAY")));
    let cancelled = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&cancelled);
    controller.show(
        PromptRequest {
            cid: 1,
            title: PROMPT_TITLE.to_string(),
            rp_id: Some("example.com".to_string()),
            subtitle: None,
        },
        Box::new(move || {
            flag.store(true, Ordering::SeqCst);
        }),
    );
    controller.close();
    assert!(!cancelled.load(Ordering::SeqCst));
}
