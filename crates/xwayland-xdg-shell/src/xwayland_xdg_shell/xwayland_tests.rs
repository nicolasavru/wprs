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
fn test_x11_resize_edge_to_xdg_all_edges() {
    assert_eq!(
        x11_resize_edge_to_xdg(X11ResizeEdge::Top),
        SctkResizeEdge::Top
    );
    assert_eq!(
        x11_resize_edge_to_xdg(X11ResizeEdge::Bottom),
        SctkResizeEdge::Bottom
    );
    assert_eq!(
        x11_resize_edge_to_xdg(X11ResizeEdge::Left),
        SctkResizeEdge::Left
    );
    assert_eq!(
        x11_resize_edge_to_xdg(X11ResizeEdge::Right),
        SctkResizeEdge::Right
    );
    assert_eq!(
        x11_resize_edge_to_xdg(X11ResizeEdge::TopLeft),
        SctkResizeEdge::TopLeft
    );
    assert_eq!(
        x11_resize_edge_to_xdg(X11ResizeEdge::TopRight),
        SctkResizeEdge::TopRight
    );
    assert_eq!(
        x11_resize_edge_to_xdg(X11ResizeEdge::BottomLeft),
        SctkResizeEdge::BottomLeft
    );
    assert_eq!(
        x11_resize_edge_to_xdg(X11ResizeEdge::BottomRight),
        SctkResizeEdge::BottomRight
    );
}
