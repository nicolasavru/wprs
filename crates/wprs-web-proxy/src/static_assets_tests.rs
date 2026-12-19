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

use http::HeaderMap;
use http::header;

use super::*;

#[test]
fn normalize_asset_path_accepts_safe_paths_and_rejects_traversal() {
    assert_eq!(normalize_asset_path("/").as_deref(), Some("/index.html"));
    assert_eq!(
        normalize_asset_path("/assets/app.wasm").as_deref(),
        Some("/assets/app.wasm")
    );
    assert_eq!(normalize_asset_path("/../etc/passwd"), None);
    assert_eq!(normalize_asset_path("/a/../../b"), None);
    assert_eq!(normalize_asset_path("/./index.html"), None);
    assert_eq!(normalize_asset_path("//index.html"), None);
    assert_eq!(normalize_asset_path("/foo\\bar"), None);
    assert_eq!(normalize_asset_path("/foo\0bar"), None);
    assert_eq!(normalize_asset_path("index.html"), None);
}

#[test]
fn embedded_bundle_and_security_headers() {
    let bundle = StaticBundle::embedded();
    let root = bundle.resolve("/").unwrap();
    let index = bundle.resolve("/index.html").unwrap();
    assert_eq!(root.content_type, "text/html; charset=utf-8");
    assert_eq!(root.body, index.body);
    assert!(!root.body.is_empty());
    if HAS_WEB_CLIENT_BUNDLE {
        let main_js = bundle.resolve("/main.js").unwrap();
        assert_eq!(
            main_js.content_type,
            "application/javascript; charset=utf-8"
        );
        assert!(!main_js.body.is_empty());

        let worker_js = bundle.resolve("/tile_worker.js").unwrap();
        assert_eq!(
            worker_js.content_type,
            "application/javascript; charset=utf-8"
        );

        let css = bundle.resolve("/style.css").unwrap();
        assert_eq!(css.content_type, "text/css; charset=utf-8");
        assert!(!css.body.is_empty());

        let wasm = bundle.resolve("/wprsc_web.wasm").unwrap();
        assert_eq!(wasm.content_type, "application/wasm");
        assert!(wasm.body.starts_with(b"\0asm"));
    } else {
        let css = bundle.resolve("/index.css").unwrap();
        assert_eq!(css.content_type, "text/css; charset=utf-8");
        assert!(!css.body.is_empty());
    }
    assert!(bundle.resolve("/missing.js").is_none());

    assert_eq!(content_type_for_path("/wprsc.wasm"), "application/wasm");
    assert_eq!(
        content_type_for_path("/worker.mjs"),
        "application/javascript; charset=utf-8"
    );

    let mut with_coop = HeaderMap::new();
    apply_security_headers(&mut with_coop, true);
    assert_eq!(
        with_coop.get(header::X_CONTENT_TYPE_OPTIONS).unwrap(),
        "nosniff"
    );
    assert_eq!(with_coop.get(header::X_FRAME_OPTIONS).unwrap(), "DENY");
    assert_eq!(
        with_coop.get(header::CONTENT_SECURITY_POLICY).unwrap(),
        CONTENT_SECURITY_POLICY
    );
    assert_eq!(
        with_coop.get("cross-origin-opener-policy").unwrap(),
        "same-origin"
    );
    assert_eq!(
        with_coop.get("cross-origin-embedder-policy").unwrap(),
        "require-corp"
    );

    let mut without_coop = HeaderMap::new();
    apply_security_headers(&mut without_coop, false);
    assert_eq!(
        without_coop.get(header::X_CONTENT_TYPE_OPTIONS).unwrap(),
        "nosniff"
    );
    assert_eq!(without_coop.get(header::X_FRAME_OPTIONS).unwrap(), "DENY");
    assert_eq!(
        without_coop.get(header::CONTENT_SECURITY_POLICY).unwrap(),
        CONTENT_SECURITY_POLICY
    );
    assert!(without_coop.get("cross-origin-opener-policy").is_none());
    assert!(without_coop.get("cross-origin-embedder-policy").is_none());
}

#[tokio::test]
#[cfg_attr(miri, ignore)]
async fn static_dir_serves_files_async_and_blocks_symlink_escape() {
    let unique = format!(
        "wprs-web-proxy-static-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let base = std::env::temp_dir().join(unique);
    let root = base.join("root");
    let outside = base.join("outside");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::create_dir_all(&outside).unwrap();
    std::fs::write(root.join("index.html"), b"<h1>custom</h1>").unwrap();
    std::fs::write(outside.join("secret.txt"), b"secret").unwrap();
    std::os::unix::fs::symlink(outside.join("secret.txt"), root.join("escape.txt")).unwrap();

    let bundle = StaticBundle::from_dir(&root).unwrap();
    let index = bundle.resolve_async("/").await.unwrap();
    assert_eq!(index.body.as_ref(), b"<h1>custom</h1>");
    assert!(bundle.resolve_async("/escape.txt").await.is_none());
    assert!(
        bundle
            .resolve_async("/../outside/secret.txt")
            .await
            .is_none()
    );

    let _ = std::fs::remove_dir_all(&base);
}
