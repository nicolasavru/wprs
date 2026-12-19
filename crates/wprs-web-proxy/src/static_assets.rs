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

//! Embedded static asset bundle, safe `--static-dir` override, and security
//! headers (including strict CSP, clickjacking defense, and optional COOP/COEP
//! for `SharedArrayBuffer`).

use std::borrow::Cow;
use std::fs;
use std::path::Component;
use std::path::Path;
use std::path::PathBuf;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use http::HeaderMap;
use http::HeaderName;
use http::HeaderValue;
use http::header;

/// Strict Content-Security-Policy applied to all HTTP responses served by the
/// proxy.
pub const CONTENT_SECURITY_POLICY: &str = "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self'; img-src 'self' data:; connect-src 'self' ws: wss:; frame-ancestors 'none'; base-uri 'none'; object-src 'none'";

/// Static asset embedded directly in the binary via `include_bytes!`.
#[derive(Debug, Copy, Clone)]
pub struct EmbeddedAsset {
    pub path: &'static str,
    pub content_type: &'static str,
    pub cache_control: &'static str,
    pub body: &'static [u8],
}

include!(concat!(env!("OUT_DIR"), "/embedded_assets.rs"));

/// Resolved static HTTP response payload.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ResolvedAsset {
    pub content_type: &'static str,
    pub cache_control: &'static str,
    pub body: Cow<'static, [u8]>,
}

/// Maps a file path extension to its HTTP `Content-Type`.
pub fn content_type_for_path(path: &str) -> &'static str {
    let ext = Path::new(path)
        .extension()
        .and_then(|s| s.to_str())
        .map(str::to_ascii_lowercase);
    match ext.as_deref() {
        Some("html" | "htm") => "text/html; charset=utf-8",
        Some("js" | "mjs") => "application/javascript; charset=utf-8",
        Some("wasm") => "application/wasm",
        Some("css") => "text/css; charset=utf-8",
        Some("svg") => "image/svg+xml",
        Some("png") => "image/png",
        Some("ico") => "image/x-icon",
        Some("json") => "application/json; charset=utf-8",
        Some("map") => "application/json; charset=utf-8",
        Some("txt") => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

/// Normalizes and validates an HTTP request path for static asset lookup.
///
/// Maps `"/"` to `"/index.html"` and rejects traversal segments (`..`, `.`),
/// backslashes, empty segments (`//`), and NUL/control bytes.
pub fn normalize_asset_path(raw_path: &str) -> Option<String> {
    if raw_path == "/" {
        return Some("/index.html".to_string());
    }
    if !raw_path.starts_with('/')
        || raw_path
            .bytes()
            .any(|b| b == 0 || b == b'\\' || b.is_ascii_control())
    {
        return None;
    }
    let mut clean = String::with_capacity(raw_path.len());
    for segment in raw_path[1..].split('/') {
        if segment.is_empty() || segment == "." || segment == ".." {
            return None;
        }
        clean.push('/');
        clean.push_str(segment);
    }
    Some(clean)
}

/// Applies baseline security headers (nosniff, no-referrer, clickjacking
/// `X-Frame-Options: DENY`, strict `Content-Security-Policy`) and optional
/// COOP/COEP headers for `SharedArrayBuffer` support.
pub fn apply_security_headers(headers: &mut HeaderMap, coop_coep: bool) {
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(
        header::REFERRER_POLICY,
        HeaderValue::from_static("no-referrer"),
    );
    headers.insert(header::X_FRAME_OPTIONS, HeaderValue::from_static("DENY"));
    headers.insert(
        header::CONTENT_SECURITY_POLICY,
        HeaderValue::from_static(CONTENT_SECURITY_POLICY),
    );
    if coop_coep {
        headers.insert(
            HeaderName::from_static("cross-origin-opener-policy"),
            HeaderValue::from_static("same-origin"),
        );
        headers.insert(
            HeaderName::from_static("cross-origin-embedder-policy"),
            HeaderValue::from_static("require-corp"),
        );
    }
}

fn resolve_from_dir(canonical_root: &Path, clean_path: &str) -> Option<ResolvedAsset> {
    let relative = Path::new(clean_path.strip_prefix('/')?);
    if relative
        .components()
        .any(|c| !matches!(c, Component::Normal(_)))
    {
        return None;
    }
    let candidate = canonical_root.join(relative);
    let canonical_file = fs::canonicalize(&candidate).ok()?;
    if !canonical_file.starts_with(canonical_root) {
        return None;
    }
    let meta = fs::metadata(&canonical_file).ok()?;
    if !meta.is_file() {
        return None;
    }
    let body = fs::read(&canonical_file).ok()?;
    Some(ResolvedAsset {
        content_type: content_type_for_path(clean_path),
        cache_control: "no-cache",
        body: Cow::Owned(body),
    })
}

fn resolve_embedded(clean_path: &str) -> Option<ResolvedAsset> {
    EMBEDDED_ASSETS
        .iter()
        .find(|a| a.path == clean_path)
        .map(|a| ResolvedAsset {
            content_type: a.content_type,
            cache_control: a.cache_control,
            body: Cow::Borrowed(a.body),
        })
}

/// Serves embedded static assets or an explicit `--static-dir` override.
#[derive(Debug, Clone)]
pub struct StaticBundle {
    override_dir: Option<PathBuf>,
}

impl StaticBundle {
    /// Creates a bundle backed solely by compile-time embedded assets.
    pub fn embedded() -> Self {
        Self { override_dir: None }
    }

    /// Creates a bundle backed by a canonicalized filesystem directory.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let canonical = fs::canonicalize(dir)
            .with_context(|| format!("Failed to resolve static directory {}.", dir.display()))?;
        if !canonical.is_dir() {
            bail!(
                "Static asset path {} is not a directory.",
                canonical.display()
            );
        }
        Ok(Self {
            override_dir: Some(canonical),
        })
    }

    /// Resolves `request_path` synchronously to its asset bytes and metadata.
    pub fn resolve(&self, request_path: &str) -> Option<ResolvedAsset> {
        let clean = normalize_asset_path(request_path)?;
        if let Some(root) = &self.override_dir {
            return resolve_from_dir(root, &clean);
        }
        resolve_embedded(&clean)
    }

    /// Resolves `request_path` without blocking the Tokio reactor when backed
    /// by a `--static-dir` filesystem override.
    pub async fn resolve_async(&self, request_path: &str) -> Option<ResolvedAsset> {
        let clean = normalize_asset_path(request_path)?;
        if let Some(root) = self.override_dir.clone() {
            return tokio::task::spawn_blocking(move || resolve_from_dir(&root, &clean))
                .await
                .ok()
                .flatten();
        }
        resolve_embedded(&clean)
    }
}

#[cfg(test)]
#[path = "static_assets_tests.rs"]
mod tests;
