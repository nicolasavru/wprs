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

//! Embeds the `wprsc-web` compiled web bundle at compile time when
//! `WPRS_WEB_DIST_DIR` is set, or falls back to the built-in placeholder
//! `assets/index.html` and `assets/index.css` when unset.

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::path::PathBuf;

fn content_type_for_path(path: &Path) -> &'static str {
    let ext = path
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
        Some("json" | "map") => "application/json; charset=utf-8",
        Some("txt") => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

fn collect_dist_files(
    root: &Path,
    dir: &Path,
    out: &mut Vec<(String, PathBuf)>,
) -> Result<(), String> {
    println!("cargo:rerun-if-changed={}", dir.display());
    let mut entries = fs::read_dir(dir)
        .map_err(|err| format!("Failed to read directory {}: {err}.", dir.display()))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|err| format!("Failed to iterate directory {}: {err}.", dir.display()))?;
    entries.sort_by_key(fs::DirEntry::file_name);

    for entry in entries {
        let path = entry.path();
        let meta = fs::symlink_metadata(&path)
            .map_err(|err| format!("Failed to stat {}: {err}.", path.display()))?;
        if meta.file_type().is_symlink() {
            return Err(format!(
                "Refusing to embed symlink inside WPRS_WEB_DIST_DIR: {}.",
                path.display()
            ));
        }
        if meta.is_dir() {
            collect_dist_files(root, &path, out)?;
        } else if meta.is_file() {
            let rel = path
                .strip_prefix(root)
                .map_err(|err| format!("Failed to relativize {}: {err}.", path.display()))?;
            let mut url_path = String::new();
            for component in rel.components() {
                let seg = component.as_os_str().to_str().ok_or_else(|| {
                    format!(
                        "Non-UTF-8 asset filename in WPRS_WEB_DIST_DIR: {}.",
                        path.display()
                    )
                })?;
                url_path.push('/');
                url_path.push_str(seg);
            }
            println!("cargo:rerun-if-changed={}", path.display());
            out.push((url_path, path));
        }
    }
    Ok(())
}

fn resolve_dist_dir(raw: &Path) -> Result<PathBuf, String> {
    if raw.is_absolute() || raw.exists() {
        return fs::canonicalize(raw).map_err(|err| {
            format!(
                "Failed to resolve WPRS_WEB_DIST_DIR={}: {err}.",
                raw.display()
            )
        });
    }

    // Cargo runs build scripts with cwd set to `CARGO_MANIFEST_DIR`
    // (`crates/wprs-web-proxy`), whereas callers often pass a relative path
    // rooted at the workspace root (e.g. `crates/wprsc-web/dist`).
    if let Some(manifest_dir) = env::var_os("CARGO_MANIFEST_DIR")
        && let Some(workspace_root) = Path::new(&manifest_dir).parent().and_then(Path::parent)
    {
        let from_workspace = workspace_root.join(raw);
        if from_workspace.exists() {
            return fs::canonicalize(&from_workspace).map_err(|err| {
                format!(
                    "Failed to resolve WPRS_WEB_DIST_DIR={} (via workspace root {}): {err}.",
                    raw.display(),
                    from_workspace.display()
                )
            });
        }
    }

    Err(format!(
        "WPRS_WEB_DIST_DIR={} does not exist relative to manifest directory or workspace root.",
        raw.display()
    ))
}

fn generate_fallback_assets() -> String {
    println!("cargo:rerun-if-changed=assets/index.html");
    println!("cargo:rerun-if-changed=assets/index.css");
    let manifest_dir = env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set");
    let fallback_html = Path::new(&manifest_dir).join("assets/index.html");
    let fallback_css = Path::new(&manifest_dir).join("assets/index.css");
    let mut code = String::new();
    let _ = writeln!(
        code,
        "/// Whether `wprs-web-proxy` was built with a `WPRS_WEB_DIST_DIR` web client bundle."
    );
    let _ = writeln!(code, "pub const HAS_WEB_CLIENT_BUNDLE: bool = false;");
    let _ = writeln!(code);
    let _ = writeln!(
        code,
        "/// Built-in static web bundle embedded at compile time."
    );
    let _ = writeln!(code, "pub const EMBEDDED_ASSETS: &[EmbeddedAsset] = &[");
    let _ = writeln!(code, "    EmbeddedAsset {{");
    let _ = writeln!(code, "        path: \"/index.html\",");
    let _ = writeln!(code, "        content_type: \"text/html; charset=utf-8\",");
    let _ = writeln!(code, "        cache_control: \"no-cache\",");
    let _ = writeln!(
        code,
        "        body: include_bytes!({:?}),",
        fallback_html.to_str().expect("manifest path must be UTF-8")
    );
    let _ = writeln!(code, "    }},");
    let _ = writeln!(code, "    EmbeddedAsset {{");
    let _ = writeln!(code, "        path: \"/index.css\",");
    let _ = writeln!(code, "        content_type: \"text/css; charset=utf-8\",");
    let _ = writeln!(code, "        cache_control: \"no-cache\",");
    let _ = writeln!(
        code,
        "        body: include_bytes!({:?}),",
        fallback_css.to_str().expect("manifest path must be UTF-8")
    );
    let _ = writeln!(code, "    }},");
    let _ = writeln!(code, "];");
    code
}

fn generate_dist_assets(dist_dir: &Path) -> Result<String, String> {
    let canonical = resolve_dist_dir(dist_dir)?;
    if !canonical.is_dir() {
        return Err(format!(
            "WPRS_WEB_DIST_DIR={} is not a directory.",
            canonical.display()
        ));
    }

    let mut files = Vec::new();
    collect_dist_files(&canonical, &canonical, &mut files)?;
    files.sort_by(|a, b| a.0.cmp(&b.0));

    if !files.iter().any(|(url, _)| url == "/index.html") {
        return Err(format!(
            "WPRS_WEB_DIST_DIR={} must contain index.html.",
            canonical.display()
        ));
    }

    let mut code = String::new();
    let _ = writeln!(
        code,
        "/// Whether `wprs-web-proxy` was built with a `WPRS_WEB_DIST_DIR` web client bundle."
    );
    let _ = writeln!(code, "pub const HAS_WEB_CLIENT_BUNDLE: bool = true;");
    let _ = writeln!(code);
    let _ = writeln!(
        code,
        "/// Built-in static web bundle embedded at compile time."
    );
    let _ = writeln!(code, "pub const EMBEDDED_ASSETS: &[EmbeddedAsset] = &[");
    for (url_path, abs_path) in &files {
        let abs_str = abs_path.to_str().ok_or_else(|| {
            format!(
                "Non-UTF-8 path in WPRS_WEB_DIST_DIR: {}.",
                abs_path.display()
            )
        })?;
        let mime = content_type_for_path(abs_path);
        let _ = writeln!(code, "    EmbeddedAsset {{");
        let _ = writeln!(code, "        path: {url_path:?},");
        let _ = writeln!(code, "        content_type: {mime:?},");
        let _ = writeln!(code, "        cache_control: \"no-cache\",");
        let _ = writeln!(code, "        body: include_bytes!({abs_str:?}),");
        let _ = writeln!(code, "    }},");
    }
    let _ = writeln!(code, "];");
    Ok(code)
}

fn main() {
    println!("cargo:rerun-if-env-changed=WPRS_WEB_DIST_DIR");
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR must be set"));
    let generated = match env::var_os("WPRS_WEB_DIST_DIR") {
        Some(raw) if !raw.is_empty() => generate_dist_assets(Path::new(&raw))
            .unwrap_or_else(|err| panic!("Invalid WPRS_WEB_DIST_DIR: {err}")),
        _ => generate_fallback_assets(),
    };
    fs::write(out_dir.join("embedded_assets.rs"), generated)
        .expect("Failed to write generated embedded_assets.rs");
}
