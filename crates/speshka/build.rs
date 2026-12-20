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

use std::error::Error;

#[cfg(feature = "jpeg")]
#[derive(Copy, Clone, Eq, PartialEq)]
enum ShimSanitizer {
    None,
    AddressAndUndefined,
    Thread,
}

#[cfg(feature = "jpeg")]
fn detect_shim_sanitizer() -> ShimSanitizer {
    println!("cargo:rerun-if-env-changed=CARGO_ENCODED_RUSTFLAGS");
    let encoded = std::env::var("CARGO_ENCODED_RUSTFLAGS").unwrap_or_default();
    let flags: Vec<&str> = encoded.split('\x1f').collect();
    let mut has_address = false;
    let mut has_thread = false;
    let mut i = 0;
    while i < flags.len() {
        let rest = if let Some(rest) = flags[i].strip_prefix("-Zsanitizer=") {
            Some(rest)
        } else if flags[i] == "-Z"
            && let Some(next) = flags.get(i + 1)
            && let Some(rest) = next.strip_prefix("sanitizer=")
        {
            i += 1;
            Some(rest)
        } else {
            None
        };
        if let Some(sanitizers) = rest {
            for san in sanitizers.split(',') {
                match san {
                    "address" => has_address = true,
                    "thread" => has_thread = true,
                    _ => {},
                }
            }
        }
        i += 1;
    }
    if has_address {
        ShimSanitizer::AddressAndUndefined
    } else if has_thread {
        ShimSanitizer::Thread
    } else {
        ShimSanitizer::None
    }
}

#[cfg(feature = "jpeg")]
fn apply_shim_sanitizer(cc_build: &mut cc::Build, sanitizer: ShimSanitizer) {
    match sanitizer {
        ShimSanitizer::None => {},
        ShimSanitizer::AddressAndUndefined => {
            cc_build
                .flag("-fsanitize=address,undefined")
                .flag("-fno-sanitize-recover=all")
                .flag("-fno-omit-frame-pointer");
            if cc_build.get_compiler().is_like_clang() {
                // `cc` automatically injects `-fsanitize=address` (not UBSan)
                // into `cmake`-built C dependencies under `-Z sanitizer=address`;
                // disable Clang's `-fsanitize=function` so indirect calls into
                // libjpeg without UBSan function-type metadata don't
                // false-positive.
                cc_build.flag("-fno-sanitize=function");
            }
        },
        ShimSanitizer::Thread => {
            cc_build
                .flag("-fsanitize=thread")
                .flag("-fno-omit-frame-pointer");
        },
    }
}

#[cfg(feature = "jpeg")]
fn build_jpeg_dqt_shim() -> Result<(), Box<dyn Error>> {
    use std::env;
    use std::path::PathBuf;

    println!("cargo:rerun-if-changed=src/jpeg_dqt_shim.c");
    let turbojpeg_includes: Vec<PathBuf> = env::var("DEP_TURBOJPEG_INCLUDE")
        .unwrap_or_default()
        .split(',')
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .collect();
    if !turbojpeg_includes
        .iter()
        .any(|dir| dir.join("jpeglib.h").is_file())
    {
        return Err(format!(
            "missing <jpeglib.h> in DEP_TURBOJPEG_INCLUDE ({turbojpeg_includes:?}); \
             ensure turbojpeg-sys builds vendored libjpeg-turbo or set TURBOJPEG_INCLUDE_DIR"
        )
        .into());
    }

    let sanitizer = detect_shim_sanitizer();

    let mut cc_build = cc::Build::new();
    cc_build
        .file("src/jpeg_dqt_shim.c")
        .warnings(true)
        .extra_warnings(true)
        .warnings_into_errors(true);
    for dir in &turbojpeg_includes {
        cc_build.include(dir);
    }
    apply_shim_sanitizer(&mut cc_build, sanitizer);
    cc_build.compile("wprs_jpeg_dqt_shim");

    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    println!("cargo::rustc-check-cfg=cfg(loom)");
    println!("cargo::rustc-check-cfg=cfg(miri_tree_borrows)");

    #[cfg(feature = "jpeg")]
    build_jpeg_dqt_shim()?;

    Ok(())
}
