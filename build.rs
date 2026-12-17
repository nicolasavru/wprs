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

use std::env;
use std::error::Error;
use std::path::PathBuf;

#[path = "build_support/schema_hash.rs"]
mod schema_hash;

#[derive(Copy, Clone, Eq, PartialEq)]
enum ShimSanitizer {
    None,
    AddressAndUndefined,
    Thread,
}

fn detect_shim_sanitizer() -> ShimSanitizer {
    println!("cargo:rerun-if-env-changed=CARGO_ENCODED_RUSTFLAGS");
    let encoded = env::var("CARGO_ENCODED_RUSTFLAGS").unwrap_or_default();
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

fn apply_shim_sanitizer(build: &mut cc::Build, sanitizer: ShimSanitizer) {
    match sanitizer {
        ShimSanitizer::None => {},
        ShimSanitizer::AddressAndUndefined => {
            build
                .flag("-fsanitize=address,undefined")
                .flag("-fno-sanitize-recover=all")
                .flag("-fno-omit-frame-pointer");
            if build.get_compiler().is_like_clang() {
                // Avoid false positives when calling uninstrumented libjpeg /
                // SVT-AV1 C function pointers under Clang's `-fsanitize=function`.
                build.flag("-fno-sanitize=function");
            }
        },
        ShimSanitizer::Thread => {
            build
                .flag("-fsanitize=thread")
                .flag("-fno-omit-frame-pointer");
        },
    }
}

#[cfg(feature = "av1")]
fn link_svt_av1_deps() {
    println!("cargo:rustc-link-lib=static=SvtAv1Enc");
    if env::var("CARGO_CFG_TARGET_FAMILY").as_deref() == Ok("unix") {
        println!("cargo:rustc-link-lib=m");
    }
}

/// Compile-time SVT-AV1 feature toggles shared by `src/svt_av1_shim.c` and the
/// vendored `libSvtAv1Enc.a` CMake build.
///
/// Upstream `EbConfigMacros.h` hard-defines `MIN_ENC_PRESET = ENC_M9` without
/// `#ifndef` when `RTC_BUILD=1`, so we disable `RTC_BUILD` and pass its five
/// size-saving toggles explicitly alongside `MIN_ENC_PRESET=7` to unlock
/// RTC presets `M7`/`M8` (and auto screen-content mode).
#[cfg(feature = "av1")]
const SVT_AV1_DEFINES: &[(&str, &str)] = &[
    ("MIN_ENC_PRESET", "7"),
    ("CONFIG_LOG_QUIET", "1"),
    ("CONFIG_ENABLE_HIGH_BIT_DEPTH", "0"),
    ("CONFIG_ENABLE_QUANT_MATRIX", "0"),
    ("CONFIG_ENABLE_OBMC", "0"),
    ("CONFIG_ENABLE_FILM_GRAIN", "0"),
];

#[cfg(feature = "av1")]
fn build_svt_av1(sanitizer: ShimSanitizer) -> Result<(), Box<dyn Error>> {
    println!("cargo:rerun-if-changed=src/svt_av1_shim.c");
    println!("cargo:rerun-if-env-changed=SVT_AV1_SOURCE");
    println!("cargo:rerun-if-env-changed=SVT_AV1_LIB_DIR");

    let svt_src = hwcodec_svt_av1_src::source_dir();
    let svt_api_dir = svt_src.join("Source/API");
    if !svt_api_dir.join("EbSvtAv1Enc.h").is_file() {
        return Err(format!(
            "missing <EbSvtAv1Enc.h> in bundled SVT-AV1 source ({})",
            svt_api_dir.display()
        )
        .into());
    }

    // Compile the C shim first so GNU ld resolves its references against
    // libSvtAv1Enc.a emitted below.
    let mut shim = cc::Build::new();
    shim.file("src/svt_av1_shim.c")
        .include(&svt_api_dir)
        .define("RTC_BUILD", Some("0"))
        .warnings(true)
        .extra_warnings(true)
        .warnings_into_errors(true);
    for &(key, val) in SVT_AV1_DEFINES {
        shim.define(key, Some(val));
    }
    apply_shim_sanitizer(&mut shim, sanitizer);
    shim.compile("wprs_svt_av1_shim");

    if env::var("SVT_AV1_SOURCE").as_deref() == Ok("explicit") {
        if let Ok(lib_dir) = env::var("SVT_AV1_LIB_DIR") {
            println!("cargo:rustc-link-search=native={lib_dir}");
        }
        link_svt_av1_deps();
        return Ok(());
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR")?);
    let svt_bin_dir = out_dir.join("svt_bin");
    let mut cmake_cfg = cmake::Config::new(&svt_src);
    cmake_cfg
        .profile("Release")
        .define("RTC_BUILD", "OFF")
        .define("BUILD_SHARED_LIBS", "OFF")
        .define("BUILD_APPS", "OFF")
        .define("BUILD_TESTING", "OFF")
        .define("SVT_AV1_LTO", "OFF")
        .define("EXCLUDE_HASH", "ON")
        .define("CMAKE_POSITION_INDEPENDENT_CODE", "ON")
        .define("CMAKE_INSTALL_LIBDIR", "lib")
        .define("CMAKE_OUTPUT_DIRECTORY", &svt_bin_dir)
        .define("CMAKE_ARCHIVE_OUTPUT_DIRECTORY", &svt_bin_dir)
        .define("CMAKE_LIBRARY_OUTPUT_DIRECTORY", &svt_bin_dir)
        .define("CMAKE_RUNTIME_OUTPUT_DIRECTORY", &svt_bin_dir);
    for &(key, val) in SVT_AV1_DEFINES {
        cmake_cfg.cflag(format!("-D{key}={val}"));
    }
    let dst = cmake_cfg.build();

    println!(
        "cargo:rustc-link-search=native={}",
        dst.join("lib").display()
    );
    link_svt_av1_deps();
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    println!("cargo::rustc-check-cfg=cfg(miri_tree_borrows)");
    println!("cargo:rerun-if-changed=Cargo.lock");
    println!("cargo:rerun-if-changed=build_support/schema_hash.rs");
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR")?);
    let schema = schema_hash::compute_schema_for_manifest_dir(&manifest_dir)?;
    for rel_file in &schema.watched_files {
        println!("cargo:rerun-if-changed={rel_file}");
    }
    if schema.digest.hashed_types.is_empty() || schema.digest.hashed_consts.is_empty() {
        return Err(format!(
            "Serialization schema extraction unexpectedly found {} types and {} constants.",
            schema.digest.hashed_types.len(),
            schema.digest.hashed_consts.len(),
        )
        .into());
    }
    assert_eq!(
        schema.digest.hash.len(),
        64,
        "Expected 64-char hex SHA-256 schema hash"
    );
    println!(
        "cargo:rustc-env=SERIALIZATION_TREE_HASH={}",
        schema.digest.hash
    );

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

    #[cfg(feature = "av1")]
    build_svt_av1(sanitizer)?;

    Ok(())
}
