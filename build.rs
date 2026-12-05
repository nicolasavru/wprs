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

use merkle_hash::Algorithm;
use merkle_hash::MerkleTree;

fn link_svt_av1_deps() {
    println!("cargo:rustc-link-lib=static=SvtAv1Enc");
    if env::var("CARGO_CFG_TARGET_FAMILY").as_deref() == Ok("unix") {
        println!("cargo:rustc-link-lib=m");
    }
}

fn build_svt_av1() -> Result<(), Box<dyn Error>> {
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
        .define("RTC_BUILD", Some("1"))
        .warnings(true)
        .extra_warnings(true)
        .warnings_into_errors(true);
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
    let dst = cmake::Config::new(&svt_src)
        .profile("Release")
        .define("RTC_BUILD", "ON")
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
        .define("CMAKE_RUNTIME_OUTPUT_DIRECTORY", &svt_bin_dir)
        .build();

    println!(
        "cargo:rustc-link-search=native={}",
        dst.join("lib").display()
    );
    link_svt_av1_deps();
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    println!("cargo::rustc-check-cfg=cfg(miri_tree_borrows)");
    println!("cargo:rerun-if-changed=src/serialization");
    let serialization_tree = MerkleTree::builder("./src/serialization")
        .algorithm(Algorithm::Blake3)
        .hash_names(false)
        .build()?;
    let serialization_hash = merkle_hash::bytes_to_hex(serialization_tree.root.item.hash);
    println!("cargo:rustc-env=SERIALIZATION_TREE_HASH={serialization_hash}");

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

    let mut cc_build = cc::Build::new();
    cc_build
        .file("src/jpeg_dqt_shim.c")
        .warnings(true)
        .extra_warnings(true)
        .warnings_into_errors(true);
    for dir in &turbojpeg_includes {
        cc_build.include(dir);
    }
    cc_build.compile("wprs_jpeg_dqt_shim");

    build_svt_av1()?;

    Ok(())
}
