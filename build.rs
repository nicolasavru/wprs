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

fn main() -> Result<(), Box<dyn Error>> {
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

    Ok(())
}
