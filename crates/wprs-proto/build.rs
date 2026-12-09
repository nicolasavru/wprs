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

fn main() -> Result<(), Box<dyn Error>> {
    println!("cargo::rustc-check-cfg=cfg(kani)");
    println!("cargo::rustc-check-cfg=cfg(loom)");
    println!("cargo::rustc-check-cfg=cfg(miri_tree_borrows)");
    println!("cargo:rerun-if-changed=build_support/schema_hash.rs");
    println!("cargo:rerun-if-changed=src/serialization");
    println!("cargo:rerun-if-changed=../speshka/src/format.rs");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR")?);
    let schema = schema_hash::compute_schema_for_manifest_dir(&manifest_dir)
        .map_err(|err| format!("failed to compute serialization schema hash: {err}"))?;
    if !schema
        .watched_files
        .iter()
        .any(|path| path == "../speshka/src/format.rs")
    {
        return Err("Expected ../speshka/src/format.rs to be hashed into schema digest.".into());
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
    for watched in &schema.watched_files {
        println!("cargo:rerun-if-changed={watched}");
    }
    println!(
        "cargo:rustc-env=SERIALIZATION_TREE_HASH={}",
        schema.digest.hash
    );
    Ok(())
}
