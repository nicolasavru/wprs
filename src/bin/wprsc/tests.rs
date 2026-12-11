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

use bpaf::Parser;
use optional_struct::Applicable;
use ron::Options;
use ron::extensions::Extensions;

use super::*;

#[test]
#[cfg_attr(miri, ignore)]
fn test_wprsc_config_compression_cli_and_ron() {
    let default_cfg = WprscConfig::default();
    assert_eq!(
        default_cfg.resolved_compression_mode(),
        CompressionMode::Lossless
    );

    // `--print-default-config-and-exit` output must roundtrip through `OptionalWprscConfig`.
    let printed =
        ron::ser::to_string_pretty(&default_cfg, ron::ser::PrettyConfig::default()).unwrap();
    let parsed_opt: OptionalWprscConfig = Options::default()
        .with_default_extension(Extensions::IMPLICIT_SOME)
        .from_str(&printed)
        .unwrap();
    let mut applied = WprscConfig::default();
    parsed_opt.apply_to(&mut applied);
    assert_eq!(applied, default_cfg);

    // Hybrid RON overrides apply cleanly; invalid quality fails loudly.
    let hybrid_ron = "(compression_mode: Hybrid, jpeg_quality: 85, jpeg_subsamp: Sub420)";
    let hybrid_opt: OptionalWprscConfig = Options::default()
        .with_default_extension(Extensions::IMPLICIT_SOME)
        .from_str(hybrid_ron)
        .unwrap();
    let mut hybrid_cfg = WprscConfig::default();
    hybrid_opt.apply_to(&mut hybrid_cfg);
    assert_eq!(
        hybrid_cfg.resolved_compression_mode(),
        CompressionMode::Hybrid {
            quality: 85,
            subsamp: JpegSubsamp::Sub420,
        }
    );

    for bad_ron in ["(jpeg_quality: 0)", "(jpeg_quality: 101)"] {
        assert!(
            Options::default()
                .with_default_extension(Extensions::IMPLICIT_SOME)
                .from_str::<OptionalWprscConfig>(bad_ron)
                .is_err()
        );
    }

    // CLI flag parsing via `OptionalWprscConfig::args_parser`.
    let cli_opt = OptionalWprscConfig::args_parser()
        .to_options()
        .run_inner(
            &[
                "--compression-mode",
                "hybrid",
                "--jpeg-quality",
                "88",
                "--jpeg-subsamp",
                "422",
            ][..],
        )
        .unwrap();
    let mut cli_cfg = WprscConfig::default();
    cli_opt.apply_to(&mut cli_cfg);
    assert_eq!(
        cli_cfg.resolved_compression_mode(),
        CompressionMode::Hybrid {
            quality: 88,
            subsamp: JpegSubsamp::Sub422,
        }
    );
    assert!(
        OptionalWprscConfig::args_parser()
            .to_options()
            .run_inner(&["--jpeg-quality", "0"][..])
            .is_err()
    );
    assert!(
        OptionalWprscConfig::args_parser()
            .to_options()
            .run_inner(&["--jpeg-quality", "101"][..])
            .is_err()
    );
}
