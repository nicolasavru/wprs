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

//! Architecture-specific row kernel dispatch.

pub(crate) mod scalar;

#[cfg(test)]
pub(crate) use scalar::ScalarKernel;

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(miri)))]
mod avx2;
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(miri)))]
pub(crate) use avx2::Kernel;

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "ssse3",
    not(target_feature = "avx2"),
    not(miri)
))]
mod ssse3;
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "ssse3",
    not(target_feature = "avx2"),
    not(miri)
))]
pub(crate) use ssse3::Kernel;

#[cfg(all(target_arch = "aarch64", not(miri)))]
mod neon;
#[cfg(all(target_arch = "aarch64", not(miri)))]
pub(crate) use neon::Kernel;
#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "avx2", not(miri)),
    all(
        target_arch = "x86_64",
        target_feature = "ssse3",
        not(target_feature = "avx2"),
        not(miri)
    ),
    all(target_arch = "aarch64", not(miri)),
)))]
pub(crate) use scalar::ScalarKernel as Kernel;
