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

/// vec4 u8 struct-of-array data structures.
use bytemuck::Pod;
use bytemuck::Zeroable;
use itertools::izip;
use rkyv::Archive;
use rkyv::Deserialize;
use rkyv::Serialize;
use static_assertions::assert_eq_size;

/// Convenience layer for operating on arrays of u8s that represent 4-vectors.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Archive, Deserialize, Serialize)]
#[repr(C, packed)]
pub struct Vec4u8(pub u8, pub u8, pub u8, pub u8);

assert_eq_size!(Vec4u8, [u8; 4]);

// SAFETY:
// * is inhabited
// * all bit patterns, including all-zeroes, are valid
// * has no uninit/padding bytes
// * u8 is Pod
// * is repr(C)
// * contains no pointer types or interior mutability
// * a shared reference allows only read-only access
unsafe impl Zeroable for Vec4u8 {}
unsafe impl Pod for Vec4u8 {}

impl Vec4u8 {
    pub fn new() -> Self {
        Self(0, 0, 0, 0)
    }
}

impl Default for Vec4u8 {
    fn default() -> Self {
        Self::new()
    }
}

/// 4-vectors of u8s in struct-of-array format.
///
/// Not interchangable with `Vec<Vec4u8>`, that is in array-of-struct format.
#[derive(Clone, Debug, Eq, PartialEq, Archive, Deserialize, Serialize)]
pub struct Vec4u8s(Vec<u8>);

impl Vec4u8s {
    pub fn new() -> Self {
        Self(Vec::new())
    }

    /// # Panics
    /// If len is not a multiple of 4.
    pub fn with_total_size(n: usize) -> Self {
        assert!(n.is_multiple_of(4));
        Self(vec![0; n])
    }

    pub fn len(&self) -> usize {
        self.0.len() / 4
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn resize(&mut self, new_len: usize) {
        self.0.resize(new_len * 4, 0);
    }

    pub fn parts(&self) -> (&[u8], &[u8], &[u8], &[u8]) {
        let len = self.len();
        let (part0, rest) = self.0.split_at(len);
        let (part1, rest) = rest.split_at(len);
        let (part2, part3) = rest.split_at(len);
        (part0, part1, part2, part3)
    }

    pub fn parts_mut(&mut self) -> (&mut [u8], &mut [u8], &mut [u8], &mut [u8]) {
        let len = self.len();
        let (part0, rest) = self.0.split_at_mut(len);
        let (part1, rest) = rest.split_at_mut(len);
        let (part2, part3) = rest.split_at_mut(len);
        (part0, part1, part2, part3)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&u8, &u8, &u8, &u8)> {
        let (p0, p1, p2, p3) = self.parts();
        izip!(p0, p1, p2, p3)
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = (&mut u8, &mut u8, &mut u8, &mut u8)> {
        let (p0, p1, p2, p3) = self.parts_mut();
        izip!(p0, p1, p2, p3)
    }

    pub fn chunks(&self, n: usize) -> impl Iterator<Item = (&[u8], &[u8], &[u8], &[u8])> {
        let (p0, p1, p2, p3) = self.parts();
        izip!(p0.chunks(n), p1.chunks(n), p2.chunks(n), p3.chunks(n))
    }

    pub fn chunks_exact(&self, n: usize) -> impl Iterator<Item = (&[u8], &[u8], &[u8], &[u8])> {
        let (p0, p1, p2, p3) = self.parts();
        izip!(
            p0.chunks_exact(n),
            p1.chunks_exact(n),
            p2.chunks_exact(n),
            p3.chunks_exact(n)
        )
    }

    pub fn chunks_mut(
        &mut self,
        n: usize,
    ) -> impl Iterator<Item = (&mut [u8], &mut [u8], &mut [u8], &mut [u8])> {
        let (p0, p1, p2, p3) = self.parts_mut();
        izip!(
            p0.chunks_mut(n),
            p1.chunks_mut(n),
            p2.chunks_mut(n),
            p3.chunks_mut(n)
        )
    }

    pub fn chunks_exact_mut(
        &mut self,
        n: usize,
    ) -> impl Iterator<Item = (&mut [u8], &mut [u8], &mut [u8], &mut [u8])> {
        let (p0, p1, p2, p3) = self.parts_mut();
        izip!(
            p0.chunks_exact_mut(n),
            p1.chunks_exact_mut(n),
            p2.chunks_exact_mut(n),
            p3.chunks_exact_mut(n)
        )
    }
}

impl Default for Vec4u8s {
    fn default() -> Self {
        Self::new()
    }
}

impl From<Vec4u8s> for Vec<u8> {
    fn from(vec4u8: Vec4u8s) -> Self {
        vec4u8.0
    }
}

impl From<Vec<u8>> for Vec4u8s {
    fn from(vec: Vec<u8>) -> Self {
        assert!(vec.len().is_multiple_of(4));
        Self(vec)
    }
}

impl AsRef<[u8]> for Vec4u8s {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

#[cfg(test)]
#[path = "vec4u8_tests.rs"]
mod tests;
