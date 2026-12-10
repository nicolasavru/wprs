// Copyright 2025 Google LLC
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

use std::io::Read;
use std::io::Write;
use std::mem;

use bytes::Buf;
use bytes::BufMut;
use rkyv::util::AlignedVec;
use static_assertions::const_assert;

use crate::prelude::*;

const_assert!(mem::size_of::<usize>() >= mem::size_of::<u32>());

/// Explicit version tag hashed into `SERIALIZATION_TREE_HASH` for hand-framed
/// wire encodings whose function bodies are intentionally excluded from the
/// schema hash so byte-preserving refactors keep the digest stable.
///
/// Bump this constant whenever changing the wire format of:
/// - `impl Framed` in `src/serialization/framing.rs` (`u8`, `bool`, `u32`,
///   `usize`, `NonZeroUsize`, `Vec<u8>`, `AlignedVec`, `String`),
/// - `impl Framed` in `src/serialization/mod.rs` (`Version`, `MessageType`),
/// - `impl Framed` and `streaming_framed_decompress_*` in
///   `src/sharding_compression.rs` (`CompressedShard`, `CompressedShards`), or
/// - message sequencing in `read_loop` / `write_loop` (`src/serialization/mod.rs`).
#[allow(dead_code)]
pub(crate) const WIRE_FRAMING_VERSION: u32 = 1;

const MAX_FRAMED_VEC_PREALLOC: usize = 64 * 1024;

#[inline]
pub(crate) fn decode_tag<T: TryFrom<u8>>(raw: u8, label: &str) -> Result<T> {
    T::try_from(raw).map_err(|_| anyhow!("invalid {label} tag: {raw}"))
}

#[inline]
pub(crate) fn write_fixed<const N: usize, W: Write>(
    stream: &mut W,
    encode: impl FnOnce(&mut &mut [u8]),
) -> Result<()> {
    let mut buf = [0u8; N];
    let mut cur = buf.as_mut_slice();
    encode(&mut cur);
    assert_eq!(cur.remaining_mut(), 0, "fixed {N}-byte write underflowed");
    stream.write_all(&buf).location(loc!())
}

#[inline]
pub(crate) fn read_fixed<const N: usize, R: Read, T>(
    stream: &mut R,
    decode: impl FnOnce(&mut &[u8]) -> Result<T>,
) -> Result<T> {
    let mut buf = [0u8; N];
    stream.read_exact(&mut buf).location(loc!())?;
    let mut cur = buf.as_slice();
    let val = decode(&mut cur)?;
    assert_eq!(
        cur.remaining(),
        0,
        "fixed {N}-byte read left trailing bytes"
    );
    Ok(val)
}

#[inline]
pub(crate) fn read_tag<T: TryFrom<u8>, R: Read>(stream: &mut R, label: &str) -> Result<T> {
    decode_tag(u8::framed_read(stream).location(loc!())?, label)
}

fn read_exact_vec_with_cap<R: Read>(
    stream: &mut R,
    len: usize,
    initial_cap: usize,
) -> Result<Vec<u8>> {
    let mut buf = Vec::with_capacity(initial_cap);
    let read = stream
        .take(len as u64)
        .read_to_end(&mut buf)
        .location(loc!())?;
    if read != len {
        bail!("unexpected EOF reading framed bytes: expected {len} bytes, got {read}");
    }
    Ok(buf)
}

/// Reads an exact known `len` bytes from `stream`, capping initial capacity so
/// truncated streams with unbounded length headers cannot trigger oversized
/// pre-allocations.
fn read_exact_vec_capped<R: Read>(stream: &mut R, len: usize) -> Result<Vec<u8>> {
    read_exact_vec_with_cap(stream, len, len.min(MAX_FRAMED_VEC_PREALLOC))
}

pub trait Framed: Sized {
    fn framed_write<W: Write>(&self, stream: &mut W) -> Result<()>;
    fn framed_read<R: Read>(stream: &mut R) -> Result<Self>;
}

impl Framed for u8 {
    fn framed_write<W: Write>(&self, stream: &mut W) -> Result<()> {
        write_fixed::<1, _>(stream, |cur| cur.put_u8(*self))
    }

    fn framed_read<R: Read>(stream: &mut R) -> Result<Self> {
        read_fixed::<1, _, _>(stream, |cur| Ok(cur.get_u8()))
    }
}

impl Framed for bool {
    fn framed_write<W: Write>(&self, stream: &mut W) -> Result<()> {
        u8::from(*self).framed_write(stream)
    }

    fn framed_read<R: Read>(stream: &mut R) -> Result<Self> {
        Ok(u8::framed_read(stream).location(loc!())? != 0)
    }
}

impl Framed for u32 {
    fn framed_write<W: Write>(&self, stream: &mut W) -> Result<()> {
        write_fixed::<4, _>(stream, |cur| cur.put_u32(*self))
    }

    fn framed_read<R: Read>(stream: &mut R) -> Result<Self> {
        read_fixed::<4, _, _>(stream, |cur| Ok(cur.get_u32()))
    }
}

impl Framed for usize {
    fn framed_write<W: Write>(&self, stream: &mut W) -> Result<()> {
        u32::try_from(*self)
            .context(loc!(), "framed usize exceeds u32::MAX")?
            .framed_write(stream)
    }

    fn framed_read<R: Read>(stream: &mut R) -> Result<Self> {
        u32::framed_read(stream).map(|u| u as Self)
    }
}

impl Framed for Vec<u8> {
    fn framed_write<W: Write>(&self, stream: &mut W) -> Result<()> {
        self.len().framed_write(stream).location(loc!())?;
        stream.write_all(self).location(loc!())?;
        Ok(())
    }

    fn framed_read<R: Read>(stream: &mut R) -> Result<Self> {
        let len = u32::framed_read(stream).location(loc!())? as usize;
        read_exact_vec_capped(stream, len)
    }
}

impl Framed for AlignedVec {
    fn framed_write<W: Write>(&self, stream: &mut W) -> Result<()> {
        self.len().framed_write(stream).location(loc!())?;
        stream.write_all(self).location(loc!())?;
        Ok(())
    }

    fn framed_read<R: Read>(stream: &mut R) -> Result<Self> {
        let len = u32::framed_read(stream).location(loc!())?;
        let mut buf = Self::new();
        buf.resize(len as usize, 0);
        stream.read_exact(&mut buf).location(loc!())?;
        Ok(buf)
    }
}

#[cfg(test)]
#[path = "framing_tests.rs"]
mod tests;
