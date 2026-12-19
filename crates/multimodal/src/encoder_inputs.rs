//! Shared encoder-input types for all encoder-backed modalities.
//!
//! The primary encoder input comes in two forms. Most processors produce it
//! as `f32`, normalized. The processors that patchify pixels (the Qwen-VL
//! family) produce the image's own bytes in the model's patch layout plus the
//! normalization a float destination applies ([`EncoderInput::U8`]): the
//! destination's dtype, or no normalization at all for an engine that
//! normalizes on device, is then one pass at serialization
//! ([`EncoderInput::write_as`]), and a cache of preprocessed inputs holds
//! bytes, a quarter of the floats, valid for every destination.

use std::{
    borrow::Cow,
    collections::HashMap,
    fmt,
    mem::{size_of, size_of_val},
    ops::Range,
    str::FromStr,
};

use anyhow::{Context, Result as AnyhowResult};
use ndarray::{Array, ArrayD, ArrayViewD, Axis, Dimension, IxDyn, Slice};

use crate::{
    buffer_pool, pixel_convert,
    types::FieldLayout,
    vision::{execution, scratch},
    WireBytes,
};

/// The dtypes an encoder input is written in for the wire.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncoderDtype {
    Float32,
    BFloat16,
    Float16,
    /// The image's own bytes, for an engine that rescales and normalizes on
    /// device. Only an [`EncoderInput::U8`] can be written this way exactly.
    Uint8,
}

impl EncoderDtype {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Float32 => "float32",
            Self::BFloat16 => "bfloat16",
            Self::Float16 => "float16",
            Self::Uint8 => "uint8",
        }
    }

    pub fn element_size(self) -> usize {
        match self {
            Self::Float32 => 4,
            Self::BFloat16 | Self::Float16 => 2,
            Self::Uint8 => 1,
        }
    }
}

impl fmt::Display for EncoderDtype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for EncoderDtype {
    type Err = String;

    /// The wire names and their common spellings (`fp32`, `bf16`, `half`, ...),
    /// matched without regard to case and without copying the name.
    fn from_str(dtype: &str) -> Result<Self, Self::Err> {
        const SPELLINGS: [(&str, EncoderDtype); 11] = [
            ("float32", EncoderDtype::Float32),
            ("fp32", EncoderDtype::Float32),
            ("f32", EncoderDtype::Float32),
            ("bfloat16", EncoderDtype::BFloat16),
            ("bf16", EncoderDtype::BFloat16),
            ("float16", EncoderDtype::Float16),
            ("fp16", EncoderDtype::Float16),
            ("f16", EncoderDtype::Float16),
            ("half", EncoderDtype::Float16),
            ("uint8", EncoderDtype::Uint8),
            ("u8", EncoderDtype::Uint8),
        ];
        let name = dtype.trim();
        SPELLINGS
            .iter()
            .find(|(spelling, _)| name.eq_ignore_ascii_case(spelling))
            .map(|(_, dtype)| *dtype)
            .ok_or_else(|| format!("unsupported encoder input dtype {name:?}"))
    }
}

/// Round an `f32` to the nearest `bfloat16` (ties to even), as the bits.
#[inline]
pub fn f32_to_bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fff + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Round an `f32` to the nearest `float16` (ties to even), as the bits.
#[inline]
pub fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7fffff;

    if exp == 0xff {
        // Infinity or NaN; keep a NaN a NaN.
        return sign | 0x7c00 | if mant != 0 { 0x200 } else { 0 };
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased < -25 {
        return sign;
    }
    if unbiased < -14 {
        // Subnormal: shift the implicit one into the mantissa.
        let full = mant | 0x800000;
        let shift = (-14 - unbiased) as u32;
        let shifted = full >> (13 + shift);
        let remainder = full & ((1u32 << (13 + shift)) - 1);
        let halfway = 1u32 << (12 + shift);
        let rounded = match remainder.cmp(&halfway) {
            std::cmp::Ordering::Greater => shifted + 1,
            std::cmp::Ordering::Equal => shifted + (shifted & 1),
            std::cmp::Ordering::Less => shifted,
        };
        return sign | rounded as u16;
    }
    let half_exp = ((unbiased + 15) as u32) << 10;
    let half_mant = mant >> 13;
    let remainder = mant & 0x1fff;
    let mut result = half_exp | half_mant;
    if remainder > 0x1000 || (remainder == 0x1000 && (half_mant & 1) == 1) {
        result += 1;
    }
    sign | result as u16
}

/// The per-channel map from a pixel byte to the normalized value a float
/// destination takes: `(value * scale - offset[c]) / divisor[c]` in `f32`,
/// the arithmetic of the reference image processors (the torchvision-backed
/// ones the serving engines run). They fuse rescale and normalize by scaling
/// the mean and std into byte units and then subtract once and divide once,
/// so a byte maps to the same `f32` here as there, and so to the same
/// narrower float when the engine casts it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PixelNorm {
    /// Multiplies the byte first: the rescale factor when the bytes are
    /// rescaled but not normalized, else 1.
    pub scale: f32,
    /// Subtracted next, per channel: the mean, in byte units when the bytes
    /// are rescaled as well (`f32(mean) * f32(1 / rescale_factor)`, the
    /// reference's own rounding, as `pixel_norm` in the Qwen base builds it);
    /// 0 without normalization.
    pub offset: [f32; 3],
    /// Divides last, per channel: the std in the same units and the same
    /// rounding as `offset`; 1 without normalization.
    pub divisor: [f32; 3],
    /// Consecutive elements of one channel within a row of the encoder
    /// input: for a patch layout `[C, temporal, patch_h, patch_w]` the
    /// temporal × patch_h × patch_w product. Channel `c` owns elements
    /// `[c * channel_block, (c + 1) * channel_block)` of every row.
    pub channel_block: usize,
}

impl PixelNorm {
    /// The `f32` each byte maps to, per channel.
    pub fn table_f32(&self) -> [[f32; 256]; 3] {
        std::array::from_fn(|channel| {
            std::array::from_fn(|value| {
                (value as f32 * self.scale - self.offset[channel]) / self.divisor[channel]
            })
        })
    }

    fn table_u16(&self, convert: fn(f32) -> u16) -> [[u16; 256]; 3] {
        let table = self.table_f32();
        std::array::from_fn(|channel| std::array::from_fn(|value| convert(table[channel][value])))
    }
}

/// The primary encoder input, in the form its processor produced it.
#[derive(Debug, Clone, PartialEq)]
pub enum EncoderInput {
    /// Normalized floats, the form of most processors.
    F32(ArrayD<f32>),
    /// The image's own bytes in the model's patch layout (rows of
    /// `channel_block × 3` elements per channel block), with the
    /// normalization a float destination applies.
    U8 {
        patches: ArrayD<u8>,
        norm: PixelNorm,
    },
    /// The encoder input already in a wire dtype: `shape`'s elements as
    /// little-endian `dtype` values, written from pixel bytes with `norm`,
    /// or by a processor's own arithmetic that `norm` approximates, in one
    /// pass (the patch layout and the normalization together, for a
    /// destination whose dtype was known before preprocessing). A
    /// destination of that dtype reads it as it is; a narrower float dtype
    /// is derived exactly from a `float32` wire; nothing else is.
    Wire {
        bytes: Vec<u8>,
        dtype: EncoderDtype,
        shape: Vec<usize>,
        norm: PixelNorm,
    },
    /// An immutable view of a cacheable wire allocation.
    SharedWire {
        bytes: Box<WireBytes>,
        dtype: EncoderDtype,
        shape: Vec<usize>,
        norm: PixelNorm,
    },
}

impl<D: Dimension> From<Array<f32, D>> for EncoderInput {
    fn from(array: Array<f32, D>) -> Self {
        Self::F32(array.into_dyn())
    }
}

impl EncoderInput {
    /// Pixel bytes in the model's patch layout with their normalization.
    pub fn bytes<D: Dimension>(patches: Array<u8, D>, norm: PixelNorm) -> Self {
        Self::U8 {
            patches: patches.into_dyn(),
            norm,
        }
    }

    pub fn shape(&self) -> &[usize] {
        match self {
            Self::F32(array) => array.shape(),
            Self::U8 { patches, .. } => patches.shape(),
            Self::Wire { shape, .. } | Self::SharedWire { shape, .. } => shape,
        }
    }

    pub fn ndim(&self) -> usize {
        self.shape().len()
    }

    /// Elements in all.
    pub(crate) fn len(&self) -> usize {
        self.shape().iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// A [`Wire`](Self::Wire) whose byte count is checked against its shape
    /// and dtype, the invariant every reader of the variant relies on.
    pub fn wire(
        bytes: Vec<u8>,
        dtype: EncoderDtype,
        shape: Vec<usize>,
        norm: PixelNorm,
    ) -> Result<Self, String> {
        let expected = shape.iter().product::<usize>() * dtype.element_size();
        if bytes.len() != expected {
            return Err(format!(
                "wire holds {} bytes, {expected} needed for {shape:?} in {dtype}",
                bytes.len()
            ));
        }
        Ok(Self::Wire {
            bytes,
            dtype,
            shape,
            norm,
        })
    }

    /// Bytes per element as stored.
    pub(crate) fn element_size(&self) -> usize {
        match self {
            Self::F32(_) => size_of::<f32>(),
            Self::U8 { .. } => size_of::<u8>(),
            Self::Wire { dtype, .. } | Self::SharedWire { dtype, .. } => dtype.element_size(),
        }
    }

    /// Bytes as stored.
    pub fn nbytes(&self) -> usize {
        self.len() * self.element_size()
    }

    /// The normalization bytes carry; `None` for floats, already normalized.
    pub fn pixel_norm(&self) -> Option<PixelNorm> {
        match self {
            Self::F32(_) => None,
            Self::U8 { norm, .. } | Self::Wire { norm, .. } | Self::SharedWire { norm, .. } => {
                Some(*norm)
            }
        }
    }

    /// The input as normalized `f32`: borrowed when it is one, materialized
    /// through the normalization table when it is bytes (the same values the
    /// processors produced when they normalized while patchifying), and the
    /// wire's own values widened when it is already a wire (exact for a
    /// `float32` wire; a narrower wire holds its rounded values).
    pub fn as_f32(&self) -> Cow<'_, ArrayD<f32>> {
        match self {
            Self::F32(array) => Cow::Borrowed(array),
            Self::Wire {
                bytes,
                dtype,
                shape,
                norm,
            } => Cow::Owned(
                ArrayD::from_shape_vec(IxDyn(shape), wire_to_f32(bytes, *dtype, norm))
                    .unwrap_or_else(|_| ArrayD::zeros(IxDyn(shape))),
            ),
            Self::SharedWire {
                bytes,
                dtype,
                shape,
                norm,
            } => Cow::Owned(
                ArrayD::from_shape_vec(IxDyn(shape), wire_to_f32(bytes, *dtype, norm))
                    .unwrap_or_else(|_| ArrayD::zeros(IxDyn(shape))),
            ),
            Self::U8 { patches, norm } => {
                let table = norm.table_f32();
                let block = norm.channel_block.max(1);
                let row = row_len(patches.shape());
                let mut out = vec![0f32; patches.len()];
                let standard = patches.as_standard_layout();
                let src = standard.as_slice().unwrap_or(&[]);
                fill_rows(&mut out, src, row, |dst, src| {
                    for (i, (d, &v)) in dst.iter_mut().zip(src).enumerate() {
                        *d = table[(i / block) % 3][v as usize];
                    }
                });
                Cow::Owned(
                    ArrayD::from_shape_vec(patches.raw_dim(), out)
                        .unwrap_or_else(|_| ArrayD::zeros(patches.raw_dim())),
                )
            }
        }
    }

    /// The input as normalized `f32`, owned: a move for floats.
    pub(crate) fn into_f32(self) -> ArrayD<f32> {
        match self {
            Self::F32(array) => array,
            other => other.as_f32().into_owned(),
        }
    }

    /// The input as little-endian bytes of `dtype`, consuming it: bytes
    /// already in `dtype` move out; anything else is written as
    /// [`EncoderInputView::try_write_as`] writes it, with its errors, and
    /// the written-out bytes or patches go back to the buffer pool, a
    /// written-out float tensor's storage to the thread's scratch pool.
    pub fn into_bytes_as(self, dtype: EncoderDtype) -> Result<Vec<u8>, String> {
        match self {
            Self::Wire {
                bytes,
                dtype: own,
                shape,
                ..
            } if own == dtype => {
                let expected = shape.iter().product::<usize>() * dtype.element_size();
                if bytes.len() != expected {
                    return Err(format!(
                        "wire holds {} bytes, {expected} needed for {shape:?} in {dtype}",
                        bytes.len()
                    ));
                }
                Ok(bytes)
            }
            other => {
                let written = other.view().try_write_as(dtype);
                match other {
                    Self::Wire { bytes, .. } => buffer_pool::recycle(bytes),
                    Self::U8 { patches, .. } => {
                        buffer_pool::recycle(patches.into_raw_vec_and_offset().0);
                    }
                    // The processors take their float tensors from the
                    // thread's scratch pool and give back what they consume
                    // on the way; the tensor they hand out comes back here,
                    // so the next image's take on this thread is warm
                    // instead of a fresh allocation faulted in page by page.
                    // On a thread that never takes (one that only writes
                    // tensors made elsewhere) the pool keeps nothing, so the
                    // give costs that thread no residency.
                    Self::F32(array) => scratch::give_f32(array.into_raw_vec_and_offset().0),
                    Self::SharedWire { .. } => {}
                }
                written
            }
        }
    }

    /// Consume this input as wire bytes, preserving immutable cache storage.
    /// A float tensor in row-major order asked as `float32` leaves as the
    /// wire itself on a little-endian target: its storage is the payload,
    /// where [`into_bytes_as`](Self::into_bytes_as) writes a copy of it into
    /// a pooled buffer.
    pub fn into_wire_bytes_as(self, dtype: EncoderDtype) -> Result<WireBytes, String> {
        match self {
            Self::F32(array)
                if dtype == EncoderDtype::Float32
                    && cfg!(target_endian = "little")
                    && array.is_standard_layout() =>
            {
                let len = array.len();
                let (values, start) = array.into_raw_vec_and_offset();
                Ok(WireBytes::floats(values, start.unwrap_or(0), len))
            }
            Self::SharedWire {
                bytes,
                dtype: own,
                shape,
                ..
            } if own == dtype => {
                let expected = shape.iter().product::<usize>() * dtype.element_size();
                if bytes.len() != expected {
                    return Err(format!(
                        "wire holds {} bytes, {expected} needed for {shape:?} in {dtype}",
                        bytes.len()
                    ));
                }
                Ok(*bytes)
            }
            other => other.into_bytes_as(dtype).map(Into::into),
        }
    }

    /// Share the wire allocation so independent cache entries can view its rows.
    pub fn share_wire(&mut self, max_capacity: usize) -> bool {
        match self {
            Self::Wire {
                bytes,
                dtype,
                shape,
                norm,
            } if bytes.capacity() <= max_capacity => {
                let bytes = WireBytes::shared(std::mem::take(bytes));
                *self = Self::SharedWire {
                    bytes: Box::new(bytes),
                    dtype: *dtype,
                    shape: std::mem::take(shape),
                    norm: *norm,
                };
                true
            }
            Self::SharedWire { bytes, .. } => bytes
                .shared_allocation()
                .is_some_and(|(_, capacity)| capacity <= max_capacity),
            _ => false,
        }
    }

    /// Full allocation retained by a shared wire input.
    pub fn shared_allocation(&self) -> Option<(usize, usize)> {
        match self {
            Self::SharedWire { bytes, .. } => bytes.shared_allocation(),
            _ => None,
        }
    }

    /// The normalized values flattened in row-major order.
    pub fn flat_f32(&self) -> Cow<'_, [f32]> {
        match self {
            Self::F32(array) => match array.as_slice() {
                Some(slice) => Cow::Borrowed(slice),
                None => Cow::Owned(array.iter().copied().collect()),
            },
            Self::U8 { .. } | Self::Wire { .. } | Self::SharedWire { .. } => {
                Cow::Owned(self.as_f32().into_owned().into_raw_vec_and_offset().0)
            }
        }
    }

    /// This input, borrowed: what the per-destination writers take.
    pub fn view(&self) -> EncoderInputView<'_> {
        match self {
            Self::F32(array) => EncoderInputView::F32(array.view()),
            Self::U8 { patches, norm } => EncoderInputView::U8 {
                patches: patches.view(),
                norm: *norm,
            },
            Self::Wire {
                bytes,
                dtype,
                shape,
                norm,
            } => EncoderInputView::Wire {
                bytes,
                dtype: *dtype,
                shape: shape.clone(),
                norm: *norm,
            },
            Self::SharedWire {
                bytes,
                dtype,
                shape,
                norm,
            } => EncoderInputView::Wire {
                bytes,
                dtype: *dtype,
                shape: shape.clone(),
                norm: *norm,
            },
        }
    }

    /// [`EncoderInputView::write_as`] for the whole input.
    pub fn write_as(&self, dtype: EncoderDtype) -> Vec<u8> {
        self.view().write_as(dtype)
    }

    /// Rows `[start, start + len)` along the first axis, as an owned input.
    #[cfg(test)]
    pub(crate) fn slice_axis0(&self, start: usize, len: usize) -> AnyhowResult<Self> {
        Ok(self.view().slice_axis0(start, len)?.to_owned())
    }

    /// Split a batch along axis zero in order. Shared wires retain their backing.
    pub fn split_axis0(&self, lengths: &[usize]) -> AnyhowResult<Vec<Self>> {
        let input = self.view();
        let mut start = 0;
        let views = lengths
            .iter()
            .map(|&len| {
                let view = input.slice_axis0(start, len)?;
                start += len;
                Ok(view)
            })
            .collect::<AnyhowResult<Vec<_>>>()?;
        anyhow::ensure!(
            self.shape().first() == Some(&start),
            "slice lengths do not cover the encoder input"
        );
        if let Self::SharedWire { bytes, .. } = self {
            if bytes.shared_allocation().is_some() {
                let mut offset = 0;
                return views
                    .into_iter()
                    .map(|view| {
                        let EncoderInputView::Wire {
                            bytes: slice,
                            dtype,
                            shape,
                            norm,
                        } = view
                        else {
                            anyhow::bail!("expected a wire view");
                        };
                        let end = offset + slice.len();
                        let bytes = bytes
                            .shared_slice(offset..end)
                            .context("invalid wire slice")?;
                        offset = end;
                        Ok(Self::SharedWire {
                            bytes: Box::new(bytes),
                            dtype,
                            shape,
                            norm,
                        })
                    })
                    .collect();
            }
        }
        let tasks = execution::task_count(self.nbytes(), views.len(), 1);
        if tasks == 1 {
            return Ok(views.iter().map(EncoderInputView::to_owned).collect());
        }

        let mut parts = vec![None; views.len()];
        let chunk_len = views.len().div_ceil(tasks);
        execution::scope(|spawner| {
            for (views, slots) in views.chunks(chunk_len).zip(parts.chunks_mut(chunk_len)) {
                spawner.spawn(move |_| {
                    for (view, slot) in views.iter().zip(slots) {
                        *slot = Some(view.to_owned());
                    }
                });
            }
        });
        parts
            .into_iter()
            .collect::<Option<_>>()
            .context("missing encoder slice")
    }

    /// Stack inputs along the first axis. Bytes stack with bytes of the same
    /// normalization, floats with floats; the two forms do not mix.
    pub(crate) fn concat(parts: &[&Self]) -> AnyhowResult<Self> {
        let first = parts.first().context("cannot join zero encoder inputs")?;
        match first {
            Self::Wire { .. } | Self::SharedWire { .. } => {
                let (_, dtype, shape, norm) = first.wire_fields().context("expected wire input")?;
                let mut byte_len = 0usize;
                let mut rows = 0usize;
                let mut slices = Vec::with_capacity(parts.len());
                let mut contiguous = match first {
                    Self::SharedWire { bytes, .. } => bytes.shared_slice(0..bytes.len()),
                    _ => None,
                };
                for (index, part) in parts.iter().enumerate() {
                    let (bytes, part_dtype, part_shape, part_norm) = part.wire_fields().context(
                        "encoder inputs of the batch parts mix wire bytes with other forms",
                    )?;
                    anyhow::ensure!(
                        part_dtype == dtype && part_norm == norm && part_shape.get(1..) == shape.get(1..),
                        "encoder inputs of the batch parts disagree on wire dtype, normalization or shape"
                    );
                    byte_len = byte_len
                        .checked_add(bytes.len())
                        .context("joined wire byte length overflows usize")?;
                    rows += part_shape.first().copied().unwrap_or(0);
                    slices.push(bytes);
                    if index > 0
                        && contiguous.as_mut().is_some_and(|wire| match part {
                            Self::SharedWire { bytes, .. } => !wire.join_adjacent(bytes),
                            _ => true,
                        })
                    {
                        contiguous = None;
                    }
                }
                let mut joined = shape.to_vec();
                if let Some(first_dim) = joined.first_mut() {
                    *first_dim = rows;
                }
                if let Some(bytes) = contiguous {
                    let expected = joined.iter().product::<usize>() * dtype.element_size();
                    anyhow::ensure!(
                        bytes.len() == expected,
                        "wire holds {} bytes, {expected} needed for {joined:?} in {dtype}",
                        bytes.len()
                    );
                    Ok(Self::SharedWire {
                        bytes: Box::new(bytes),
                        dtype,
                        shape: joined,
                        norm,
                    })
                } else {
                    Self::wire(concat_byte_slices(&slices, byte_len)?, dtype, joined, norm)
                        .map_err(anyhow::Error::msg)
                }
            }
            Self::F32(_) => {
                let views = parts
                    .iter()
                    .map(|part| match part {
                        Self::F32(array) => Ok(array.view()),
                        Self::U8 { .. } | Self::Wire { .. } | Self::SharedWire { .. } => {
                            Err(anyhow::anyhow!(
                                "encoder inputs of the batch parts mix bytes and floats"
                            ))
                        }
                    })
                    .collect::<AnyhowResult<Vec<_>>>()?;
                Ok(Self::F32(ndarray::concatenate(Axis(0), &views).context(
                    "encoder inputs of the batch parts do not stack",
                )?))
            }
            Self::U8 { norm, .. } => {
                let views = parts
                    .iter()
                    .map(|part| match part {
                        Self::U8 {
                            patches,
                            norm: other,
                        } if other == norm => Ok(patches.view()),
                        Self::U8 { .. } => Err(anyhow::anyhow!(
                            "encoder inputs of the batch parts disagree on pixel normalization"
                        )),
                        Self::F32(_) | Self::Wire { .. } | Self::SharedWire { .. } => {
                            Err(anyhow::anyhow!(
                                "encoder inputs of the batch parts mix bytes and floats"
                            ))
                        }
                    })
                    .collect::<AnyhowResult<Vec<_>>>()?;
                Ok(Self::U8 {
                    patches: ndarray::concatenate(Axis(0), &views)
                        .context("encoder inputs of the batch parts do not stack")?,
                    norm: *norm,
                })
            }
        }
    }

    /// The wire representation, borrowed without cloning its shape or storage.
    fn wire_fields(&self) -> Option<(&[u8], EncoderDtype, &[usize], PixelNorm)> {
        match self {
            Self::Wire {
                bytes,
                dtype,
                shape,
                norm,
            } => Some((bytes, *dtype, shape, *norm)),
            Self::SharedWire {
                bytes,
                dtype,
                shape,
                norm,
            } => Some((bytes, *dtype, shape, *norm)),
            _ => None,
        }
    }
}

/// Copy large byte batches into disjoint output bands on the shared pool.
fn concat_byte_slices(slices: &[&[u8]], len: usize) -> AnyhowResult<Vec<u8>> {
    let tasks = execution::task_count(len, slices.len(), 1);
    if tasks == 1 {
        // Pooled like the banded join below: a buffer of the exact length is
        // no class of the pool, so every request would allocate it anew.
        let mut bytes = buffer_pool::take_empty(len).context("cannot reserve the joined wire")?;
        for slice in slices {
            bytes.extend_from_slice(slice);
        }
        return Ok(bytes);
    }

    let mut bytes = buffer_pool::try_take(len).context("cannot reserve the joined wire")?;
    let mut remaining = bytes.as_mut_slice();
    execution::scope(|spawner| {
        for group in slices.chunks(slices.len().div_ceil(tasks)) {
            let group_len = group.iter().map(|slice| slice.len()).sum();
            let (mut dest, rest) = remaining.split_at_mut(group_len);
            remaining = rest;
            spawner.spawn(move |_| {
                for src in group {
                    let (band, rest) = dest.split_at_mut(src.len());
                    band.copy_from_slice(src);
                    dest = rest;
                }
            });
        }
    });
    Ok(bytes)
}

/// A borrowed [`EncoderInput`]: the whole, or rows of it. Per-destination
/// materialization lives here so an item sliced out of a batch is written
/// without first being copied.
#[derive(Debug, Clone)]
pub enum EncoderInputView<'a> {
    F32(ArrayViewD<'a, f32>),
    U8 {
        patches: ArrayViewD<'a, u8>,
        norm: PixelNorm,
    },
    /// Rows of a [`EncoderInput::Wire`]: `shape`'s elements as `dtype` bytes.
    Wire {
        bytes: &'a [u8],
        dtype: EncoderDtype,
        shape: Vec<usize>,
        norm: PixelNorm,
    },
}

impl<'a> EncoderInputView<'a> {
    pub fn shape(&self) -> &[usize] {
        match self {
            Self::F32(array) => array.shape(),
            Self::U8 { patches, .. } => patches.shape(),
            Self::Wire { shape, .. } => shape,
        }
    }

    /// Elements in all.
    pub fn len(&self) -> usize {
        self.shape().iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// An owned copy, in the same form.
    pub fn to_owned(&self) -> EncoderInput {
        match self {
            Self::F32(array) => EncoderInput::F32(array.to_owned()),
            Self::U8 { patches, norm } => EncoderInput::U8 {
                patches: patches.to_owned(),
                norm: *norm,
            },
            Self::Wire {
                bytes,
                dtype,
                shape,
                norm,
            } => EncoderInput::Wire {
                bytes: bytes.to_vec(),
                dtype: *dtype,
                shape: shape.clone(),
                norm: *norm,
            },
        }
    }

    /// Rows `[start, start + len)` along the first axis, still borrowed.
    pub fn slice_axis0(&self, start: usize, len: usize) -> AnyhowResult<Self> {
        let rows = self.shape().first().copied().unwrap_or(0);
        anyhow::ensure!(
            start.checked_add(len).is_some_and(|end| end <= rows),
            "rows {start}..{} are out of bounds for {rows} rows",
            start.saturating_add(len)
        );
        let range = Slice::from(start..start + len);
        Ok(match self {
            Self::F32(array) => Self::F32(array.clone().slice_axis_move(Axis(0), range)),
            Self::U8 { patches, norm } => Self::U8 {
                patches: patches.clone().slice_axis_move(Axis(0), range),
                norm: *norm,
            },
            Self::Wire {
                bytes,
                dtype,
                shape,
                norm,
            } => {
                // The bytes of a row are those of the axes after the first:
                // one element for a wire of one axis, which `row_len` reads
                // as one row. The wire must hold exactly its rows.
                let row_bytes = shape
                    .iter()
                    .skip(1)
                    .try_fold(dtype.element_size(), |row, &dim| row.checked_mul(dim))
                    .filter(|&row| rows.checked_mul(row) == Some(bytes.len()))
                    .context("wire bytes do not match their shape")?;
                // A byte wire reads an element's channel from its place in the
                // buffer; a part of one axis could start or end inside a cycle.
                anyhow::ensure!(
                    *dtype != EncoderDtype::Uint8 || shape.len() != 1 || len == rows || len == 0,
                    "a byte wire of one axis is not sliced apart"
                );
                let mut sliced = shape.clone();
                if let Some(first_dim) = sliced.first_mut() {
                    *first_dim = len;
                }
                Self::Wire {
                    bytes: bytes
                        .get(start * row_bytes..(start + len) * row_bytes)
                        .context("wire bytes shorter than their shape")?,
                    dtype: *dtype,
                    shape: sliced,
                    norm: *norm,
                }
            }
        })
    }

    /// The input as little-endian bytes of `dtype`, in row-major order.
    ///
    /// Bytes to a float dtype go through the normalization table once;
    /// floats to a narrower dtype are rounded to nearest even. `Uint8` from
    /// bytes is the bytes themselves; from floats it is the rounded, clamped
    /// value, for a caller that knows its floats are whole numbers.
    pub fn write_as(&self, dtype: EncoderDtype) -> Vec<u8> {
        // A wire that cannot be written in the dtype asked for leaves nothing
        // behind (an empty tensor the destination rejects) rather than values
        // that are not the reference's; the paths that build a request use
        // [`try_write_as`](Self::try_write_as) and report it instead.
        self.try_write_as(dtype).unwrap_or_else(|message| {
            tracing::error!(%message, "encoder input not written");
            Vec::new()
        })
    }

    /// [`write_as`](Self::write_as) with its error: a wire written in another
    /// dtype than its own (a `float32` wire narrows to the half widths; no
    /// other conversion is exact), or a wire whose bytes do not match its
    /// shape.
    pub fn try_write_as(&self, dtype: EncoderDtype) -> Result<Vec<u8>, String> {
        // A pooled buffer: `write_into` covers it or writes nothing.
        let mut out = buffer_pool::take(self.len() * dtype.element_size());
        if let Err(message) = self.write_into(dtype, &mut out) {
            buffer_pool::recycle(out);
            return Err(message);
        }
        Ok(out)
    }

    /// Whether [`write_into`](Self::write_into) can write this input in
    /// `dtype`, decided before a destination (a shared-memory segment) is
    /// prepared for it.
    pub fn writable_as(&self, dtype: EncoderDtype) -> Result<(), String> {
        match self {
            Self::Wire { dtype: own, .. }
                if *own != dtype
                    && !(*own == EncoderDtype::Float32
                        && matches!(dtype, EncoderDtype::BFloat16 | EncoderDtype::Float16)) =>
            {
                Err(format!(
                    "encoder input holds {own} wire values, which cannot be written as {dtype}"
                ))
            }
            _ => Ok(()),
        }
    }

    /// [`write_as`](Self::write_as) into a buffer the caller owns (a
    /// shared-memory mapping), which must hold exactly `len() *
    /// dtype.element_size()` bytes.
    pub fn write_into(&self, dtype: EncoderDtype, out: &mut [u8]) -> Result<(), String> {
        let expected = self.len() * dtype.element_size();
        if out.len() != expected {
            return Err(format!(
                "encoder input buffer holds {} bytes, {expected} needed for {dtype}",
                out.len()
            ));
        }
        let row = row_len(self.shape());
        match self {
            Self::Wire {
                bytes, dtype: own, ..
            } => write_wire(bytes, *own, dtype, out),
            Self::U8 { patches, norm } => {
                write_u8(patches, norm, row, dtype, out);
                Ok(())
            }
            Self::F32(array) => {
                write_f32(array, row, dtype, out);
                Ok(())
            }
        }
    }
}

/// A wire's bytes written as `asked`: copied in its own dtype, rounded to a
/// narrower float from a `float32` wire (the normalized values exactly, so
/// the halves round as the float path rounds), nothing else.
fn write_wire(
    bytes: &[u8],
    own: EncoderDtype,
    asked: EncoderDtype,
    out: &mut [u8],
) -> Result<(), String> {
    match (own, asked) {
        (own, asked) if own == asked => {
            if bytes.len() != out.len() {
                return Err(format!(
                    "wire holds {} bytes, {} needed for its shape in {own}",
                    bytes.len(),
                    out.len()
                ));
            }
            out.copy_from_slice(bytes);
            Ok(())
        }
        (EncoderDtype::Float32, EncoderDtype::BFloat16) => {
            narrow_wire(bytes, out, f32_to_bf16_bits)
        }
        (EncoderDtype::Float32, EncoderDtype::Float16) => narrow_wire(bytes, out, f32_to_f16_bits),
        (own, asked) => Err(format!(
            "encoder input holds {own} wire values, which cannot be written as {asked}"
        )),
    }
}

/// A `float32` wire narrowed to a half width, `convert` fixed at compile time
/// so the conversion inlines into the loop whichever half it is.
fn narrow_wire(bytes: &[u8], out: &mut [u8], convert: impl Fn(f32) -> u16) -> Result<(), String> {
    if bytes.len() != 2 * out.len() {
        return Err(format!(
            "wire holds {} bytes, {} needed for its shape in float32",
            bytes.len(),
            2 * out.len()
        ));
    }
    for (d, word) in out
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(bytes.as_chunks::<4>().0)
    {
        *d = convert(f32::from_le_bytes(*word)).to_le_bytes();
    }
    Ok(())
}

/// Pixel bytes in their patch layout (rows of `row` elements) written as
/// `dtype`: the bytes themselves for `Uint8`, the normalization table's
/// values for a float dtype.
fn write_u8(
    patches: &ArrayViewD<'_, u8>,
    norm: &PixelNorm,
    row: usize,
    dtype: EncoderDtype,
    out: &mut [u8],
) {
    let standard = patches.as_standard_layout();
    let src = standard.as_slice().unwrap_or(&[]);
    let block = norm.channel_block.max(1);
    match dtype {
        EncoderDtype::Uint8 => out.copy_from_slice(src),
        EncoderDtype::Float32 => {
            let table = norm.table_f32().map(|channel| channel.map(f32::to_bits));
            fill_rows_bytes(out, src, row, 4, |dst, src| {
                pixel_convert::write_f32(dst, src, block, norm, &table);
            });
        }
        EncoderDtype::BFloat16 => {
            let table = norm.table_u16(f32_to_bf16_bits);
            fill_rows_bytes(out, src, row, 2, |dst, src| {
                pixel_convert::write_bf16(dst, src, block, norm, &table);
            });
        }
        EncoderDtype::Float16 => {
            let table = norm.table_u16(f32_to_f16_bits);
            fill_rows_bytes(out, src, row, 2, |dst, src| {
                pixel_convert::write_u16(dst, src, block, &table);
            });
        }
    }
}

/// Normalized floats (rows of `row` elements) written as `dtype` through
/// [`write_floats`], in bands of rows for the float widths.
fn write_f32(array: &ArrayViewD<'_, f32>, row: usize, dtype: EncoderDtype, out: &mut [u8]) {
    let standard = array.as_standard_layout();
    let src = standard.as_slice().unwrap_or(&[]);
    match dtype {
        EncoderDtype::Uint8 => write_floats(out, src, dtype),
        float => fill_rows_bytes(out, src, row, float.element_size(), |dst, src| {
            write_floats(dst, src, float);
        }),
    }
}

/// Floats written as `dtype`: raw bytes for `Float32`, nearest-even for half widths, rounded
/// and clamped for `Uint8`. The dtype matches once outside the loop so the conversion inlines,
/// except for `BFloat16` runs of [`BF16_WORDS_OUT_OF_LINE`] or more ([`write_bf16_words`]) and
/// every `Float16` run, which goes to the cold [`write_f16_floats`]. Direct-to-wire processors
/// call this too so every value matches the two-pass wire encoding.
pub(crate) fn write_floats(dst: &mut [u8], src: &[f32], dtype: EncoderDtype) {
    debug_assert_eq!(dst.len(), src.len() * dtype.element_size());
    match dtype {
        EncoderDtype::Float32 => write_words(dst, src, f32::to_le_bytes),
        EncoderDtype::BFloat16 if src.len() < BF16_WORDS_OUT_OF_LINE => {
            write_words(dst, src, |v| f32_to_bf16_bits(v).to_le_bytes());
        }
        EncoderDtype::BFloat16 => write_bf16_words(dst, src),
        EncoderDtype::Float16 => write_f16_floats(dst, src),
        EncoderDtype::Uint8 => write_words(dst, src, |v| [v.round().clamp(0.0, 255.0) as u8]),
    }
}

#[cfg(test)]
thread_local! {
    static F16_SCALAR_TAIL_VALUES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Out-of-line cold `float16` float writer: owns the threshold, AVX2+F16C chunk
/// dispatch, and scalar tail so callers keep their hot `f32`/`bf16` layout.
#[cold]
#[inline(never)]
fn write_f16_floats(dst: &mut [u8], src: &[f32]) {
    let done = if src.len() >= F16_WORDS_DISPATCH_MIN {
        write_f16_words(dst, src)
    } else {
        0
    };
    let tail = &src[done..];
    #[cfg(test)]
    F16_SCALAR_TAIL_VALUES.with(|c| c.set(c.get() + tail.len()));
    for (d, &v) in dst[done * 2..].as_chunks_mut::<2>().0.iter_mut().zip(tail) {
        *d = f32_to_f16_bits(v).to_le_bytes();
    }
}

/// The shortest `bfloat16` run [`write_floats`] sends to [`write_bf16_words`].
/// A shorter run takes the inline loop and pays no call through the dispatch
/// pointer; from here on the out-of-line function costs no more than the
/// inline loop, by count.
const BF16_WORDS_OUT_OF_LINE: usize = 32;

/// Shortest `float16` run [`write_f16_floats`] sends through [`write_f16_words`]; every `float16`
/// run is already out of line there, and shorter runs skip the dispatch call for its scalar loop.
const F16_WORDS_DISPATCH_MIN: usize = 8;

/// [`f32_to_bf16_bits`] of every float of `src`, in turn, as the two-byte
/// words of `dst`. The rounding is integer steps on each value alone, which
/// the compiler runs on several values at once where the target has 256-bit
/// integer vectors: `multiversion` compiles the function with AVX2 and
/// without and selects the clone at the first call. Every call goes through
/// the pointer that choice sets, so [`write_floats`] hands it only runs of
/// [`BF16_WORDS_OUT_OF_LINE`] values or more.
#[cfg_attr(
    target_arch = "x86_64",
    multiversion::multiversion(targets("x86_64+avx2"))
)]
fn write_bf16_words(dst: &mut [u8], src: &[f32]) {
    for (d, &v) in dst.as_chunks_mut::<2>().0.iter_mut().zip(src) {
        *d = f32_to_bf16_bits(v).to_le_bytes();
    }
}

/// Writes whole 8-float chunks of the floats of `src` that fit in `dst` as `float16` bytes and
/// returns how many it wrote, never more than `src.len().min(dst.len() / 2)`. Returns `0` when
/// `avx2` and `f16c` are globally enabled so the caller's scalar loop runs safely.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "f16c"
))]
fn write_f16_words(_dst: &mut [u8], _src: &[f32]) -> usize {
    0
}

/// Writes whole 8-float chunks of the floats of `src` that fit in `dst` as `float16` bytes and
/// returns how many it wrote, never more than `src.len().min(dst.len() / 2)`. Uses F16C
/// round-to-nearest-even (`_MM_FROUND_TO_NEAREST_INT`, ignoring MXCSR) and clears NaN payload
/// bits so every `f32` bit pattern matches [`f32_to_f16_bits`]; returns `0` without F16C.
#[cfg(all(
    target_arch = "x86_64",
    not(all(target_feature = "avx2", target_feature = "f16c"))
))]
#[multiversion::multiversion(targets("x86_64+avx2+f16c"))]
fn write_f16_words(dst: &mut [u8], src: &[f32]) -> usize {
    multiversion::target::match_target! {
        "x86_64+avx2+f16c" => write_f16_words_f16c(dst, src),
        _ => {
            let _ = (dst, src);
            0
        }
    }
}

/// Returns `0` off x86-64 so the caller's scalar loop converts `src` through [`f32_to_f16_bits`].
#[cfg(not(target_arch = "x86_64"))]
fn write_f16_words(_dst: &mut [u8], _src: &[f32]) -> usize {
    0
}

/// Whether [`write_floats`] runs its runtime AVX2+F16C `float16` kernel on this
/// target and CPU (`false` when `avx2,f16c` are globally enabled or off x86-64).
pub(crate) fn f16c_kernel_runs() -> bool {
    #[cfg(all(
        target_arch = "x86_64",
        not(all(target_feature = "avx2", target_feature = "f16c"))
    ))]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("f16c")
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        not(all(target_feature = "avx2", target_feature = "f16c"))
    )))]
    {
        false
    }
}

#[cfg(all(
    test,
    target_arch = "x86_64",
    not(all(target_feature = "avx2", target_feature = "f16c"))
))]
thread_local! {
    static F16C_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static F16C_VALUES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Number of `float16` values converted by `write_f16_words_f16c` on this thread.
#[cfg(test)]
pub(crate) fn f16c_kernel_values() -> usize {
    #[cfg(all(
        target_arch = "x86_64",
        not(all(target_feature = "avx2", target_feature = "f16c"))
    ))]
    {
        F16C_VALUES.with(std::cell::Cell::get)
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        not(all(target_feature = "avx2", target_feature = "f16c"))
    )))]
    {
        0
    }
}

/// Vectorized `f32` to `float16` chunk writer matching [`f32_to_f16_bits`] on every `f32`.
/// Clamps to `src.len().min(dst.len() / 2)` so the returned count never exceeds `dst`, and
/// masks NaN payload bits `[8:0]` after `vcvtps2ph` so NaNs canonicalize to `sign | 0x7e00`.
#[cfg(all(
    target_arch = "x86_64",
    not(all(target_feature = "avx2", target_feature = "f16c"))
))]
#[target_feature(enable = "avx2,f16c")]
fn write_f16_words_f16c(dst: &mut [u8], src: &[f32]) -> usize {
    #[cfg(test)]
    F16C_CALLS.with(|c| c.set(c.get() + 1));
    use core::arch::x86_64::{
        __m256, _mm256_and_si256, _mm256_andnot_si256, _mm256_cmpgt_epi16, _mm256_cvtps_ph,
        _mm256_set1_epi16, _mm256_set_m128i, _mm_and_si128, _mm_andnot_si128, _mm_cmpgt_epi16,
        _mm_set1_epi16, _MM_FROUND_TO_NEAREST_INT,
    };
    let mask_abs_256 = _mm256_set1_epi16(0x7fff);
    let inf_bits_256 = _mm256_set1_epi16(0x7c00);
    let mask_payload_256 = _mm256_set1_epi16(0x01ff);
    let usable = src.len().min(dst.len() / 2);
    let src = &src[..usable];
    let dst = &mut dst[..usable * 2];
    let (chunks16, rest16) = src.as_chunks::<16>();
    let (out16, out_rest16) = dst.as_chunks_mut::<32>();
    for (chunk, slot) in chunks16.iter().zip(out16.iter_mut()) {
        let [v0, v1]: [__m256; 2] = bytemuck::must_cast(*chunk);
        let h0 = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(v0);
        let h1 = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(v1);
        let h = _mm256_set_m128i(h1, h0);
        let is_nan = _mm256_cmpgt_epi16(_mm256_and_si256(h, mask_abs_256), inf_bits_256);
        let h = _mm256_andnot_si256(_mm256_and_si256(is_nan, mask_payload_256), h);
        *slot = bytemuck::must_cast(h);
    }
    let (chunks8, _rest) = rest16.as_chunks::<8>();
    let (out8, _out_rest) = out_rest16.as_chunks_mut::<16>();
    let mask_abs = _mm_set1_epi16(0x7fff);
    let inf_bits = _mm_set1_epi16(0x7c00);
    let mask_payload = _mm_set1_epi16(0x01ff);
    for (chunk, slot) in chunks8.iter().zip(out8.iter_mut()) {
        let v: __m256 = bytemuck::must_cast(*chunk);
        let h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(v);
        let is_nan = _mm_cmpgt_epi16(_mm_and_si128(h, mask_abs), inf_bits);
        let h = _mm_andnot_si128(_mm_and_si128(is_nan, mask_payload), h);
        *slot = bytemuck::must_cast(h);
    }
    let written = chunks16.len() * 16 + chunks8.len() * 8;
    #[cfg(test)]
    F16C_VALUES.with(|v| v.set(v.get() + written));
    written
}

/// `word` of every float of `src`, in turn, as the `N`-byte words of `dst`.
fn write_words<const N: usize>(dst: &mut [u8], src: &[f32], word: impl Fn(f32) -> [u8; N]) {
    for (d, &v) in dst.as_chunks_mut::<N>().0.iter_mut().zip(src) {
        *d = word(v);
    }
}

/// A wire's values as `f32`: exact from a `float32` wire, the rounded values
/// widened from the narrower floats, the normalization applied to bytes.
fn wire_to_f32(bytes: &[u8], dtype: EncoderDtype, norm: &PixelNorm) -> Vec<f32> {
    match dtype {
        EncoderDtype::Float32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect(),
        EncoderDtype::BFloat16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|half| f32::from_bits(u32::from(u16::from_le_bytes(*half)) << 16))
            .collect(),
        EncoderDtype::Float16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|half| f16_bits_to_f32(u16::from_le_bytes(*half)))
            .collect(),
        EncoderDtype::Uint8 => {
            let table = norm.table_f32();
            let block = norm.channel_block.max(1);
            bytes
                .iter()
                .enumerate()
                .map(|(i, &v)| table[(i / block) % 3][v as usize])
                .collect()
        }
    }
}

/// The `f32` a `float16` bit pattern denotes (exact).
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x3ff);
    let value = match exp {
        0 => {
            if mant == 0 {
                0
            } else {
                // Subnormal: normalize the mantissa.
                let shift = mant.leading_zeros() - 21;
                let mant = (mant << shift) & 0x3ff;
                ((113 - shift) << 23) | (mant << 13)
            }
        }
        0x1f => 0x7f80_0000 | (mant << 13),
        _ => ((exp + 112) << 23) | (mant << 13),
    };
    f32::from_bits(sign | value)
}

/// Elements per row: everything but the first axis (the whole input when it
/// has one axis).
fn row_len(shape: &[usize]) -> usize {
    match shape {
        [] => 0,
        [n] => *n,
        [_, rest @ ..] => rest.iter().product::<usize>().max(1),
    }
}

/// Run `fill(dst_rows, src_rows)` over row bands, concurrently when the
/// executor allows it: each band is a whole number of rows so a channel
/// block never straddles two bands.
fn fill_rows<T: Copy + Send + Sync, S: Copy + Send + Sync>(
    out: &mut [T],
    src: &[S],
    row: usize,
    fill: impl Fn(&mut [T], &[S]) + Sync,
) {
    let rows = src.len().checked_div(row).unwrap_or(0);
    let tasks = execution::task_count(size_of_val(out), rows, 32);
    if tasks <= 1 {
        fill(out, src);
        return;
    }
    let band_rows = rows.div_ceil(tasks);
    execution::scope(|spawner| {
        let fill = &fill;
        let (mut out_rest, mut src_rest) = (out, src);
        while !out_rest.is_empty() {
            let n = band_rows.min(out_rest.len() / row.max(1));
            let (dst, dst_tail) = out_rest.split_at_mut(n * row);
            let (band_src, src_tail) = src_rest.split_at(n * row);
            out_rest = dst_tail;
            src_rest = src_tail;
            spawner.spawn(move |_| fill(dst, band_src));
        }
    });
}

/// [`fill_rows`] for a byte output of `width` bytes per element.
fn fill_rows_bytes<S: Copy + Send + Sync>(
    out: &mut [u8],
    src: &[S],
    row: usize,
    width: usize,
    fill: impl Fn(&mut [u8], &[S]) + Sync,
) {
    let rows = src.len().checked_div(row).unwrap_or(0);
    let tasks = execution::task_count(out.len(), rows, 32);
    if tasks <= 1 {
        fill(out, src);
        return;
    }
    let band_rows = rows.div_ceil(tasks);
    execution::scope(|spawner| {
        let fill = &fill;
        let (mut out_rest, mut src_rest) = (out, src);
        while !out_rest.is_empty() {
            let n = band_rows.min(src_rest.len() / row.max(1));
            let (dst, dst_tail) = out_rest.split_at_mut(n * row * width);
            let (band_src, src_tail) = src_rest.split_at(n * row);
            out_rest = dst_tail;
            src_rest = src_tail;
            spawner.spawn(move |_| fill(dst, band_src));
        }
    });
}

/// Model-specific auxiliary output values.
#[derive(Debug, Clone)]
pub enum ModelSpecificValue {
    /// A tensor with shape information (data as flat vec, shape as dims)
    Tensor { data: Vec<f32>, shape: Vec<usize> },

    /// A tensor of integers (e.g., aspect_ratio_ids)
    IntTensor { data: Vec<i64>, shape: Vec<usize> },

    /// A tensor of unsigned integers (e.g., image_grid_thw)
    UintTensor { data: Vec<u32>, shape: Vec<usize> },

    /// Simple integer value
    Int(i64),

    /// Simple float value
    Float(f64),

    /// List of integers
    IntVec(Vec<i64>),

    /// List of unsigned integers
    UintVec(Vec<u32>),

    /// List of floats
    FloatVec(Vec<f32>),

    /// List of tuples (e.g., media item sizes)
    TupleVec(Vec<(u32, u32)>),

    /// Boolean flag
    Bool(bool),
}

impl ModelSpecificValue {
    /// Create a 1D int tensor from a vector.
    pub fn int_1d(data: Vec<i64>) -> Self {
        let len = data.len();
        Self::IntTensor {
            data,
            shape: vec![len],
        }
    }

    /// Create a 2D int tensor.
    pub fn int_2d(data: Vec<i64>, rows: usize, cols: usize) -> Self {
        Self::IntTensor {
            data,
            shape: vec![rows, cols],
        }
    }

    /// Interpret this value as per-item flat sizes.
    pub fn as_flat_sizes(&self) -> AnyhowResult<Vec<usize>> {
        match self {
            Self::IntTensor { data, .. } => data
                .iter()
                .map(|&v| usize::try_from(v).context("negative flat size"))
                .collect(),
            Self::UintTensor { data, .. } => Ok(data.iter().map(|&v| v as usize).collect()),
            Self::IntVec(values) => values
                .iter()
                .map(|&v| usize::try_from(v).context("negative flat size"))
                .collect(),
            Self::UintVec(values) => Ok(values.iter().map(|&v| v as usize).collect()),
            _ => Err(anyhow::anyhow!("unsupported flat sizes value type")),
        }
    }

    /// Slice item-batched metadata along the first dimension.
    pub fn slice_first_dim(&self, start: usize, len: usize) -> AnyhowResult<Self> {
        match self {
            Self::Tensor { data, shape } => {
                let (data, shape) = slice_tensor_first_dim(data, shape, start, len)?;
                Ok(Self::Tensor { data, shape })
            }
            Self::IntTensor { data, shape } => {
                let (data, shape) = slice_tensor_first_dim(data, shape, start, len)?;
                Ok(Self::IntTensor { data, shape })
            }
            Self::UintTensor { data, shape } => {
                let (data, shape) = slice_tensor_first_dim(data, shape, start, len)?;
                Ok(Self::UintTensor { data, shape })
            }
            Self::IntVec(values) => Ok(Self::IntVec(slice_1d(values, start, len)?.to_vec())),
            Self::UintVec(values) => Ok(Self::UintVec(slice_1d(values, start, len)?.to_vec())),
            Self::FloatVec(values) => Ok(Self::FloatVec(slice_1d(values, start, len)?.to_vec())),
            Self::TupleVec(values) => Ok(Self::TupleVec(slice_1d(values, start, len)?.to_vec())),
            _ => Ok(self.clone()),
        }
    }

    /// Where the rows `start..start + len` along the first dimension stand in
    /// the data, with the shape they make: what [`Self::slice_first_dim`]
    /// copies, read in place, under the same checks. `None` for a value with
    /// no first dimension, which a slice keeps whole.
    pub fn first_dim_span(&self, start: usize, len: usize) -> AnyhowResult<Option<FirstDimSpan>> {
        let span = match self {
            Self::Tensor { data, shape } => tensor_first_dim_span(data.len(), shape, start, len)?,
            Self::IntTensor { data, shape } => {
                tensor_first_dim_span(data.len(), shape, start, len)?
            }
            Self::UintTensor { data, shape } => {
                tensor_first_dim_span(data.len(), shape, start, len)?
            }
            Self::IntVec(values) => span_1d(values.len(), start, len)?,
            Self::UintVec(values) => span_1d(values.len(), start, len)?,
            Self::FloatVec(values) => span_1d(values.len(), start, len)?,
            Self::TupleVec(values) => span_1d(values.len(), start, len)?,
            _ => return Ok(None),
        };
        Ok(Some(span))
    }

    /// Stack per-item values along their first dimension. A scalar has no
    /// item dimension: it must be the same in every part and is kept once.
    pub(crate) fn concat_first_dim(parts: &[&Self]) -> AnyhowResult<Self> {
        let first = parts.first().context("cannot join zero values")?;
        match first {
            Self::Tensor { .. } => {
                let (data, shape) = concat_tensors(parts, |part| match part {
                    Self::Tensor { data, shape } => Some((data.as_slice(), shape.as_slice())),
                    _ => None,
                })?;
                Ok(Self::Tensor { data, shape })
            }
            Self::IntTensor { .. } => {
                let (data, shape) = concat_tensors(parts, |part| match part {
                    Self::IntTensor { data, shape } => Some((data.as_slice(), shape.as_slice())),
                    _ => None,
                })?;
                Ok(Self::IntTensor { data, shape })
            }
            Self::UintTensor { .. } => {
                let (data, shape) = concat_tensors(parts, |part| match part {
                    Self::UintTensor { data, shape } => Some((data.as_slice(), shape.as_slice())),
                    _ => None,
                })?;
                Ok(Self::UintTensor { data, shape })
            }
            Self::IntVec(_) => Ok(Self::IntVec(concat_vecs(parts, |part| match part {
                Self::IntVec(values) => Some(values.as_slice()),
                _ => None,
            })?)),
            Self::UintVec(_) => Ok(Self::UintVec(concat_vecs(parts, |part| match part {
                Self::UintVec(values) => Some(values.as_slice()),
                _ => None,
            })?)),
            Self::FloatVec(_) => Ok(Self::FloatVec(concat_vecs(parts, |part| match part {
                Self::FloatVec(values) => Some(values.as_slice()),
                _ => None,
            })?)),
            Self::TupleVec(_) => Ok(Self::TupleVec(concat_vecs(parts, |part| match part {
                Self::TupleVec(values) => Some(values.as_slice()),
                _ => None,
            })?)),
            Self::Int(_) | Self::Float(_) | Self::Bool(_) => {
                anyhow::ensure!(
                    parts.iter().all(|part| part.same_scalar(first)),
                    "scalar model-specific value differs between batch parts"
                );
                Ok((*first).clone())
            }
        }
    }

    fn same_scalar(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Int(a), Self::Int(b)) => a == b,
            (Self::Float(a), Self::Float(b)) => a.to_bits() == b.to_bits(),
            (Self::Bool(a), Self::Bool(b)) => a == b,
            _ => false,
        }
    }

    /// Whether two values carry the same thing. Floats compare by bits so that
    /// two values that were written from the same source always match.
    fn same_value(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::Tensor {
                    data: a,
                    shape: a_shape,
                },
                Self::Tensor {
                    data: b,
                    shape: b_shape,
                },
            ) => a_shape == b_shape && same_floats(a, b),
            (
                Self::IntTensor {
                    data: a,
                    shape: a_shape,
                },
                Self::IntTensor {
                    data: b,
                    shape: b_shape,
                },
            ) => a_shape == b_shape && a == b,
            (
                Self::UintTensor {
                    data: a,
                    shape: a_shape,
                },
                Self::UintTensor {
                    data: b,
                    shape: b_shape,
                },
            ) => a_shape == b_shape && a == b,
            (Self::IntVec(a), Self::IntVec(b)) => a == b,
            (Self::UintVec(a), Self::UintVec(b)) => a == b,
            (Self::FloatVec(a), Self::FloatVec(b)) => same_floats(a, b),
            (Self::TupleVec(a), Self::TupleVec(b)) => a == b,
            (Self::Int(_) | Self::Float(_) | Self::Bool(_), _) => self.same_scalar(other),
            _ => false,
        }
    }
}

/// Compare float sequences by bits, so two values written the same way match
/// and neither NaN nor a signed zero makes them differ by accident.
fn same_floats(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Concatenate tensors along the first dimension; the other dimensions must agree.
fn concat_tensors<'a, T: Clone + 'a>(
    parts: &[&'a ModelSpecificValue],
    view: impl Fn(&'a ModelSpecificValue) -> Option<(&'a [T], &'a [usize])>,
) -> AnyhowResult<(Vec<T>, Vec<usize>)> {
    let mut data = Vec::new();
    let mut shape: Option<Vec<usize>> = None;
    for part in parts {
        let (part_data, part_shape) =
            view(part).context("model-specific value kinds differ between batch parts")?;
        let (&first_dim, rest) = part_shape
            .split_first()
            .context("cannot join scalar tensors along an item dimension")?;
        match &mut shape {
            None => shape = Some(part_shape.to_vec()),
            Some(shape) => {
                anyhow::ensure!(
                    shape[1..] == *rest,
                    "model-specific tensor shapes differ beyond the item dimension"
                );
                shape[0] += first_dim;
            }
        }
        data.extend_from_slice(part_data);
    }
    Ok((data, shape.context("cannot join zero tensors")?))
}

fn concat_vecs<'a, T: Clone + 'a>(
    parts: &[&'a ModelSpecificValue],
    view: impl Fn(&'a ModelSpecificValue) -> Option<&'a [T]>,
) -> AnyhowResult<Vec<T>> {
    let mut joined = Vec::new();
    for part in parts {
        joined.extend_from_slice(
            view(part).context("model-specific value kinds differ between batch parts")?,
        );
    }
    Ok(joined)
}

/// The rows of a value along its first dimension: the range of its data they
/// hold and the shape they make.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FirstDimSpan {
    /// The positions of the rows in the value's flat data.
    pub elements: Range<usize>,
    /// The shape of the rows: the value's own, with the first dimension cut
    /// to the rows asked.
    pub shape: Vec<usize>,
}

fn slice_tensor_first_dim<T: Clone>(
    data: &[T],
    shape: &[usize],
    start: usize,
    len: usize,
) -> AnyhowResult<(Vec<T>, Vec<usize>)> {
    let span = tensor_first_dim_span(data.len(), shape, start, len)?;
    Ok((data[span.elements].to_vec(), span.shape))
}

fn tensor_first_dim_span(
    total: usize,
    shape: &[usize],
    start: usize,
    len: usize,
) -> AnyhowResult<FirstDimSpan> {
    let first_dim = *shape
        .first()
        .ok_or_else(|| anyhow::anyhow!("cannot slice scalar tensor"))?;
    let end = start
        .checked_add(len)
        .ok_or_else(|| anyhow::anyhow!("tensor slice range overflow"))?;
    anyhow::ensure!(
        end <= first_dim,
        "tensor first-dimension slice {start}..{end} exceeds {first_dim}"
    );
    let row_width = shape[1..]
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
        .ok_or_else(|| anyhow::anyhow!("tensor row width overflow"))?;
    let data_start = start
        .checked_mul(row_width)
        .ok_or_else(|| anyhow::anyhow!("tensor data start overflow"))?;
    let data_len = len
        .checked_mul(row_width)
        .ok_or_else(|| anyhow::anyhow!("tensor data length overflow"))?;
    let data_end = data_start
        .checked_add(data_len)
        .ok_or_else(|| anyhow::anyhow!("tensor data end overflow"))?;
    anyhow::ensure!(
        data_end <= total,
        "tensor slice data range {data_start}..{data_end} exceeds {total}"
    );
    let mut new_shape = shape.to_vec();
    new_shape[0] = len;
    Ok(FirstDimSpan {
        elements: data_start..data_end,
        shape: new_shape,
    })
}

fn slice_1d<T>(values: &[T], start: usize, len: usize) -> AnyhowResult<&[T]> {
    Ok(&values[range_1d(values.len(), start, len)?])
}

fn span_1d(values_len: usize, start: usize, len: usize) -> AnyhowResult<FirstDimSpan> {
    Ok(FirstDimSpan {
        elements: range_1d(values_len, start, len)?,
        shape: vec![len],
    })
}

fn range_1d(values_len: usize, start: usize, len: usize) -> AnyhowResult<Range<usize>> {
    let end = start
        .checked_add(len)
        .ok_or_else(|| anyhow::anyhow!("slice range overflow"))?;
    anyhow::ensure!(
        end <= values_len,
        "slice range {start}..{end} exceeds {values_len}"
    );
    Ok(start..end)
}

/// Preprocessed encoder inputs ready for model consumption.
#[derive(Debug, Clone)]
pub struct PreprocessedEncoderInputs {
    /// Primary encoder input: normalized floats, or pixel bytes with their
    /// normalization (see [`EncoderInput`]).
    pub encoder_input: EncoderInput,

    /// Number of encoder feature tokens per media item in the batch.
    pub feature_token_counts: Vec<usize>,

    /// Modality-specific item size metadata before preprocessing.
    ///
    /// The exact tuple order follows each processor/model contract. Auxiliary
    /// shape tensors that need a fixed order should be emitted in
    /// `model_specific`.
    pub item_sizes: Vec<(u32, u32)>,

    /// Model-specific auxiliary outputs.
    pub model_specific: HashMap<String, ModelSpecificValue>,
}

impl PreprocessedEncoderInputs {
    /// Create encoder inputs backed by a tensor of any dimensionality.
    pub fn new(
        encoder_input: impl Into<EncoderInput>,
        feature_token_counts: Vec<usize>,
        item_sizes: Vec<(u32, u32)>,
    ) -> Self {
        Self {
            encoder_input: encoder_input.into(),
            feature_token_counts,
            item_sizes,
            model_specific: HashMap::new(),
        }
    }

    /// Add a model-specific value.
    pub fn with_extra(mut self, key: impl Into<String>, value: ModelSpecificValue) -> Self {
        self.model_specific.insert(key.into(), value);
        self
    }

    /// Get the number of media items represented by this preprocessed batch.
    pub fn batch_size(&self) -> usize {
        self.item_sizes.len()
    }

    /// Get total number of encoder feature tokens across all media items.
    pub fn total_feature_tokens(&self) -> usize {
        self.feature_token_counts.iter().sum()
    }

    /// Get the primary encoder input as a flat f32 slice without copying if possible.
    pub fn encoder_input_flat(&self) -> Cow<'_, [f32]> {
        self.encoder_input.flat_f32()
    }

    /// Get the shape of the primary encoder input as a vector.
    pub fn encoder_input_shape(&self) -> Vec<usize> {
        self.encoder_input.shape().to_vec()
    }

    /// Join batches processed one item at a time into the batch a processor
    /// would have produced from all items at once.
    ///
    /// The encoder input always stacks along its first dimension. For the other
    /// values `layouts` decides: a value the model reads per item is stacked
    /// the same way, and a value with no layout is one the backend shares
    /// across the whole batch, so it is kept once and every part has to agree
    /// on it. Stacking a shared value instead would hand the joined sequence to
    /// each item.
    pub fn concat(parts: Vec<Self>, layouts: &HashMap<String, FieldLayout>) -> AnyhowResult<Self> {
        anyhow::ensure!(!parts.is_empty(), "cannot join zero batches");
        if parts.len() == 1 {
            return parts.into_iter().next().context("cannot join zero batches");
        }
        Self::concat_refs(&parts.iter().collect::<Vec<_>>(), layouts)
    }

    /// Join shared cache outputs directly into the final batch without cloning
    /// each input first. A single input is cloned once; layouts and validation
    /// are the same as for the owned batch join.
    pub fn concat_refs(
        parts: &[&Self],
        layouts: &HashMap<String, FieldLayout>,
    ) -> AnyhowResult<Self> {
        anyhow::ensure!(!parts.is_empty(), "cannot join zero batches");
        if parts.len() == 1 {
            return Ok(parts[0].clone());
        }
        let inputs = parts
            .iter()
            .map(|part| &part.encoder_input)
            .collect::<Vec<_>>();
        let encoder_input = EncoderInput::concat(&inputs)?;
        let first = parts.first().context("cannot join zero batches")?;
        let keys = first.model_specific.keys().cloned().collect::<Vec<_>>();
        let mut model_specific = HashMap::with_capacity(keys.len());
        for key in keys {
            let values = parts
                .iter()
                .map(|part| {
                    part.model_specific.get(&key).with_context(|| {
                        format!("batch parts disagree on model-specific key {key}")
                    })
                })
                .collect::<AnyhowResult<Vec<_>>>()?;
            let per_item = matches!(
                layouts.get(&key),
                Some(FieldLayout::Batched | FieldLayout::Flat { .. })
            );
            let joined = if per_item {
                ModelSpecificValue::concat_first_dim(&values)
                    .with_context(|| format!("failed to join model-specific value {key}"))?
            } else {
                let first = values
                    .first()
                    .copied()
                    .context("cannot join zero batch parts")?;
                anyhow::ensure!(
                    values.iter().all(|value| value.same_value(first)),
                    "model-specific value {key} is shared across the batch but the parts disagree on it"
                );
                first.clone()
            };
            debug_assert!(
                !per_item
                    || !matches!(
                        joined,
                        ModelSpecificValue::Int(_)
                            | ModelSpecificValue::Float(_)
                            | ModelSpecificValue::Bool(_)
                    ),
                "a per-item layout was declared for scalar value {key}"
            );
            model_specific.insert(key, joined);
        }
        anyhow::ensure!(
            parts
                .iter()
                .all(|part| part.model_specific.len() == model_specific.len()),
            "batch parts disagree on model-specific keys"
        );

        let mut feature_token_counts = Vec::new();
        let mut item_sizes = Vec::new();
        for part in parts {
            feature_token_counts.extend_from_slice(&part.feature_token_counts);
            item_sizes.extend_from_slice(&part.item_sizes);
        }
        Ok(Self {
            encoder_input,
            feature_token_counts,
            item_sizes,
            model_specific,
        })
    }

    /// Extract batched tensor keys from explicit field layout declarations.
    pub fn batched_keys(layouts: &HashMap<String, FieldLayout>) -> Vec<String> {
        layouts
            .iter()
            .filter(|(_, layout)| matches!(layout, FieldLayout::Batched))
            .map(|(key, _)| key.clone())
            .collect()
    }

    /// Extract flat-slicing tensor keys from explicit field layout declarations.
    ///
    /// Returns a map of tensor name to sizes tensor name.
    pub fn flat_keys(layouts: &HashMap<String, FieldLayout>) -> HashMap<String, String> {
        layouts
            .iter()
            .filter_map(|(key, layout)| match layout {
                FieldLayout::Flat { sizes_key } => Some((key.clone(), sizes_key.clone())),
                FieldLayout::Batched => None,
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use ndarray::Array4;

    use super::*;

    /// Floats on the `bfloat16` wire take the word `f32_to_bf16_bits` gives
    /// each one alone, from whichever clone the dispatch selects: every
    /// exponent of both signs with the mantissas around the rounding point
    /// (ties to even either way, a carry into the exponent, the infinities
    /// and NaN bit patterns), then pseudo-random bit patterns, written at
    /// every length from 0 to twice `BF16_WORDS_OUT_OF_LINE` and eight more
    /// at starts 61 apart across the whole list (61 is odd, so every offset
    /// in a vector step comes up), so the inline loop and every remainder of
    /// the out-of-line function write negative values, high exponents,
    /// infinities, NaN bit patterns and random patterns too. The test holds
    /// the bytes, not which form wrote them: both forms give
    /// `f32_to_bf16_bits` of each value. That function does not keep every
    /// NaN a NaN (some payloads round to an infinity or a zero); the words
    /// here are its words, as on the inline loop.
    #[test]
    fn floats_on_the_bfloat16_wire_take_the_word_of_each_value_alone() {
        let mut values = Vec::new();
        for sign in [0_u32, 1 << 31] {
            for exponent in 0_u32..=255 {
                for mantissa in [
                    0, 1, 0x7fff, 0x8000, 0x8001, 0xffff, 0x1_0000, 0x1_7fff, 0x1_8000, 0x1_8001,
                    0x40_0000, 0x7f_7fff, 0x7f_8000, 0x7f_ffff,
                ] {
                    values.push(f32::from_bits(sign | exponent << 23 | mantissa));
                }
            }
        }
        let mut state = 0x9e37_79b9_u32;
        values.extend((0..20_000).map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            f32::from_bits(state)
        }));
        let expected: Vec<u8> = values
            .iter()
            .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
            .collect();
        let mut wire = vec![0_u8; 2 * values.len()];
        write_floats(&mut wire, &values, EncoderDtype::BFloat16);
        assert_eq!(wire, expected, "the whole run");
        const {
            assert!(
                BF16_WORDS_OUT_OF_LINE > 0,
                "the lengths below reach the inline loop too"
            );
        };
        for start in (0..values.len() - (2 * BF16_WORDS_OUT_OF_LINE + 8)).step_by(61) {
            for len in 0..=2 * BF16_WORDS_OUT_OF_LINE + 8 {
                let src = &values[start..start + len];
                let mut wire = vec![0_u8; 2 * len];
                write_floats(&mut wire, src, EncoderDtype::BFloat16);
                assert_eq!(
                    wire,
                    expected[2 * start..2 * (start + len)],
                    "{start}+{len}"
                );
            }
        }
    }

    /// Pin `write_floats` on `Float16` against `f32_to_f16_bits` across zeros, subnormals,
    /// ties-to-even, overflows, infinities, NaN payloads, seeded floats, and every chunk length.
    #[test]
    fn floats_on_the_float16_wire_take_the_word_of_each_value_alone() {
        let mut values = Vec::new();
        for sign in [0_u32, 1 << 31] {
            // Zeros, subnormal boundaries (2^-25, 2^-24, 3*2^-25), max half, overflow, infs, NaNs.
            for bits in [
                0x0000_0000_u32,
                0x32ff_ffff,
                0x3300_0000,
                0x3300_0001,
                0x3340_0000,
                0x3380_0000,
                0x33c0_0000,
                0x387f_efff,
                0x387f_f000,
                0x3880_0000,
                0x477f_e000,
                0x477f_efff,
                0x477f_f000,
                0x4780_0000,
                0x7f80_0000,
                0x7f80_0001,
                0x7f80_2000,
                0x7fbf_ffff,
                0x7fc0_0000,
                0x7fc0_2000,
                0x7fff_ffff,
            ] {
                values.push(f32::from_bits(sign | bits));
            }
            for exponent in 0_u32..=255 {
                for mantissa in [
                    0_u32, 1, 0x0fff, 0x1000, 0x1001, 0x1fff, 0x2000, 0x2fff, 0x3000, 0x3001,
                    0x40_0000, 0x7f_dfff, 0x7f_e000, 0x7f_ffff,
                ] {
                    values.push(f32::from_bits(sign | exponent << 23 | mantissa));
                }
            }
        }
        let mut state = 0x9e37_79b9_u32;
        values.extend((0..20_000).map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            f32::from_bits(state)
        }));
        let expected: Vec<u8> = values
            .iter()
            .flat_map(|&v| f32_to_f16_bits(v).to_le_bytes())
            .collect();
        let mut wire = vec![0xA5_u8; 2 * values.len()];
        write_floats(&mut wire, &values, EncoderDtype::Float16);
        assert_eq!(wire, expected, "the whole run");
        const {
            assert!(
                F16_WORDS_DISPATCH_MIN >= 8,
                "runs below 8 skip F16C dispatch and take write_f16_floats' scalar loop"
            );
        };
        let max_len = 2 * F16_WORDS_DISPATCH_MIN + 25;
        for start in (0..values.len() - max_len).step_by(61) {
            for len in 0..=max_len {
                let src = &values[start..start + len];
                let mut wire = vec![0xA5_u8; 2 * len];
                write_floats(&mut wire, src, EncoderDtype::Float16);
                assert_eq!(
                    wire,
                    expected[2 * start..2 * (start + len)],
                    "{start}+{len}"
                );
            }
        }
        // Distinct values at every position across chunk and tail boundaries into
        // dirty `0xA5` destinations, pinning both `write_f16_words`'s returned
        // count and the exact scalar tail length.
        let distinct: Vec<f32> = (0..40usize)
            .map(|i| (i as f32) * 0.375 - 6.125 + (i as f32) * 0.001953125)
            .collect();
        let distinct_want: Vec<u8> = distinct
            .iter()
            .flat_map(|&v| f32_to_f16_bits(v).to_le_bytes())
            .collect();
        let has_f16c = f16c_kernel_runs();
        for len in [7usize, 8, 9, 15, 16, 17, 24, 31, 32, 33] {
            let src = &distinct[..len];
            let mut raw = vec![0xA5_u8; 2 * len];
            let done = write_f16_words(&mut raw, src);
            let want_done = if has_f16c { (len / 8) * 8 } else { 0 };
            assert_eq!(done, want_done, "write_f16_words count at len={len}");
            assert_eq!(
                &raw[..done * 2],
                &distinct_want[..done * 2],
                "write_f16_words prefix bytes at len={len}"
            );
            assert!(
                raw[done * 2..].iter().all(|&b| b == 0xA5),
                "write_f16_words must not touch tail past done={done} at len={len}"
            );

            let tail_before = F16_SCALAR_TAIL_VALUES.with(std::cell::Cell::get);
            let mut wire = vec![0xA5_u8; 2 * len];
            write_floats(&mut wire, src, EncoderDtype::Float16);
            let tail_used = F16_SCALAR_TAIL_VALUES.with(std::cell::Cell::get) - tail_before;
            assert_eq!(
                wire,
                distinct_want[..2 * len],
                "write_floats distinct len={len}"
            );
            let want_tail = if has_f16c && len >= 8 { len % 8 } else { len };
            assert_eq!(tail_used, want_tail, "scalar tail count at len={len}");
        }
        // Zero-row and zero-column tensors stay empty into a dirty destination.
        for shape in [vec![1, 3, 0, 16], vec![1, 3, 16, 0], vec![0, 3, 16, 16]] {
            let input = EncoderInput::F32(ArrayD::zeros(IxDyn(&shape)));
            assert!(input.write_as(EncoderDtype::Float16).is_empty());
        }
        #[cfg(all(
            target_arch = "x86_64",
            not(all(target_feature = "avx2", target_feature = "f16c"))
        ))]
        if has_f16c {
            for (len, want_calls) in [(7usize, 0usize), (8, 1), (9, 1)] {
                let before = F16C_CALLS.with(std::cell::Cell::get);
                let mut buf = vec![0xA5_u8; 2 * len];
                write_floats(&mut buf, &distinct[..len], EncoderDtype::Float16);
                assert_eq!(
                    F16C_CALLS.with(std::cell::Cell::get) - before,
                    want_calls,
                    "F16C dispatch cutoff at len={len}"
                );
            }
        }
    }

    /// Padded and short destinations write every counted value and leave bytes past them untouched.
    #[test]
    fn a_padded_or_short_destination_takes_the_words_that_fit_and_nothing_past_them() {
        let src: Vec<f32> = (0..33usize)
            .map(|i| (i as f32) * 0.625 - 7.5 + (i as f32) * 0.00390625)
            .collect();
        let want: Vec<u8> = src
            .iter()
            .flat_map(|&v| f32_to_f16_bits(v).to_le_bytes())
            .collect();
        let has_f16c = f16c_kernel_runs();
        // Padded `dst`: 24 values into 64 bytes (and other padded lengths) must write the 8-wide
        // tail as well as 16-wide chunks and leave every padding byte untouched.
        for (src_len, dst_len) in [
            (8usize, 32usize),
            (16, 48),
            (24, 50),
            (24, 64),
            (25, 64),
            (33, 96),
        ] {
            let case = format!("padded src={src_len} dst={dst_len}");
            let mut dst = vec![0xA5_u8; dst_len];
            let done = write_f16_words(&mut dst, &src[..src_len]);
            let want_done = if has_f16c { (src_len / 8) * 8 } else { 0 };
            assert_eq!(done, want_done, "{case}: write_f16_words count");
            assert_eq!(
                &dst[..done * 2],
                &want[..done * 2],
                "{case}: write_f16_words bytes up to done"
            );
            assert!(
                dst[done * 2..].iter().all(|&b| b == 0xA5),
                "{case}: write_f16_words untouched past done"
            );

            let mut full = vec![0xA5_u8; dst_len];
            write_f16_floats(&mut full, &src[..src_len]);
            assert_eq!(
                &full[..src_len * 2],
                &want[..src_len * 2],
                "{case}: write_f16_floats bytes up to src_len"
            );
            assert!(
                full[src_len * 2..].iter().all(|&b| b == 0xA5),
                "{case}: write_f16_floats untouched past src_len"
            );
        }
        // Short `dst`: never over-report written count or panic; bytes past `done * 2` stay 0xA5.
        for dst_len in [0usize, 1, 14, 15, 16, 17, 20, 31, 32, 33, 47] {
            let src_len = 24usize;
            let usable = src_len.min(dst_len / 2);
            let case = format!("short src={src_len} dst={dst_len}");
            let mut dst = vec![0xA5_u8; dst_len];
            let done = write_f16_words(&mut dst, &src[..src_len]);
            let want_done = if has_f16c { (usable / 8) * 8 } else { 0 };
            assert_eq!(done, want_done, "{case}: write_f16_words count");
            assert!(done * 2 <= dst_len, "{case}: done within dst_len");
            assert_eq!(
                &dst[..done * 2],
                &want[..done * 2],
                "{case}: write_f16_words bytes up to done"
            );
            assert!(
                dst[done * 2..].iter().all(|&b| b == 0xA5),
                "{case}: write_f16_words untouched past done"
            );

            let mut full = vec![0xA5_u8; dst_len];
            write_f16_floats(&mut full, &src[..src_len]);
            assert_eq!(
                &full[..usable * 2],
                &want[..usable * 2],
                "{case}: write_f16_floats bytes up to usable"
            );
            assert!(
                full[usable * 2..].iter().all(|&b| b == 0xA5),
                "{case}: write_f16_floats untouched past usable"
            );
        }
    }

    /// A span names the rows a slice copies, with the shape and the error a
    /// slice has, and none for a value with no first dimension.
    #[test]
    fn a_span_names_the_rows_a_slice_copies() {
        let values = [
            ModelSpecificValue::Tensor {
                data: (0..12).map(|v| v as f32).collect(),
                shape: vec![3, 2, 2],
            },
            ModelSpecificValue::IntTensor {
                data: (0..6).collect(),
                shape: vec![3, 2],
            },
            ModelSpecificValue::UintTensor {
                data: (0..3).collect(),
                shape: vec![3],
            },
            ModelSpecificValue::IntVec(vec![4, 5, 6]),
            ModelSpecificValue::UintVec(vec![4, 5, 6]),
            ModelSpecificValue::FloatVec(vec![4.0, 5.0, 6.0]),
            ModelSpecificValue::TupleVec(vec![(1, 2), (3, 4), (5, 6)]),
        ];
        for value in &values {
            for (start, len) in [(0, 1), (1, 2), (2, 1), (3, 0)] {
                let span = value.first_dim_span(start, len).unwrap().unwrap();
                let sliced = value.slice_first_dim(start, len).unwrap();
                let rows = match (value, &sliced) {
                    (
                        ModelSpecificValue::Tensor { data, .. },
                        ModelSpecificValue::Tensor { data: cut, shape },
                    ) => (data[span.elements.clone()] == cut[..], shape),
                    (
                        ModelSpecificValue::IntTensor { data, .. },
                        ModelSpecificValue::IntTensor { data: cut, shape },
                    ) => (data[span.elements.clone()] == cut[..], shape),
                    (
                        ModelSpecificValue::UintTensor { data, .. },
                        ModelSpecificValue::UintTensor { data: cut, shape },
                    ) => (data[span.elements.clone()] == cut[..], shape),
                    (ModelSpecificValue::IntVec(data), ModelSpecificValue::IntVec(cut)) => {
                        (data[span.elements.clone()] == cut[..], &span.shape)
                    }
                    (ModelSpecificValue::UintVec(data), ModelSpecificValue::UintVec(cut)) => {
                        (data[span.elements.clone()] == cut[..], &span.shape)
                    }
                    (ModelSpecificValue::FloatVec(data), ModelSpecificValue::FloatVec(cut)) => {
                        (data[span.elements.clone()] == cut[..], &span.shape)
                    }
                    (ModelSpecificValue::TupleVec(data), ModelSpecificValue::TupleVec(cut)) => {
                        (data[span.elements.clone()] == cut[..], &span.shape)
                    }
                    other => panic!("a slice changed the kind: {other:?}"),
                };
                assert!(rows.0, "{value:?} rows {start}+{len}");
                assert_eq!(rows.1, &span.shape, "{value:?} rows {start}+{len}");
            }
            for (start, len) in [(2, 2), (4, 0), (usize::MAX, 1)] {
                assert_eq!(
                    value.first_dim_span(start, len).unwrap_err().to_string(),
                    value.slice_first_dim(start, len).unwrap_err().to_string(),
                    "{value:?} rows {start}+{len}"
                );
            }
        }
        let scalar = ModelSpecificValue::IntTensor {
            data: vec![1],
            shape: vec![],
        };
        assert_eq!(
            scalar.first_dim_span(0, 1).unwrap_err().to_string(),
            "cannot slice scalar tensor"
        );
        assert_eq!(
            ModelSpecificValue::Int(3).first_dim_span(0, 1).unwrap(),
            None
        );
    }

    /// The parser's table: each wire name and its common spellings parse in
    /// their canonical, upper and mixed case and with surrounding whitespace;
    /// a name outside the table is refused with its trimmed spelling.
    #[test]
    fn an_encoder_dtype_parses_from_each_of_its_spellings_in_any_case() {
        let spellings = [
            ("float32", EncoderDtype::Float32),
            ("fp32", EncoderDtype::Float32),
            ("f32", EncoderDtype::Float32),
            ("bfloat16", EncoderDtype::BFloat16),
            ("bf16", EncoderDtype::BFloat16),
            ("float16", EncoderDtype::Float16),
            ("fp16", EncoderDtype::Float16),
            ("f16", EncoderDtype::Float16),
            ("half", EncoderDtype::Float16),
            ("uint8", EncoderDtype::Uint8),
            ("u8", EncoderDtype::Uint8),
        ];
        for (spelling, dtype) in spellings {
            let upper = spelling.to_ascii_uppercase();
            let mixed: String = spelling
                .chars()
                .enumerate()
                .map(|(i, c)| {
                    if i % 2 == 0 {
                        c.to_ascii_uppercase()
                    } else {
                        c
                    }
                })
                .collect();
            let padded = format!(" \t{spelling}\n");
            for form in [spelling, upper.as_str(), mixed.as_str(), padded.as_str()] {
                assert_eq!(form.parse::<EncoderDtype>(), Ok(dtype), "{form:?}");
            }
        }
        assert_eq!(
            " float64 ".parse::<EncoderDtype>(),
            Err("unsupported encoder input dtype \"float64\"".to_string())
        );
    }

    /// A float tensor written out as wire bytes returns its storage to the
    /// thread's scratch pool: the next float take of that size on the thread
    /// is the same allocation, and the bytes written are the view's.
    #[test]
    fn a_float_tensor_written_out_returns_its_storage_to_the_scratch_pool() {
        let len = 3 * 4 * 4;
        let mut storage = scratch::take_f32(len);
        for (i, value) in storage.iter_mut().enumerate() {
            *value = i as f32 / 8.0 - 2.0;
        }
        let ptr = storage.as_ptr();
        let input = EncoderInput::F32(
            ArrayD::from_shape_vec(IxDyn(&[1, 3, 4, 4]), storage).expect("shape matches"),
        );
        let expected = input.view().write_as(EncoderDtype::BFloat16);
        let bytes = input
            .into_bytes_as(EncoderDtype::BFloat16)
            .expect("floats narrow to bfloat16");
        assert_eq!(bytes, expected);
        let again = scratch::take_f32(len);
        assert_eq!(
            again.as_ptr(),
            ptr,
            "the written-out tensor's storage is the thread's next take"
        );
    }

    #[test]
    fn encoder_input_accessors_are_modality_neutral() {
        let inputs = PreprocessedEncoderInputs::new(
            Array4::<f32>::zeros((2, 3, 4, 5)),
            vec![6, 7],
            vec![(4, 5), (8, 9)],
        );

        assert_eq!(inputs.batch_size(), 2);
        assert_eq!(inputs.total_feature_tokens(), 13);
        assert_eq!(inputs.encoder_input_shape(), vec![2, 3, 4, 5]);
    }

    #[test]
    fn encoder_inputs_accept_model_specific_values() {
        let inputs = PreprocessedEncoderInputs::new(
            Array4::<f32>::zeros((1, 3, 224, 224)),
            vec![196],
            vec![(224, 224)],
        )
        .with_extra(
            "image_grid_thw",
            ModelSpecificValue::UintTensor {
                data: vec![1, 16, 16],
                shape: vec![3],
            },
        )
        .with_extra("aspect_ratio_id", ModelSpecificValue::Int(0));

        assert!(inputs.model_specific.contains_key("image_grid_thw"));
        assert!(inputs.model_specific.contains_key("aspect_ratio_id"));
    }

    #[test]
    fn model_specific_value_tensor_constructors_set_shapes() {
        assert!(matches!(
            ModelSpecificValue::int_1d(vec![1, 2, 3]),
            ModelSpecificValue::IntTensor { data, shape }
                if data == vec![1, 2, 3] && shape == vec![3]
        ));
        assert!(matches!(
            ModelSpecificValue::int_2d(vec![1, 2, 3, 4], 2, 2),
            ModelSpecificValue::IntTensor { data, shape }
                if data == vec![1, 2, 3, 4] && shape == vec![2, 2]
        ));
    }

    #[test]
    fn encoder_input_flat_preserves_values() {
        let encoder_input = Array4::from_shape_vec((1, 1, 2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let inputs = PreprocessedEncoderInputs::new(encoder_input, vec![4], vec![(2, 2)]);

        assert_eq!(inputs.encoder_input_flat(), vec![1.0, 2.0, 3.0, 4.0]);
    }

    fn clip(patches: usize, grid_t: i64, fps_seconds: f32) -> PreprocessedEncoderInputs {
        PreprocessedEncoderInputs::new(
            ndarray::Array2::<f32>::from_elem((patches, 3), patches as f32),
            vec![patches / 4],
            vec![(64, 64)],
        )
        .with_extra(
            "video_grid_thw",
            ModelSpecificValue::int_2d(vec![grid_t, 4, 4], 1, 3),
        )
        .with_extra(
            "patches_per_video",
            ModelSpecificValue::int_1d(vec![patches as i64]),
        )
        .with_extra(
            "video_second_per_grid",
            ModelSpecificValue::Tensor {
                data: vec![fps_seconds],
                shape: vec![1],
            },
        )
        .with_extra("temporal_patch_size", ModelSpecificValue::Int(2))
    }

    fn video_layouts() -> HashMap<String, FieldLayout> {
        HashMap::from([
            ("video_grid_thw".to_string(), FieldLayout::Batched),
            ("patches_per_video".to_string(), FieldLayout::Batched),
            ("video_second_per_grid".to_string(), FieldLayout::Batched),
        ])
    }

    #[test]
    fn concat_stacks_clips_the_way_one_batch_would_be_laid_out() {
        let layouts = video_layouts();

        let joined =
            PreprocessedEncoderInputs::concat(vec![clip(16, 1, 1.0), clip(32, 2, 0.5)], &layouts)
                .unwrap();

        assert_eq!(joined.encoder_input_shape(), vec![48, 3]);
        // Rows of the first clip come first, then the second clip's.
        assert_eq!(joined.encoder_input_flat()[16 * 3 - 1], 16.0);
        assert_eq!(joined.encoder_input_flat()[16 * 3], 32.0);
        assert_eq!(joined.feature_token_counts, vec![4, 8]);
        assert_eq!(joined.item_sizes, vec![(64, 64), (64, 64)]);
        assert!(matches!(
            &joined.model_specific["video_grid_thw"],
            ModelSpecificValue::IntTensor { data, shape }
                if data == &vec![1, 4, 4, 2, 4, 4] && shape == &vec![2, 3]
        ));
        assert!(matches!(
            &joined.model_specific["patches_per_video"],
            ModelSpecificValue::IntTensor { data, shape } if data == &vec![16, 32] && shape == &vec![2]
        ));
        assert!(matches!(
            &joined.model_specific["video_second_per_grid"],
            ModelSpecificValue::Tensor { data, shape } if data == &vec![1.0, 0.5] && shape == &vec![2]
        ));
        assert!(matches!(
            joined.model_specific["temporal_patch_size"],
            ModelSpecificValue::Int(2)
        ));
    }

    /// A value the backend shares across the batch must not be stacked: the
    /// whole joined sequence would then stand for every item. Parts that
    /// disagree on such a value cannot be joined at all.
    #[test]
    fn a_value_without_a_layout_is_kept_once_and_must_agree() {
        let mut layouts = video_layouts();
        layouts.remove("video_second_per_grid");

        let same =
            PreprocessedEncoderInputs::concat(vec![clip(16, 1, 0.5), clip(32, 2, 0.5)], &layouts)
                .unwrap();
        assert!(matches!(
            &same.model_specific["video_second_per_grid"],
            ModelSpecificValue::Tensor { data, shape } if data == &vec![0.5] && shape == &vec![1]
        ));

        assert!(PreprocessedEncoderInputs::concat(
            vec![clip(16, 1, 1.0), clip(32, 2, 0.5)],
            &layouts
        )
        .is_err());
    }

    /// Repeated borrowed cache entries retain request order and independent output storage.
    #[test]
    fn borrowed_concat_preserves_repeated_entries_and_input_storage() {
        let first = clip(16, 1, 1.0);
        let second = clip(32, 2, 0.5);
        let joined =
            PreprocessedEncoderInputs::concat_refs(&[&second, &first, &second], &video_layouts())
                .unwrap();
        assert_eq!(joined.encoder_input_shape(), vec![80, 3]);
        assert_eq!(joined.feature_token_counts, vec![8, 4, 8]);
        let values = joined.encoder_input_flat();
        assert!(values[..32 * 3].iter().all(|&v| v == 32.0));
        assert!(values[32 * 3..48 * 3].iter().all(|&v| v == 16.0));
        assert!(values[48 * 3..].iter().all(|&v| v == 32.0));
        assert!(matches!(
            &joined.model_specific["video_grid_thw"],
            ModelSpecificValue::IntTensor { data, shape }
                if data == &vec![2, 4, 4, 1, 4, 4, 2, 4, 4] && shape == &vec![3, 3]
        ));
        let mut single =
            PreprocessedEncoderInputs::concat_refs(&[&first], &HashMap::new()).unwrap();
        if let EncoderInput::F32(array) = &mut single.encoder_input {
            array.fill(0.0);
        }
        assert!(first.encoder_input_flat().iter().all(|&v| v == 16.0));
        assert!(PreprocessedEncoderInputs::concat_refs(&[], &HashMap::new()).is_err());
    }

    /// A tensor's values in row-major order as little-endian bytes, by no
    /// writer of the crate.
    fn row_major_le(tensor: &ArrayD<f32>) -> Vec<u8> {
        tensor
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    fn float_tensor(shape: (usize, usize, usize, usize)) -> Array4<f32> {
        Array4::from_shape_fn(shape, |(n, c, y, x)| {
            (n * 1000 + c * 100 + y * 10 + x) as f32 * 0.25 - 7.0
        })
    }

    /// A float tensor in row-major order asked as `float32` leaves as the
    /// wire on a little-endian target: the wire and its payload begin at the
    /// tensor's first value, a tensor that begins inside its storage
    /// included. On every target they hold the bytes a write copies out.
    #[test]
    fn a_row_major_float_tensor_leaves_as_its_float32_wire() {
        // The tensor's storage is the wire only where its bytes are the wire's.
        let own_wire = cfg!(target_endian = "little");
        let whole = float_tensor((3, 2, 4, 5));
        let tail = whole.clone().slice_move(ndarray::s![1.., .., .., ..]);
        for tensor in [whole, tail] {
            let first = tensor.as_ptr().cast::<u8>();
            let input = EncoderInput::from(tensor);
            let expected = row_major_le(&input.as_f32());
            assert_eq!(input.write_as(EncoderDtype::Float32), expected);
            let wire = input.into_wire_bytes_as(EncoderDtype::Float32).unwrap();
            if own_wire {
                assert_eq!(wire.as_ptr(), first);
            }
            assert_eq!(wire.as_slice(), expected);
            let payload = wire.into_payload();
            if own_wire {
                assert_eq!(payload.as_ptr(), first);
            }
            assert_eq!(payload.as_ref(), expected);
        }
    }

    /// What is not its own `float32` wire is written into one, as before: a
    /// tensor whose storage is out of row-major order, and a tensor asked in
    /// a narrower dtype.
    #[test]
    fn a_float_tensor_that_is_not_its_wire_is_written_into_one() {
        let permuted = float_tensor((2, 3, 4, 5)).permuted_axes([0, 2, 3, 1]);
        assert!(!permuted.is_standard_layout());
        let first = permuted.as_ptr().cast::<u8>();
        let input = EncoderInput::from(permuted);
        let expected = row_major_le(&input.as_f32());
        let wire = input.into_wire_bytes_as(EncoderDtype::Float32).unwrap();
        assert_ne!(wire.as_ptr(), first);
        assert_eq!(wire.as_slice(), expected);
        wire.recycle();

        let tensor = float_tensor((2, 3, 4, 5));
        let first = tensor.as_ptr().cast::<u8>();
        let input = EncoderInput::from(tensor);
        let expected = input.write_as(EncoderDtype::BFloat16);
        let wire = input.into_wire_bytes_as(EncoderDtype::BFloat16).unwrap();
        assert_ne!(wire.as_ptr(), first);
        assert_eq!(wire.len(), 2 * 3 * 4 * 5 * 2);
        assert_eq!(wire.as_slice(), expected);
        wire.recycle();
    }

    /// Adjacent wire slices can rejoin their original allocation, including transport.
    #[test]
    fn adjacent_wire_parts_reuse_the_backing_and_preserve_reordering() {
        let dtype = EncoderDtype::BFloat16;
        let norm = PixelNorm {
            scale: 1.0,
            offset: [0.0; 3],
            divisor: [1.0; 3],
            channel_block: 1,
        };
        let mut wire = EncoderInput::wire((0..12).collect(), dtype, vec![3, 2], norm).unwrap();
        assert!(wire.share_wire(12));
        let parts = wire.split_axis0(&[1, 2]).unwrap();
        let ordered = EncoderInput::concat(&[&parts[0], &parts[1]]).unwrap();
        assert_eq!(ordered.shared_allocation(), wire.shared_allocation());
        let payload = ordered.into_wire_bytes_as(dtype).unwrap().into_payload();
        let original = wire.into_wire_bytes_as(dtype).unwrap();
        assert_eq!(payload.as_ptr(), original.as_ptr());
        let reversed = EncoderInput::concat(&[&parts[1], &parts[0]]).unwrap();
        assert!(reversed.shared_allocation().is_none());
        assert_eq!(
            reversed.into_bytes_as(dtype).unwrap(),
            [4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3]
        );
    }

    #[test]
    fn concat_keeps_a_single_clip_untouched_and_rejects_mismatched_parts() {
        let layouts = video_layouts();
        let single = PreprocessedEncoderInputs::concat(vec![clip(16, 1, 1.0)], &layouts).unwrap();
        assert_eq!(single.encoder_input_shape(), vec![16, 3]);

        let mut other_scalar = clip(16, 1, 1.0);
        other_scalar.model_specific.insert(
            "temporal_patch_size".to_string(),
            ModelSpecificValue::Int(3),
        );
        assert!(
            PreprocessedEncoderInputs::concat(vec![clip(16, 1, 1.0), other_scalar], &layouts)
                .is_err()
        );

        let mut extra_key = clip(16, 1, 1.0);
        extra_key
            .model_specific
            .insert("only_here".to_string(), ModelSpecificValue::Bool(true));
        assert!(
            PreprocessedEncoderInputs::concat(vec![clip(16, 1, 1.0), extra_key], &layouts).is_err()
        );

        let mut wrong_width = clip(16, 1, 1.0);
        wrong_width.encoder_input = ndarray::Array2::<f32>::zeros((16, 5)).into();
        assert!(
            PreprocessedEncoderInputs::concat(vec![clip(16, 1, 1.0), wrong_width], &layouts)
                .is_err()
        );
    }

    /// Every pixel byte of every channel, written to each float wire dtype,
    /// equals the per-element arithmetic of the reference processors,
    /// `(byte * scale - offset[c]) / divisor[c]` in `f32`, rounded to the
    /// narrower floats as the scalar conversions round: the table lookups
    /// move those values and nothing else, whatever the channel block.
    #[test]
    fn pixel_bytes_write_the_per_element_normalization_for_every_byte_and_channel() {
        let into_bytes = (1.0_f64 / (1.0 / 255.0)) as f32;
        let norms = [
            // mean 0.5 / std 0.5 with rescale, in byte units
            PixelNorm {
                scale: 1.0,
                offset: [0.5_f64 as f32 * into_bytes; 3],
                divisor: [0.5_f64 as f32 * into_bytes; 3],
                channel_block: 512,
            },
            // the CLIP mean / std with rescale, in byte units
            PixelNorm {
                scale: 1.0,
                offset: [
                    0.481_454_66_f64 as f32 * into_bytes,
                    0.457_827_5_f64 as f32 * into_bytes,
                    0.408_210_73_f64 as f32 * into_bytes,
                ],
                divisor: [
                    0.268_629_54_f64 as f32 * into_bytes,
                    0.261_302_58_f64 as f32 * into_bytes,
                    0.275_777_11_f64 as f32 * into_bytes,
                ],
                channel_block: 392,
            },
            // rescale only
            PixelNorm {
                scale: (1.0_f64 / 255.0) as f32,
                offset: [0.0; 3],
                divisor: [1.0; 3],
                channel_block: 17,
            },
            // normalize only, blocks shorter than a vector
            PixelNorm {
                scale: 1.0,
                offset: [0.5, 0.4, 0.3],
                divisor: [0.25, 0.2, 0.3],
                channel_block: 7,
            },
        ];
        for norm in norms {
            let block = norm.channel_block;
            // 256 rows of three channel blocks: row r holds the byte
            // (r + 85 c) % 256 in channel c, so each channel sees every byte.
            let bytes: Vec<u8> = (0..256)
                .flat_map(|r| {
                    (0..3).flat_map(move |c| std::iter::repeat_n(((r + 85 * c) % 256) as u8, block))
                })
                .collect();
            let patches = ndarray::Array2::from_shape_vec((256, 3 * block), bytes.clone())
                .unwrap()
                .into_dyn();
            let input = EncoderInput::bytes(patches, norm);
            let value = |i: usize, v: u8| {
                let c = (i / block) % 3;
                (f32::from(v) * norm.scale - norm.offset[c]) / norm.divisor[c]
            };
            let f32_bytes: Vec<u8> = bytes
                .iter()
                .enumerate()
                .flat_map(|(i, &v)| value(i, v).to_le_bytes())
                .collect();
            assert_eq!(
                input.write_as(EncoderDtype::Float32),
                f32_bytes,
                "f32, block {block}"
            );
            let bf16_bytes: Vec<u8> = bytes
                .iter()
                .enumerate()
                .flat_map(|(i, &v)| f32_to_bf16_bits(value(i, v)).to_le_bytes())
                .collect();
            assert_eq!(
                input.write_as(EncoderDtype::BFloat16),
                bf16_bytes,
                "bf16, block {block}"
            );
            let f16_bytes: Vec<u8> = bytes
                .iter()
                .enumerate()
                .flat_map(|(i, &v)| f32_to_f16_bits(value(i, v)).to_le_bytes())
                .collect();
            assert_eq!(
                input.write_as(EncoderDtype::Float16),
                f16_bytes,
                "f16, block {block}"
            );
            assert_eq!(
                input.write_as(EncoderDtype::Uint8),
                bytes,
                "u8, block {block}"
            );
        }
    }

    /// Every `float16` bit pattern decodes to its IEEE value: subnormals as
    /// `mantissa * 2^-24`, normals as `(1024 + mantissa) * 2^(exponent - 25)`,
    /// the top exponent as infinities and NaNs.
    #[test]
    fn every_half_float_pattern_decodes_exactly() {
        for bits in 0..=u16::MAX {
            let got = f16_bits_to_f32(bits);
            let sign = if bits >> 15 == 1 { -1.0f64 } else { 1.0 };
            let exp = i32::from((bits >> 10) & 0x1f);
            let mant = f64::from(bits & 0x3ff);
            match exp {
                0 => assert_eq!(got, (sign * mant * 2f64.powi(-24)) as f32, "{bits:#06x}"),
                0x1f if mant == 0.0 => {
                    assert!(
                        got.is_infinite() && (got < 0.0) == (sign < 0.0),
                        "{bits:#06x}"
                    );
                }
                0x1f => assert!(got.is_nan(), "{bits:#06x}"),
                _ => assert_eq!(
                    got,
                    (sign * (1024.0 + mant) * 2f64.powi(exp - 25)) as f32,
                    "{bits:#06x}"
                ),
            }
        }
    }

    /// Splitting and rejoining byte tensors preserves order and repeats.
    #[test]
    fn byte_batch_slices_join_in_the_requested_order() {
        let norm = PixelNorm {
            scale: 1.0,
            offset: [0.0; 3],
            divisor: [1.0; 3],
            channel_block: 1,
        };
        let row_bytes = 1 << 17;
        let mut bytes = vec![1; row_bytes];
        bytes.extend(vec![2; row_bytes * 2]);
        bytes.extend(vec![3; row_bytes * 3]);
        let wire = EncoderInput::wire(
            bytes.clone(),
            EncoderDtype::BFloat16,
            vec![6, row_bytes / 2],
            norm,
        )
        .unwrap();
        let pixels =
            EncoderInput::bytes(Array::from_shape_vec((6, row_bytes), bytes).unwrap(), norm);
        for (batch, dtype) in [
            (wire, EncoderDtype::BFloat16),
            (pixels, EncoderDtype::Uint8),
        ] {
            assert!(batch.split_axis0(&[1, 3]).is_err());
            assert!(batch.split_axis0(&[1, 3, 3]).is_err());
            let parts = batch.split_axis0(&[1, 2, 3]).unwrap();
            let joined =
                EncoderInput::concat(&[&parts[2], &parts[0], &parts[1], &parts[0]]).unwrap();
            let bytes = joined.into_bytes_as(dtype).unwrap();
            assert!(bytes[..row_bytes * 3].iter().all(|&byte| byte == 3));
            assert!(bytes[row_bytes * 3..row_bytes * 4]
                .iter()
                .all(|&byte| byte == 1));
            assert!(bytes[row_bytes * 4..row_bytes * 6]
                .iter()
                .all(|&byte| byte == 2));
            assert_eq!(&bytes[row_bytes * 6..], &vec![1; row_bytes]);
        }
    }

    /// A wire's bytes are checked against its shape and dtype by the
    /// constructor, and a malformed one built by hand is refused at the
    /// write, not a panic or a silent truncation.
    #[test]
    fn a_wire_is_checked_against_its_shape_and_dtype() {
        let norm = PixelNorm {
            scale: 1.0,
            offset: [0.0; 3],
            divisor: [1.0; 3],
            channel_block: 1,
        };
        assert!(
            EncoderInput::wire(vec![0u8; 12], EncoderDtype::BFloat16, vec![2, 3], norm).is_ok()
        );
        assert!(
            EncoderInput::wire(vec![0u8; 11], EncoderDtype::BFloat16, vec![2, 3], norm).is_err()
        );
        let short = EncoderInput::Wire {
            bytes: vec![0u8; 10],
            dtype: EncoderDtype::BFloat16,
            shape: vec![2, 3],
            norm,
        };
        let mut out = vec![0u8; 12];
        assert!(short
            .view()
            .write_into(EncoderDtype::BFloat16, &mut out)
            .is_err());
        assert!(short.view().try_write_as(EncoderDtype::BFloat16).is_err());
        assert!(short.into_bytes_as(EncoderDtype::BFloat16).is_err());
        let wide =
            EncoderInput::wire(vec![0u8; 24], EncoderDtype::Float32, vec![2, 3], norm).unwrap();
        assert!(wide.view().writable_as(EncoderDtype::BFloat16).is_ok());
        assert!(wide.view().try_write_as(EncoderDtype::Float16).is_ok());
        let half =
            EncoderInput::wire(vec![0u8; 12], EncoderDtype::BFloat16, vec![2, 3], norm).unwrap();
        assert!(half.view().writable_as(EncoderDtype::Float32).is_err());
        assert!(half.view().try_write_as(EncoderDtype::Float32).is_err());
        assert!(half.into_bytes_as(EncoderDtype::Float32).is_err());
    }

    /// A wire input built from a byte input's own write: the same shape and
    /// bytes, its rows sliced and stacked by byte ranges, written as itself
    /// without a conversion, as a narrower float only from `float32`.
    #[test]
    fn a_wire_input_carries_its_bytes_and_slices_by_rows() {
        let norm = PixelNorm {
            scale: 1.0,
            offset: [127.5; 3],
            divisor: [127.5; 3],
            channel_block: 4,
        };
        let bytes: Vec<u8> = (0..3 * 12 * 2).map(|i| (i * 37 % 256) as u8).collect();
        let patches = EncoderInput::bytes(
            ndarray::Array2::from_shape_vec((6, 12), bytes).unwrap(),
            norm,
        );
        for dtype in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float16,
            EncoderDtype::Float32,
        ] {
            let written = patches.write_as(dtype);
            let wire = EncoderInput::Wire {
                bytes: written.clone(),
                dtype,
                shape: vec![6, 12],
                norm,
            };
            assert_eq!(wire.shape(), &[6, 12]);
            assert_eq!(wire.len(), 72);
            assert_eq!(wire.nbytes(), written.len());
            assert_eq!(wire.pixel_norm(), Some(norm));
            assert_eq!(wire.write_as(dtype), written);
            // rows 2..4 of the wire are the bytes of rows 2..4 of the patches
            let rows = wire.slice_axis0(2, 2).unwrap();
            assert_eq!(rows.shape(), &[2, 12]);
            assert_eq!(
                rows.write_as(dtype),
                patches.slice_axis0(2, 2).unwrap().write_as(dtype)
            );
            let stacked = EncoderInput::concat(&[&rows, &wire.slice_axis0(0, 1).unwrap()]).unwrap();
            assert_eq!(stacked.shape(), &[3, 12]);
            assert_eq!(stacked.nbytes(), 3 * 12 * dtype.element_size());
            if dtype == EncoderDtype::Float16 {
                // the wire's own rounded values, decoded exactly
                let rounded: Vec<f32> = patches
                    .as_f32()
                    .iter()
                    .map(|value| f16_bits_to_f32(f32_to_f16_bits(*value)))
                    .collect();
                assert_eq!(wire.as_f32().as_slice().unwrap(), &rounded[..]);
            }
            if dtype == EncoderDtype::Float32 {
                // the normalized values themselves, so the narrower floats derive exactly
                assert_eq!(
                    wire.as_f32().as_slice().unwrap(),
                    patches.as_f32().as_slice().unwrap()
                );
                assert_eq!(
                    wire.write_as(EncoderDtype::BFloat16),
                    patches.write_as(EncoderDtype::BFloat16)
                );
                assert_eq!(
                    wire.write_as(EncoderDtype::Float16),
                    patches.write_as(EncoderDtype::Float16)
                );
            } else {
                // a narrower wire cannot be widened into the reference's float32: nothing is written
                assert!(wire
                    .view()
                    .write_into(EncoderDtype::Float32, &mut vec![0u8; 72 * 4])
                    .is_err());
                assert!(wire.write_as(EncoderDtype::Float32).is_empty());
            }
        }
    }

    #[test]
    fn a_wire_of_one_axis_slices_by_elements() {
        let wire = |bytes: Vec<u8>, dtype, shape: &[usize]| EncoderInput::Wire {
            bytes,
            dtype,
            shape: shape.to_vec(),
            norm: PixelNorm {
                scale: 1.0,
                offset: [0.0, 1.0, 2.0],
                divisor: [1.0; 3],
                channel_block: 1,
            },
        };
        let two = wire(vec![0x80, 0x3f, 0x00, 0x40], EncoderDtype::BFloat16, &[2]);
        let second = two.slice_axis0(1, 1).unwrap();
        assert_eq!(second.shape(), &[1]);
        assert_eq!(second.write_as(EncoderDtype::BFloat16), [0x00, 0x40]);
        // A trailing axis of zero: a row holds no byte.
        let empty = wire(Vec::new(), EncoderDtype::BFloat16, &[2, 0]);
        assert_eq!(empty.slice_axis0(1, 1).unwrap().shape(), &[1, 0]);
        // Refused: bytes that do not match the shape, and one element of a
        // byte wire of one axis, whose channel is its place in the buffer.
        let long = wire(vec![0; 9], EncoderDtype::BFloat16, &[2, 2]);
        assert!(long.slice_axis0(0, 1).is_err());
        let pixels = wire(vec![10; 3], EncoderDtype::Uint8, &[3]);
        assert!(pixels.slice_axis0(1, 1).is_err());
        assert_eq!(pixels.slice_axis0(0, 3).unwrap().shape(), &[3]);
    }
}

#[cfg(test)]
mod buffer_pool_tests {
    use ndarray::Array2;

    use super::*;
    use crate::buffer_pool::{self, BufferPool};

    fn norm() -> PixelNorm {
        PixelNorm {
            scale: 1.0,
            offset: [127.5; 3],
            divisor: [127.5; 3],
            channel_block: 392,
        }
    }

    /// Patches written out in a float dtype return their buffer to the pool;
    /// the written bytes are a pooled buffer of their own.
    #[test]
    fn patches_written_out_in_another_dtype_return_their_buffer() {
        static MINE: BufferPool = BufferPool::new();
        buffer_pool::with_pool(&MINE, || {
            // 1,411,200 bytes of patches: the 2 MiB class; their bf16 wire is the 4 MiB class.
            let (rows, features) = (1200, 1176);
            let mut bytes = buffer_pool::take(rows * features);
            for (index, byte) in bytes.iter_mut().enumerate() {
                *byte = (index % 251) as u8;
            }
            let address = bytes.as_ptr();
            let patches = Array2::from_shape_vec((rows, features), bytes).expect("shaped");
            let wire = EncoderInput::bytes(patches, norm())
                .into_bytes_as(EncoderDtype::BFloat16)
                .expect("written");
            assert_eq!(
                (wire.len(), wire.capacity()),
                (2 * rows * features, 4 << 20)
            );
            assert_eq!(MINE.held(), 2 << 20, "the patches came back");
            let again = buffer_pool::take(rows * features);
            assert_eq!(again.as_ptr(), address);
        });
    }

    /// A `float32` wire narrowed to a half width returns its buffer to the pool.
    #[test]
    fn a_wire_written_in_a_narrower_dtype_returns_its_buffer() {
        static MINE: BufferPool = BufferPool::new();
        buffer_pool::with_pool(&MINE, || {
            // 1.6 MB of float32: the 2 MiB class; the halves are below the pooled range.
            let values = 1000 * 400;
            let bytes = buffer_pool::take(values * 4);
            let address = bytes.as_ptr();
            let wire = EncoderInput::wire(bytes, EncoderDtype::Float32, vec![1000, 400], norm())
                .expect("a wire");
            let halves = wire
                .into_bytes_as(EncoderDtype::BFloat16)
                .expect("narrowed");
            assert_eq!(halves.len(), values * 2);
            assert_eq!(MINE.held(), 2 << 20, "the float32 wire came back");
            let again = buffer_pool::take(values * 4);
            assert_eq!(again.as_ptr(), address);
        });
    }

    /// A join that runs as one task takes its buffer from the pool, as the
    /// banded join does.
    #[test]
    fn a_join_of_one_task_takes_its_buffer_from_the_pool() {
        static MINE: BufferPool = BufferPool::new();
        buffer_pool::with_pool(&MINE, || {
            // Two parts of 153,600 bytes, under the size a join is split at:
            // their 307,200 bytes are the 512 KiB class, which holds a buffer.
            let idle = buffer_pool::take(307_200);
            let address = idle.as_ptr();
            buffer_pool::recycle(idle);
            let part = |fill: u8| {
                EncoderInput::wire(
                    vec![fill; 153_600],
                    EncoderDtype::BFloat16,
                    vec![100, 768],
                    norm(),
                )
                .expect("a wire")
            };
            let joined = EncoderInput::concat(&[&part(1), &part(2)])
                .expect("joined")
                .into_bytes_as(EncoderDtype::BFloat16)
                .expect("written");
            assert_eq!((joined.as_ptr(), joined.len()), (address, 307_200));
            assert!(joined[..153_600].iter().all(|&byte| byte == 1));
            assert!(joined[153_600..].iter().all(|&byte| byte == 2));
        });
    }
}
