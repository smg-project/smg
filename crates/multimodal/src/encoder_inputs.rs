use std::{
    borrow::Cow,
    collections::{HashMap, TryReserveError},
    fmt,
    mem::{size_of, size_of_val},
    ops::Range,
    str::FromStr,
};

use anyhow::{Context, Result as AnyhowResult};
use ndarray::{Array, ArrayD, ArrayViewD, Axis, Dimension, IxDyn, Slice};

use crate::{
    buffer_pool,
    error::TransformError,
    pixel_convert,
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
    /// Only an [`EncoderInput::U8`] can be written this way exactly.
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

/// Maps a pixel byte to `(value * scale - offset[c]) / divisor[c]` in `f32`, the reference image
/// processors' arithmetic, so a byte maps to the same `f32` as there.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PixelNorm {
    pub scale: f32,
    /// The mean, in byte units when the bytes are rescaled as well (`f32(mean) * f32(1 /
    /// rescale_factor)`, the reference's own rounding); 0 without normalization.
    pub offset: [f32; 3],
    pub divisor: [f32; 3],
    /// Consecutive elements of one channel within a row; channel `c` owns elements `[c *
    /// channel_block, (c + 1) * channel_block)` of every row.
    pub channel_block: usize,
}

impl PixelNorm {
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
    F32(ArrayD<f32>),
    U8 {
        patches: ArrayD<u8>,
        norm: PixelNorm,
    },
    /// A destination of that dtype reads it as it is; a narrower float dtype is derived exactly
    /// from a `float32` wire; nothing else is.
    Wire {
        bytes: Vec<u8>,
        dtype: EncoderDtype,
        shape: Vec<usize>,
        norm: PixelNorm,
    },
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

    pub(crate) fn len(&self) -> usize {
        self.shape().iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Builds a [`Wire`](Self::Wire); an error when the byte count does not fit `shape` in
    /// `dtype`.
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

    pub(crate) fn element_size(&self) -> usize {
        match self {
            Self::F32(_) => size_of::<f32>(),
            Self::U8 { .. } => size_of::<u8>(),
            Self::Wire { dtype, .. } | Self::SharedWire { dtype, .. } => dtype.element_size(),
        }
    }

    pub fn nbytes(&self) -> usize {
        self.len() * self.element_size()
    }

    /// The normalization to apply to the input's bytes; `None` for `f32` values, already
    /// normalized.
    pub fn pixel_norm(&self) -> Option<PixelNorm> {
        match self {
            Self::F32(_) => None,
            Self::U8 { norm, .. } | Self::Wire { norm, .. } | Self::SharedWire { norm, .. } => {
                Some(*norm)
            }
        }
    }

    /// The input as normalized `f32`: borrowed when it is `f32`, normalized when it is bytes, and
    /// widened when it is a wire.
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

    /// The input as little-endian bytes of `dtype`, consuming it; bytes already in `dtype` move
    /// out, others are written, and fail, as [`EncoderInputView::try_write_as`] does.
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
            Self::U8 { patches, .. }
                if dtype == EncoderDtype::Uint8 && patches.is_standard_layout() =>
            {
                let len = patches.len();
                let (bytes, offset) = patches.into_raw_vec_and_offset();
                // Prefix slices (`bytes.len() > len`) copy so oversized backing buffers recycle now.
                if offset == Some(0) && bytes.len() == len {
                    #[cfg(test)]
                    U8_MOVE_CALLS.with(|c| c.set(c.get() + 1));
                    Ok(bytes)
                } else {
                    #[cfg(test)]
                    U8_COPY_CALLS.with(|c| c.set(c.get() + 1));
                    let start = offset.unwrap_or(0);
                    let src = &bytes[start..start + len];
                    let out = copy_into_pooled_empty(src, len).unwrap_or_else(|| {
                        let mut out = buffer_pool::take(len);
                        out.copy_from_slice(src);
                        out
                    });
                    buffer_pool::recycle(bytes);
                    Ok(out)
                }
            }
            other => {
                #[cfg(test)]
                if matches!(other, Self::U8 { .. }) && dtype == EncoderDtype::Uint8 {
                    U8_COPY_CALLS.with(|c| c.set(c.get() + 1));
                }
                let written = other.view().try_write_as(dtype);
                match other {
                    Self::Wire { bytes, .. } => buffer_pool::recycle(bytes),
                    Self::U8 { patches, .. } => {
                        buffer_pool::recycle(patches.into_raw_vec_and_offset().0);
                    }
                    // The tensor goes back to the thread's scratch pool so the next image's take on
                    // this thread is warm; on a thread that never takes, the pool keeps nothing.
                    Self::F32(array) => scratch::give_f32(array.into_raw_vec_and_offset().0),
                    Self::SharedWire { .. } => {}
                }
                written
            }
        }
    }

    /// The input as wire bytes of `dtype`, consuming it; `Wire`, `SharedWire`, little-endian
    /// standard-layout `F32`, and offset-0 exact-length standard-layout `U8` inputs already in
    /// `dtype` move out without a copy.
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

    /// Turns a wire of at most `max_capacity` bytes into a shared one whose rows other entries can
    /// view; returns whether the input is now shared.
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

    pub fn shared_allocation(&self) -> Option<(usize, usize)> {
        match self {
            Self::SharedWire { bytes, .. } => bytes.shared_allocation(),
            _ => None,
        }
    }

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

    #[cfg(test)]
    pub(crate) fn slice_axis0(&self, start: usize, len: usize) -> AnyhowResult<Self> {
        Ok(self.view().slice_axis0(start, len)?.to_owned())
    }

    /// Splits the input along axis zero into consecutive pieces of `lengths` rows, which must cover
    /// it exactly.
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

// The gateway answers this error with a 500: the request is not at fault.
fn refused_join(refused: TryReserveError) -> TransformError {
    TransformError::ReserveRefused(format!("cannot reserve the joined wire: {refused}"))
}

fn concat_byte_slices(slices: &[&[u8]], len: usize) -> AnyhowResult<Vec<u8>> {
    let tasks = execution::task_count(len, slices.len(), 1);
    let taken = if tasks == 1 {
        // Pooled like the banded join below: a buffer of the exact length is
        // no class of the pool, so every request would allocate it anew.
        buffer_pool::take_empty(len)
    } else {
        buffer_pool::try_take(len)
    };
    let mut bytes = taken.map_err(refused_join)?;
    if tasks == 1 {
        for slice in slices {
            bytes.extend_from_slice(slice);
        }
        return Ok(bytes);
    }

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

/// A borrowed [`EncoderInput`]: the whole, or rows of it.
#[derive(Debug, Clone)]
pub enum EncoderInputView<'a> {
    F32(ArrayViewD<'a, f32>),
    U8 {
        patches: ArrayViewD<'a, u8>,
        norm: PixelNorm,
    },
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

    pub fn len(&self) -> usize {
        self.shape().iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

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

    /// The input as little-endian bytes of `dtype` in row-major order; empty, with an error logged,
    /// when [`Self::try_write_as`] fails.
    pub fn write_as(&self, dtype: EncoderDtype) -> Vec<u8> {
        // A wire that cannot be written in the dtype asked for leaves an empty tensor the
        // destination rejects; request-building paths use `try_write_as`.
        self.try_write_as(dtype).unwrap_or_else(|message| {
            tracing::error!(%message, "encoder input not written");
            Vec::new()
        })
    }

    /// The input as little-endian bytes of `dtype`; an error for a wire in another dtype (only
    /// `float32` narrows to a half width) or a wire whose bytes do not fit its shape.
    pub fn try_write_as(&self, dtype: EncoderDtype) -> Result<Vec<u8>, String> {
        let expected = self.len() * dtype.element_size();
        if let Some(out) = self.try_copy_direct(dtype, expected) {
            return Ok(out);
        }
        // A pooled buffer: `write_into` covers it or writes nothing.
        let mut out = buffer_pool::take(expected);
        if let Err(message) = self.write_into(dtype, &mut out) {
            buffer_pool::recycle(out);
            return Err(message);
        }
        Ok(out)
    }

    fn try_copy_direct(&self, dtype: EncoderDtype, expected: usize) -> Option<Vec<u8>> {
        match self {
            Self::F32(array)
                if dtype == EncoderDtype::Float32 && cfg!(target_endian = "little") =>
            {
                let standard = array.as_standard_layout();
                let src = standard.as_slice()?;
                copy_into_pooled_empty(bytemuck::cast_slice(src), expected)
            }
            Self::Wire {
                bytes, dtype: own, ..
            } if *own == dtype => copy_into_pooled_empty(bytes, expected),
            Self::U8 { patches, .. } if dtype == EncoderDtype::Uint8 => {
                let standard = patches.as_standard_layout();
                let src = standard.as_slice()?;
                copy_into_pooled_empty(src, expected)
            }
            _ => None,
        }
    }

    /// Whether [`write_into`](Self::write_into) can write this input in `dtype`, decided before a
    /// destination (a shared-memory segment) is prepared for it.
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

    /// [`write_as`](Self::write_as) into a buffer the caller owns (a shared-memory mapping), which
    /// must hold exactly `len() * dtype.element_size()` bytes.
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

#[cfg(test)]
thread_local! {
    static WRITE_U8_F16_FORMULA_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static U8_MOVE_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static U8_COPY_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static DIRECT_COPY_EMPTY_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn take_u8_road_counts() -> (usize, usize) {
    (
        U8_MOVE_CALLS.with(|c| c.replace(0)),
        U8_COPY_CALLS.with(|c| c.replace(0)),
    )
}

#[cfg(test)]
fn take_direct_copy_empty_calls() -> usize {
    DIRECT_COPY_EMPTY_CALLS.with(|c| c.replace(0))
}

/// Copies `src` into an empty pooled buffer so pool misses reserve plain storage instead of zeroed
/// pages that an allocator clears via `MADV_DONTNEED`. Returns `None` on length mismatch or
/// reservation refusal so the caller falls through to the general path.
fn copy_into_pooled_empty(src: &[u8], expected: usize) -> Option<Vec<u8>> {
    if src.len() != expected {
        return None;
    }
    let mut out = buffer_pool::take_empty(expected).ok()?;
    #[cfg(test)]
    DIRECT_COPY_EMPTY_CALLS.with(|c| c.set(c.get() + 1));
    out.extend_from_slice(src);
    Some(out)
}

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
            // Skip 768-byte validation on tiny slices where scalar lookup is cheaper.
            const F16_FORMULA_MIN_BYTES: usize = 256;
            let table = norm.table_u16(f32_to_f16_bits);
            if let Some(formula) = (src.len() >= F16_FORMULA_MIN_BYTES && f16c_kernel_runs())
                .then(|| pixel_convert::f16_formula_for_tables(norm, &table))
                .flatten()
            {
                #[cfg(test)]
                WRITE_U8_F16_FORMULA_CALLS.with(|c| c.set(c.get() + 1));
                fill_rows_bytes(out, src, row, 2, |dst, src| {
                    pixel_convert::write_f16_formula(dst, src, block, formula);
                });
            } else {
                fill_rows_bytes(out, src, row, 2, |dst, src| {
                    pixel_convert::write_u16(dst, src, block, &table);
                });
            }
        }
    }
}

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

/// Direct-to-wire processors call this too so every value matches the two-pass wire encoding.
pub(crate) fn write_floats(dst: &mut [u8], src: &[f32], dtype: EncoderDtype) {
    debug_assert_eq!(dst.len(), src.len() * dtype.element_size());
    match dtype {
        EncoderDtype::Float32 => {
            if cfg!(target_endian = "little") {
                let usable = src.len().min(dst.len() / 4);
                dst[..usable * 4].copy_from_slice(bytemuck::cast_slice(&src[..usable]));
            } else {
                write_words(dst, src, f32::to_le_bytes);
            }
        }
        EncoderDtype::BFloat16 if src.len() < BF16_WORDS_OUT_OF_LINE => {
            write_bf16_words_scalar(dst, src);
        }
        EncoderDtype::BFloat16 => write_bf16_words(dst, src),
        EncoderDtype::Float16 => write_f16_floats(dst, src),
        EncoderDtype::Uint8 => write_words(dst, src, |v| [v.round().clamp(0.0, 255.0) as u8]),
    }
}

#[cfg(test)]
thread_local! {
    static F16_SCALAR_TAIL_VALUES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static BF16_STRIDED_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static BF16_WORDS_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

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

const BF16_WORDS_OUT_OF_LINE: usize = 16;

const F16_WORDS_DISPATCH_MIN: usize = 8;

#[cfg(all(test, target_arch = "x86_64", not(target_feature = "avx2")))]
thread_local! {
    static BF16_AVX2_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static BF16_AVX2_VALUES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static BF16_AVX2_BLOCKS64: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn bf16_avx2_runs() -> bool {
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
    {
        false
    }
}

#[cfg(test)]
pub(crate) fn bf16_avx2_stats() -> (usize, usize) {
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        (
            BF16_AVX2_CALLS.with(std::cell::Cell::get),
            BF16_AVX2_VALUES.with(std::cell::Cell::get),
        )
    }
    #[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
    {
        (0, 0)
    }
}

#[cfg(test)]
fn bf16_avx2_blocks64() -> usize {
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        BF16_AVX2_BLOCKS64.with(std::cell::Cell::get)
    }
    #[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
    {
        0
    }
}

#[cfg(test)]
pub(crate) fn bf16_strided_calls() -> usize {
    BF16_STRIDED_CALLS.with(std::cell::Cell::get)
}

#[cfg(test)]
pub(crate) fn bf16_words_calls() -> usize {
    BF16_WORDS_CALLS.with(std::cell::Cell::get)
}

#[inline]
fn write_bf16_words_scalar(dst: &mut [u8], src: &[f32]) {
    write_words(dst, src, |v| f32_to_bf16_bits(v).to_le_bytes());
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
use core::arch::x86_64::__m256i;

// Static `+avx2` builds omit `#[target_feature]` on `multiversion` clones while `match_target!`
// still picks `"x86_64+avx2"`, where calling `#[target_feature]` helpers in safe code fails E0133.
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
#[inline]
fn round_bf16_8(v: __m256i, bias: __m256i, ones: __m256i) -> __m256i {
    use core::arch::x86_64::{_mm256_add_epi32, _mm256_and_si256, _mm256_srli_epi32};
    _mm256_srli_epi32::<16>(_mm256_add_epi32(
        _mm256_add_epi32(v, bias),
        _mm256_and_si256(_mm256_srli_epi32::<16>(v), ones),
    ))
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
#[inline]
fn pack_bf16_16(chunk: [f32; 16], bias: __m256i, ones: __m256i) -> __m256i {
    use core::arch::x86_64::{_mm256_packus_epi32, _mm256_permute4x64_epi64};
    let [v0, v1]: [__m256i; 2] = bytemuck::must_cast(chunk);
    let r0 = round_bf16_8(v0, bias, ones);
    let r1 = round_bf16_8(v1, bias, ones);
    _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(r0, r1))
}

/// Rounds `f32` lanes with the same integer tie-to-even bias as [`f32_to_bf16_bits`] and packs
/// 16 `u16` words per 256-bit store via `vpackusdw` plus the cross-lane permute `0xD8`.
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
#[inline]
fn write_bf16_words_avx2(dst: &mut [u8], src: &[f32]) {
    #[cfg(test)]
    BF16_AVX2_CALLS.with(|c| c.set(c.get() + 1));
    use core::arch::x86_64::_mm256_set1_epi32;
    let ones = _mm256_set1_epi32(1);
    let bias = _mm256_set1_epi32(0x7fff);
    let usable = src.len().min(dst.len() / 2);
    let src = &src[..usable];
    let dst = &mut dst[..usable * 2];

    let (chunks64, rest64) = src.as_chunks::<64>();
    let (out64, out_rest64) = dst.as_chunks_mut::<128>();
    debug_assert_eq!(chunks64.len(), out64.len());
    let n64 = chunks64.len().min(out64.len());
    for i in 0..n64 {
        let [a, b, c, d]: [[f32; 16]; 4] = bytemuck::must_cast(chunks64[i]);
        out64[i] = bytemuck::must_cast([
            pack_bf16_16(a, bias, ones),
            pack_bf16_16(b, bias, ones),
            pack_bf16_16(c, bias, ones),
            pack_bf16_16(d, bias, ones),
        ]);
    }

    let (chunks16, tail) = rest64.as_chunks::<16>();
    let (out16, out_tail) = out_rest64.as_chunks_mut::<32>();
    debug_assert_eq!(chunks16.len(), out16.len());
    let n16 = chunks16.len().min(out16.len());
    for i in 0..n16 {
        out16[i] = bytemuck::must_cast(pack_bf16_16(chunks16[i], bias, ones));
    }

    write_bf16_words_scalar(out_tail, tail);
    #[cfg(test)]
    {
        BF16_AVX2_BLOCKS64.with(|c| c.set(c.get() + n64));
        BF16_AVX2_VALUES.with(|c| c.set(c.get() + n64 * 64 + n16 * 16));
    }
}

macro_rules! bf16_dispatch {
    ($dst:expr, $src:expr) => {{
        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        multiversion::target::match_target! {
            "x86_64+avx2" => write_bf16_words_avx2($dst, $src),
            _ => write_bf16_words_scalar($dst, $src),
        };
        #[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
        write_bf16_words_scalar($dst, $src);
    }};
}

/// `multiversion` selects the clone at the first call and every call goes through that pointer, so
/// [`write_floats`] hands it only runs of [`BF16_WORDS_OUT_OF_LINE`] values or more.
#[cfg_attr(
    all(target_arch = "x86_64", not(target_feature = "avx2")),
    multiversion::multiversion(targets("x86_64+avx2"))
)]
fn write_bf16_words(dst: &mut [u8], src: &[f32]) {
    #[cfg(test)]
    BF16_WORDS_CALLS.with(|c| c.set(c.get() + 1));
    bf16_dispatch!(dst, src);
}

/// Writes `rows` strided `tile`-float segments from `plane` (`stride` apart, starting at `x0`)
/// into `dst` as `bfloat16`, entering the multiversioned clone once per call instead of per row.
///
/// # Panics
///
/// Panics if `dst.len() != rows.len() * tile * 2` or `x0 + tile > stride`.
#[cfg_attr(
    all(target_arch = "x86_64", not(target_feature = "avx2")),
    multiversion::multiversion(targets("x86_64+avx2"))
)]
pub(crate) fn write_bf16_strided_rows(
    dst: &mut [u8],
    plane: &[f32],
    stride: usize,
    x0: usize,
    tile: usize,
    rows: Range<usize>,
) {
    #[cfg(test)]
    BF16_STRIDED_CALLS.with(|c| c.set(c.get() + 1));
    let run_bytes = tile * 2;
    assert_eq!(
        dst.len(),
        rows.len().saturating_mul(run_bytes),
        "bfloat16 strided row destination length mismatch"
    );
    assert!(
        x0.checked_add(tile).is_some_and(|end| end <= stride),
        "bfloat16 strided row runs past its row"
    );
    if run_bytes == 0 || rows.is_empty() {
        return;
    }
    for (y, run) in rows.zip(dst.chunks_exact_mut(run_bytes)) {
        let start = y * stride + x0;
        let src = &plane[start..start + tile];
        bf16_dispatch!(run, src);
    }
}

/// Returns how many floats it wrote, never more than `src.len().min(dst.len() / 2)`; the caller's
/// scalar loop writes the rest.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "f16c"
))]
fn write_f16_words(_dst: &mut [u8], _src: &[f32]) -> usize {
    0
}

/// F16C rounds to nearest even (`_MM_FROUND_TO_NEAREST_INT`, ignoring MXCSR) and NaN payload bits
/// are cleared so every `f32` bit pattern matches [`f32_to_f16_bits`].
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

#[cfg(not(target_arch = "x86_64"))]
fn write_f16_words(_dst: &mut [u8], _src: &[f32]) -> usize {
    0
}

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

#[inline]
fn write_words<const N: usize>(dst: &mut [u8], src: &[f32], word: impl Fn(f32) -> [u8; N]) {
    let out = dst.as_chunks_mut::<N>().0;
    let len = out.len().min(src.len());
    for i in 0..len {
        out[i] = word(src[i]);
    }
}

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

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x3ff);
    let value = match exp {
        0 => {
            if mant == 0 {
                0
            } else {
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

fn row_len(shape: &[usize]) -> usize {
    match shape {
        [] => 0,
        [n] => *n,
        [_, rest @ ..] => rest.iter().product::<usize>().max(1),
    }
}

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

/// A model-specific side value sent beside the main encoder input: a tensor, a scalar or a list.
#[derive(Debug, Clone)]
pub enum ModelSpecificValue {
    Tensor { data: Vec<f32>, shape: Vec<usize> },

    IntTensor { data: Vec<i64>, shape: Vec<usize> },

    UintTensor { data: Vec<u32>, shape: Vec<usize> },

    Int(i64),

    Float(f64),

    IntVec(Vec<i64>),

    UintVec(Vec<u32>),

    FloatVec(Vec<f32>),

    TupleVec(Vec<(u32, u32)>),

    Bool(bool),
}

impl ModelSpecificValue {
    pub fn int_1d(data: Vec<i64>) -> Self {
        let len = data.len();
        Self::IntTensor {
            data,
            shape: vec![len],
        }
    }

    pub fn int_2d(data: Vec<i64>, rows: usize, cols: usize) -> Self {
        Self::IntTensor {
            data,
            shape: vec![rows, cols],
        }
    }

    /// This value as per-item flat sizes; an error for a negative entry or a non-integer value.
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

    /// A copy of rows `start..start + len` along the first dimension; a scalar comes back whole.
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

    /// Where rows `start..start + len` along the first dimension lie in the data, and their shape;
    /// `None` for a scalar.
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

/// Compare by bits, so neither NaN nor a signed zero makes two values differ by accident.
fn same_floats(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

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

/// The rows of a value along its first dimension: the range of its data they hold and the shape
/// they make.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FirstDimSpan {
    pub elements: Range<usize>,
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
    pub encoder_input: EncoderInput,

    pub feature_token_counts: Vec<usize>,

    pub item_sizes: Vec<(u32, u32)>,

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

    pub fn encoder_input_shape(&self) -> Vec<usize> {
        self.encoder_input.shape().to_vec()
    }

    /// A value with no layout is shared across the batch by the backend, so it is kept once and
    /// every part has to agree on it.
    pub fn concat(parts: Vec<Self>, layouts: &HashMap<String, FieldLayout>) -> AnyhowResult<Self> {
        anyhow::ensure!(!parts.is_empty(), "cannot join zero batches");
        if parts.len() == 1 {
            return parts.into_iter().next().context("cannot join zero batches");
        }
        Self::concat_refs(&parts.iter().collect::<Vec<_>>(), layouts)
    }

    /// Joins borrowed batches into one, in order, without cloning each part first.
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

    /// The keys whose layout is [`FieldLayout::Batched`].
    pub fn batched_keys(layouts: &HashMap<String, FieldLayout>) -> Vec<String> {
        layouts
            .iter()
            .filter(|(_, layout)| matches!(layout, FieldLayout::Batched))
            .map(|(key, _)| key.clone())
            .collect()
    }

    /// Each key whose layout is [`FieldLayout::Flat`], mapped to its `sizes_key`.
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

    #[test]
    fn a_join_that_cannot_reserve_its_bytes_is_refused_as_the_gateways_fault() {
        let error = concat_byte_slices(&[&[]], isize::MAX as usize).unwrap_err();
        assert!(matches!(
            error.downcast_ref::<TransformError>(),
            Some(TransformError::ReserveRefused(_))
        ));
    }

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

    #[test]
    fn bf16_avx2_kernel_matches_scalar_across_lanes_specials_and_lengths_0_to_80() {
        let specials = [
            f32::from_bits(0x0000_0000),
            f32::from_bits(0x8000_0000),
            f32::from_bits(0x0000_8000),
            f32::from_bits(0x0001_8000),
            f32::from_bits(0x3f80_8000),
            f32::from_bits(0x3f81_8000),
            f32::from_bits(0xbf80_8000),
            f32::from_bits(0xbf81_8000),
            f32::from_bits(0x7f7f_8000),
            f32::from_bits(0x7f80_0000),
            f32::from_bits(0xff80_0000),
            f32::from_bits(0x7fc0_0000),
            f32::from_bits(0xffc0_0000),
            f32::from_bits(0x7fc0_1234),
            f32::from_bits(0x7fff_ffff),
            f32::from_bits(0xffff_ffff),
            f32::from_bits(0x7f80_0001),
            f32::from_bits(0x007f_ffff),
        ];
        let active = bf16_avx2_runs();
        for offset in 0..32usize {
            let mut input: Vec<f32> = (0..80u32)
                .map(|i| f32::from_bits(0x3f00_0000 + (i + offset as u32) * 0x0001_0001))
                .collect();
            for (k, &v) in specials.iter().enumerate() {
                if offset + k < input.len() {
                    input[offset + k] = v;
                }
                let second = 32 + (offset % 16) + k;
                if second < input.len() {
                    input[second] = v;
                }
            }
            let expected: Vec<u8> = input
                .iter()
                .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
                .collect();
            for len in 0..=80 {
                let mut buf = vec![0xA5_u8; 2 * len + 8];
                let (_, v0) = bf16_avx2_stats();
                write_floats(&mut buf[..2 * len], &input[..len], EncoderDtype::BFloat16);
                let (_, v1) = bf16_avx2_stats();
                let expect_v = if active && len >= BF16_WORDS_OUT_OF_LINE {
                    len & !15
                } else {
                    0
                };
                assert_eq!(
                    v1 - v0,
                    expect_v,
                    "avx2 values at offset={offset} len={len}"
                );
                assert_eq!(
                    &buf[..2 * len],
                    &expected[..2 * len],
                    "offset={offset} len={len}"
                );
                assert!(
                    buf[2 * len..].iter().all(|&b| b == 0xA5),
                    "trailing sentinel overwritten at offset={offset} len={len}"
                );
            }
        }
    }

    #[test]
    fn bf16_out_of_line_threshold_dispatches_at_16_and_stays_inline_at_15() {
        let src: Vec<f32> = (0..64)
            .map(|i| f32::from_bits(0x3f80_8000 + (i as u32) * 0x0001_0000))
            .collect();
        let active = bf16_avx2_runs();
        for (len, expect_calls, expect_vals) in [
            (15usize, 0usize, 0usize),
            (16, usize::from(active), if active { 16 } else { 0 }),
            (31, usize::from(active), if active { 16 } else { 0 }),
            (32, usize::from(active), if active { 32 } else { 0 }),
            (47, usize::from(active), if active { 32 } else { 0 }),
            (48, usize::from(active), if active { 48 } else { 0 }),
            (63, usize::from(active), if active { 48 } else { 0 }),
            (64, usize::from(active), if active { 64 } else { 0 }),
        ] {
            let mut dst = vec![0x5A_u8; len * 2];
            let (c0, v0) = bf16_avx2_stats();
            write_floats(&mut dst, &src[..len], EncoderDtype::BFloat16);
            let (c1, v1) = bf16_avx2_stats();
            assert_eq!(c1 - c0, expect_calls, "dispatch calls at len={len}");
            assert_eq!(v1 - v0, expect_vals, "avx2 values at len={len}");
            let want: Vec<u8> = src[..len]
                .iter()
                .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
                .collect();
            assert_eq!(dst, want, "bytes mismatch at len={len}");
        }
    }

    #[test]
    fn bf16_avx2_64_float_threshold_and_lengths_0_to_200_match_scalar() {
        // Covers every IEEE-754 special class (zeros, infs, qNaN/sNaN payloads, denormals,
        // tie-to-even halfways, largest bf16-finite 0x7f7f_7fff, overflow 0x7f7f_8000, f32::MAX/MIN).
        let specials = [
            f32::from_bits(0x0000_0000),
            f32::from_bits(0x8000_0000),
            f32::from_bits(0x0000_0001),
            f32::from_bits(0x0000_8000),
            f32::from_bits(0x0001_8000),
            f32::from_bits(0x007f_ffff),
            f32::from_bits(0x3f80_8000),
            f32::from_bits(0x3f81_8000),
            f32::from_bits(0xbf80_8000),
            f32::from_bits(0xbf81_8000),
            f32::from_bits(0x7f7f_7fff),
            f32::from_bits(0x7f7f_8000),
            f32::from_bits(0xff7f_8000),
            f32::MAX,
            f32::MIN,
            f32::from_bits(0x7f80_0000),
            f32::from_bits(0xff80_0000),
            f32::from_bits(0x7fc0_0000),
            f32::from_bits(0xffc0_0000),
            f32::from_bits(0x7fc0_1234),
            f32::from_bits(0x7f80_0001),
            f32::from_bits(0xffff_ffff),
        ];
        let mut src: Vec<f32> = (0..200u32)
            .map(|i| f32::from_bits(0x3e80_0000 + i.wrapping_mul(0x0001_3579)))
            .collect();
        for (i, &v) in specials.iter().enumerate() {
            src[i] = v;
            src[63 + i] = v;
            src[128 + i] = v;
            src[200 - specials.len() + i] = v;
        }
        let want_all: Vec<u8> = src
            .iter()
            .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
            .collect();
        let active = bf16_avx2_runs();
        for len in 0..=200usize {
            let mut dst = vec![0xA5_u8; len * 2];
            let (_, v0) = bf16_avx2_stats();
            let b0 = bf16_avx2_blocks64();
            write_floats(&mut dst, &src[..len], EncoderDtype::BFloat16);
            let (_, v1) = bf16_avx2_stats();
            let b1 = bf16_avx2_blocks64();
            let expect_b64 = if active && len >= BF16_WORDS_OUT_OF_LINE {
                len / 64
            } else {
                0
            };
            let expect_vals = if active && len >= BF16_WORDS_OUT_OF_LINE {
                len & !15
            } else {
                0
            };
            assert_eq!(b1 - b0, expect_b64, "64-float blocks at len={len}");
            assert_eq!(v1 - v0, expect_vals, "avx2 values at len={len}");
            assert_eq!(dst, want_all[..len * 2], "bf16 bytes at len={len}");
        }
    }

    #[test]
    fn write_floats_f32_and_u8_copy_and_convert_lengths_0_to_200_into_dirty_buffer() {
        let specials = [
            0.0_f32,
            -0.0,
            f32::from_bits(0x0000_0001),
            127.5,
            -3.2,
            255.4,
            256.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7fc0_1234),
            f32::from_bits(0x7f80_0001),
            f32::from_bits(0xffff_ffff),
        ];
        let mut src: Vec<f32> = (0..200u32).map(|i| (i as f32) * 1.37 - 12.5).collect();
        for (i, &v) in specials.iter().enumerate() {
            src[i] = v;
            src[64 + i] = v;
            src[188 + i] = v;
        }
        let want_f32: Vec<u8> = src.iter().flat_map(|v| v.to_le_bytes()).collect();
        let want_u8: Vec<u8> = src
            .iter()
            .map(|v| v.round().clamp(0.0, 255.0) as u8)
            .collect();
        for len in 0..=200usize {
            let mut dst_f32 = vec![0xA5_u8; len * 4];
            write_floats(&mut dst_f32, &src[..len], EncoderDtype::Float32);
            assert_eq!(dst_f32, want_f32[..len * 4], "f32 bytes at len={len}");

            let mut dst_u8 = vec![0xA5_u8; len];
            write_floats(&mut dst_u8, &src[..len], EncoderDtype::Uint8);
            assert_eq!(dst_u8, want_u8[..len], "u8 bytes at len={len}");
        }
    }

    #[test]
    fn bf16_avx2_destination_clamps_without_skipping_blocks() {
        let src: Vec<f32> = (0..200u32)
            .map(|i| f32::from_bits(0x3e80_0000 + i.wrapping_mul(0x0001_3579)))
            .collect();
        let want_all: Vec<u8> = src
            .iter()
            .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
            .collect();
        let active = bf16_avx2_runs();
        for dst_len in [0usize, 1, 20, 127, 128, 129, 300, 301, 400, 402, 512] {
            let usable = src.len().min(dst_len / 2);
            let mut dst = vec![0xA5_u8; dst_len];
            let (_, v0) = bf16_avx2_stats();
            write_bf16_words(&mut dst, &src);
            let (_, v1) = bf16_avx2_stats();
            assert_eq!(
                v1 - v0,
                if active { usable & !15 } else { 0 },
                "avx2 values at dst_len={dst_len}"
            );
            assert_eq!(
                dst[..usable * 2],
                want_all[..usable * 2],
                "bf16 written prefix at dst_len={dst_len}"
            );
            assert!(
                dst[usable * 2..].iter().all(|&b| b == 0xA5),
                "trailing bytes untouched at dst_len={dst_len}"
            );

            let mut scalar = vec![0xA5_u8; dst_len];
            write_bf16_words_scalar(&mut scalar, &src);
            assert_eq!(
                scalar[..usable * 2],
                want_all[..usable * 2],
                "scalar bf16 written prefix at dst_len={dst_len}"
            );
            assert!(
                scalar[usable * 2..].iter().all(|&b| b == 0xA5),
                "scalar trailing bytes untouched at dst_len={dst_len}"
            );
        }
    }

    #[test]
    fn bf16_strided_rows_match_scalar_bits_and_enter_avx2_road() {
        let active = bf16_avx2_runs();
        for tile in [32usize, 48, 50, 64, 65, 127, 128, 200] {
            let (h, w, x0, row_count) = (16usize, tile * 2 + 7, tile + 3, 10usize);
            let plane: Vec<f32> = (0..h * w)
                .map(|i| {
                    if i % 7 == 0 {
                        f32::from_bits(0x3f80_8000 + ((i as u32) & 1) * 0x0001_0000)
                    } else {
                        f32::from_bits(
                            0x3e80_0000 + ((i as u32).wrapping_mul(0x0001_3579) & 0x0fff_ffff),
                        )
                    }
                })
                .collect();
            let mut got = vec![0x5A_u8; row_count * tile * 2];
            let s0 = bf16_strided_calls();
            let w0 = bf16_words_calls();
            let (c0, v0) = bf16_avx2_stats();
            let b0 = bf16_avx2_blocks64();
            write_bf16_strided_rows(&mut got, &plane, w, x0, tile, 3..3 + row_count);
            let s1 = bf16_strided_calls();
            let w1 = bf16_words_calls();
            let (c1, v1) = bf16_avx2_stats();
            let b1 = bf16_avx2_blocks64();
            assert_eq!(s1 - s0, 1, "strided entry count at tile={tile}");
            assert_eq!(
                w1 - w0,
                0,
                "strided rows must not dispatch per row at tile={tile}"
            );
            assert_eq!(
                c1 - c0,
                if active { row_count } else { 0 },
                "avx2 calls at tile={tile}"
            );
            assert_eq!(
                b1 - b0,
                if active { row_count * (tile / 64) } else { 0 },
                "avx2 64-float blocks at tile={tile}"
            );
            assert_eq!(
                v1 - v0,
                if active { row_count * (tile & !15) } else { 0 },
                "avx2 values at tile={tile}"
            );
            let mut want = Vec::with_capacity(got.len());
            for y in 3..3 + row_count {
                for &v in &plane[y * w + x0..y * w + x0 + tile] {
                    want.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
                }
            }
            assert_eq!(got, want, "write_bf16_strided_rows mismatch at tile={tile}");
        }
    }

    #[test]
    fn bf16_strided_rows_rejects_mismatched_dst_len() {
        let plane = vec![1.0f32; 64 * 16];
        let short = std::panic::catch_unwind(|| {
            let mut dst = vec![0u8; 4 * 32 * 2 - 2];
            write_bf16_strided_rows(&mut dst, &plane, 64, 0, 32, 0..4);
        });
        assert!(short.is_err(), "short destination slice must panic");
        let long = std::panic::catch_unwind(|| {
            let mut dst = vec![0u8; 4 * 32 * 2 + 2];
            write_bf16_strided_rows(&mut dst, &plane, 64, 0, 32, 0..4);
        });
        assert!(long.is_err(), "oversized destination slice must panic");
    }

    #[test]
    fn bf16_strided_rows_rejects_row_overrun() {
        let plane = vec![1.0f32; 8];
        for (stride, x0, tile, dst_len, label) in [
            (4usize, 3usize, 2usize, 4usize, "two-row overrun"),
            (4, usize::MAX, 1, 2, "x0+tile overflow"),
        ] {
            let err = std::panic::catch_unwind(|| {
                let mut dst = vec![0u8; dst_len];
                write_bf16_strided_rows(&mut dst, &plane, stride, x0, tile, 0..1);
            })
            .expect_err(label);
            let msg = err
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| err.downcast_ref::<String>().map(String::as_str))
                .unwrap_or("");
            assert!(
                msg.contains("runs past its row"),
                "{label}: expected row-overrun panic, got {msg:?}"
            );
        }
    }

    #[test]
    fn floats_on_the_float16_wire_take_the_word_of_each_value_alone() {
        let mut values = Vec::new();
        for sign in [0_u32, 1 << 31] {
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

    #[test]
    fn a_row_major_float_tensor_leaves_as_its_float32_wire() {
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

    #[test]
    fn u8_into_bytes_as_uint8_dispatches_every_layout_and_matches_copy_bytes() {
        let norm = PixelNorm {
            scale: 1.0,
            offset: [0.0; 3],
            divisor: [1.0; 3],
            channel_block: 1,
        };
        let make = |n: usize, seed: u8| -> Vec<u8> {
            (0..n)
                .map(|i| ((i.wrapping_mul(37) + usize::from(seed)) % 251) as u8)
                .collect()
        };

        let raw = make(3 * 4 * 3, 1);
        let arr = ArrayD::from_shape_vec(IxDyn(&[3, 4, 3]), raw).unwrap();
        let src_ptr = arr.as_ptr();
        let input = EncoderInput::U8 { patches: arr, norm };
        let expected = input.write_as(EncoderDtype::Uint8);
        take_u8_road_counts();
        let out = input.into_bytes_as(EncoderDtype::Uint8).unwrap();
        assert_eq!(take_u8_road_counts(), (1, 0), "standard layout must move");
        assert_eq!(out.as_ptr(), src_ptr, "standard layout must reuse buffer");
        assert_eq!(out, expected);

        static LAYOUT_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        buffer_pool::with_pool(&LAYOUT_POOL, || {
            let mut pooled = buffer_pool::take_kept_plain(196_608);
            for (i, slot) in pooled.iter_mut().enumerate() {
                *slot = ((i * 19 + 5) % 251) as u8;
            }
            assert!(pooled.capacity() > pooled.len());
            let arr = ArrayD::from_shape_vec(IxDyn(&[256, 256, 3]), pooled).unwrap();
            let src_ptr = arr.as_ptr();
            let input = EncoderInput::U8 { patches: arr, norm };
            let expected = input.write_as(EncoderDtype::Uint8);
            take_u8_road_counts();
            let out = input.into_bytes_as(EncoderDtype::Uint8).unwrap();
            assert_eq!(take_u8_road_counts(), (1, 0), "capacity > len must move");
            assert_eq!(out.as_ptr(), src_ptr, "capacity > len must reuse buffer");
            assert_eq!(out.len(), 196_608);
            assert_eq!(out.capacity(), buffer_pool::SMALLEST);
            assert_eq!(out, expected);
            buffer_pool::recycle(out);
            let _ = LAYOUT_POOL.trim_if_quiet() + LAYOUT_POOL.trim_if_quiet();

            let mut pooled_slice = buffer_pool::take_kept_plain(4 * 4 * 3);
            pooled_slice.copy_from_slice(&make(4 * 4 * 3, 3));
            let base = ArrayD::from_shape_vec(IxDyn(&[4, 4, 3]), pooled_slice).unwrap();
            let nonzero = base.slice_move(ndarray::s![1.., .., ..]).into_dyn();
            assert!(nonzero.is_standard_layout());
            let src_ptr = nonzero.as_ptr();
            let input = EncoderInput::U8 {
                patches: nonzero,
                norm,
            };
            let expected = input.write_as(EncoderDtype::Uint8);
            take_u8_road_counts();
            let out = input.into_bytes_as(EncoderDtype::Uint8).unwrap();
            assert_eq!(take_u8_road_counts(), (0, 1), "non-zero offset must copy");
            assert_ne!(out.as_ptr(), src_ptr);
            assert_eq!(out, expected);
            assert_eq!(
                LAYOUT_POOL.held(),
                buffer_pool::SMALLEST,
                "sliced U8 copy arm must recycle pooled backing"
            );
            let _ = LAYOUT_POOL.trim_if_quiet() + LAYOUT_POOL.trim_if_quiet();
        });

        let base = ArrayD::from_shape_vec(IxDyn(&[4, 4, 3]), make(4 * 4 * 3, 5)).unwrap();
        let interior = base.slice_move(ndarray::s![1..3, .., ..]).into_dyn();
        assert!(interior.is_standard_layout());
        let input = EncoderInput::U8 {
            patches: interior,
            norm,
        };
        let expected = input.write_as(EncoderDtype::Uint8);
        take_u8_road_counts();
        let out = input.into_bytes_as(EncoderDtype::Uint8).unwrap();
        assert_eq!(take_u8_road_counts(), (0, 1), "interior slice must copy");
        assert_eq!(out, expected);

        let scalar = ArrayD::from_shape_vec(IxDyn(&[]), vec![7_u8]).unwrap();
        let src_ptr = scalar.as_ptr();
        let input = EncoderInput::U8 {
            patches: scalar,
            norm,
        };
        take_u8_road_counts();
        let out = input.into_bytes_as(EncoderDtype::Uint8).unwrap();
        assert_eq!(take_u8_road_counts(), (1, 0), "0-d array must move");
        assert_eq!(out.as_ptr(), src_ptr);
        assert_eq!(out, [7_u8]);

        let base = ArrayD::from_shape_vec(IxDyn(&[4, 4, 3]), make(4 * 4 * 3, 7)).unwrap();
        let shorter = base.slice_move(ndarray::s![..2, .., ..]).into_dyn();
        assert!(shorter.is_standard_layout());
        let input = EncoderInput::U8 {
            patches: shorter,
            norm,
        };
        let expected = input.write_as(EncoderDtype::Uint8);
        take_u8_road_counts();
        let out = input.into_bytes_as(EncoderDtype::Uint8).unwrap();
        assert_eq!(take_u8_road_counts(), (0, 1), "raw len > len must copy");
        assert_eq!(out.len(), 2 * 4 * 3);
        assert_eq!(out, expected);

        let base = ArrayD::from_shape_vec(IxDyn(&[4, 4, 3]), make(4 * 4 * 3, 9)).unwrap();
        let zero_slice = base.slice_move(ndarray::s![..0, .., ..]).into_dyn();
        assert!(zero_slice.is_standard_layout());
        let input = EncoderInput::U8 {
            patches: zero_slice,
            norm,
        };
        take_u8_road_counts();
        let out = input.into_bytes_as(EncoderDtype::Uint8).unwrap();
        assert_eq!(
            take_u8_road_counts(),
            (0, 1),
            "zero-length slice of non-empty buffer must not move"
        );
        assert!(out.is_empty());
        assert_eq!(out.capacity(), 0);

        let base = ArrayD::from_shape_vec(IxDyn(&[4, 4, 3]), make(4 * 4 * 3, 11)).unwrap();
        let strided = base.slice_move(ndarray::s![..;2, .., ..]).into_dyn();
        assert!(!strided.is_standard_layout());
        let input = EncoderInput::U8 {
            patches: strided,
            norm,
        };
        let expected = input.write_as(EncoderDtype::Uint8);
        take_u8_road_counts();
        let out = input.into_bytes_as(EncoderDtype::Uint8).unwrap();
        assert_eq!(take_u8_road_counts(), (0, 1), "strided slice must copy");
        assert_eq!(out, expected);

        let base = ArrayD::from_shape_vec(IxDyn(&[3, 4, 3]), make(3 * 4 * 3, 13)).unwrap();
        let transposed = base.permuted_axes(IxDyn(&[1, 0, 2]));
        assert!(!transposed.is_standard_layout());
        let input = EncoderInput::U8 {
            patches: transposed,
            norm,
        };
        let expected = input.write_as(EncoderDtype::Uint8);
        take_u8_road_counts();
        let out = input.into_bytes_as(EncoderDtype::Uint8).unwrap();
        assert_eq!(take_u8_road_counts(), (0, 1), "transposed view must copy");
        assert_eq!(out, expected);

        let base = ArrayD::from_shape_vec(IxDyn(&[3, 4, 3]), make(3 * 4 * 3, 17)).unwrap();
        let reversed = base.slice_move(ndarray::s![..;-1, .., ..]).into_dyn();
        assert!(!reversed.is_standard_layout());
        let input = EncoderInput::U8 {
            patches: reversed,
            norm,
        };
        let expected = input.write_as(EncoderDtype::Uint8);
        take_u8_road_counts();
        let out = input.into_bytes_as(EncoderDtype::Uint8).unwrap();
        assert_eq!(take_u8_road_counts(), (0, 1), "reversed axis must copy");
        assert_eq!(out, expected);

        static EMPTY_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        buffer_pool::with_pool(&EMPTY_POOL, || {
            let empty_buf = buffer_pool::take_kept_plain(0);
            assert_eq!(empty_buf.capacity(), buffer_pool::SMALLEST);
            let empty = ArrayD::from_shape_vec(IxDyn(&[0, 4, 3]), empty_buf).unwrap();
            let input = EncoderInput::U8 {
                patches: empty,
                norm,
            };
            take_u8_road_counts();
            let out = input.into_bytes_as(EncoderDtype::Uint8).unwrap();
            assert_eq!(take_u8_road_counts(), (0, 1), "empty array must not move");
            assert!(out.is_empty());
            assert_eq!(out.capacity(), 0);
            assert_eq!(EMPTY_POOL.trim_if_quiet(), 0);
            assert_eq!(EMPTY_POOL.trim_if_quiet(), buffer_pool::SMALLEST);
            assert_eq!(EMPTY_POOL.trim_if_quiet(), 0);
        });
    }

    #[test]
    fn u8_into_bytes_as_other_dtypes_and_other_variants_keep_base_road() {
        let norm = PixelNorm {
            scale: 1.0 / 255.0,
            offset: [0.5, 0.5, 0.5],
            divisor: [0.5, 0.5, 0.5],
            channel_block: 1,
        };
        let raw: Vec<u8> = (0..3 * 4 * 3).map(|i| ((i * 29 + 3) % 251) as u8).collect();
        for dtype in [
            EncoderDtype::Float32,
            EncoderDtype::Float16,
            EncoderDtype::BFloat16,
        ] {
            let arr = ArrayD::from_shape_vec(IxDyn(&[3, 4, 3]), raw.clone()).unwrap();
            let input = EncoderInput::U8 { patches: arr, norm };
            let expected = input.write_as(dtype);
            take_u8_road_counts();
            let out = input.into_bytes_as(dtype).unwrap();
            assert_eq!(take_u8_road_counts(), (0, 0), "U8->{dtype} must use base");
            assert_eq!(out, expected, "U8->{dtype} bytes");
        }
        let f32_input = EncoderInput::from(float_tensor((2, 3, 2, 3)));
        let expected = f32_input.write_as(EncoderDtype::Float32);
        take_u8_road_counts();
        assert_eq!(
            f32_input.into_bytes_as(EncoderDtype::Float32).unwrap(),
            expected
        );
        assert_eq!(take_u8_road_counts(), (0, 0));

        let wire_input =
            EncoderInput::wire(raw.clone(), EncoderDtype::Uint8, vec![3, 4, 3], norm).unwrap();
        take_u8_road_counts();
        assert_eq!(wire_input.into_bytes_as(EncoderDtype::Uint8).unwrap(), raw);
        assert_eq!(take_u8_road_counts(), (0, 0));

        let mut shared_input =
            EncoderInput::wire(raw.clone(), EncoderDtype::Uint8, vec![3, 4, 3], norm).unwrap();
        assert!(shared_input.share_wire(usize::MAX));
        take_u8_road_counts();
        assert_eq!(
            shared_input.into_bytes_as(EncoderDtype::Uint8).unwrap(),
            raw,
            "SharedWire->Uint8 bytes"
        );
        assert_eq!(take_u8_road_counts(), (0, 0), "SharedWire must use base");
    }

    #[test]
    fn u8_into_bytes_as_uint8_matches_poisoned_pool_and_recycles_once() {
        static ISOLATED_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        let norm = PixelNorm {
            scale: 1.0,
            offset: [0.0; 3],
            divisor: [1.0; 3],
            channel_block: 1,
        };
        buffer_pool::with_pool(&ISOLATED_POOL, || {
            let _ = ISOLATED_POOL.trim_if_quiet() + ISOLATED_POOL.trim_if_quiet();
            buffer_pool::recycle(vec![0xA5_u8; buffer_pool::SMALLEST]);
            buffer_pool::recycle(vec![0xA5_u8; buffer_pool::SMALLEST]);
            assert_eq!(ISOLATED_POOL.held(), 2 * buffer_pool::SMALLEST);
            let mut buf = buffer_pool::take_kept_plain(196_608);
            assert_eq!(ISOLATED_POOL.held(), buffer_pool::SMALLEST);
            for (i, slot) in buf.iter_mut().enumerate() {
                *slot = ((i * 41 + 9) % 251) as u8;
            }
            let ptr = buf.as_ptr();
            let arr = ArrayD::from_shape_vec(IxDyn(&[256, 256, 3]), buf).unwrap();
            let input = EncoderInput::U8 { patches: arr, norm };
            let expected = input.write_as(EncoderDtype::Uint8);
            take_u8_road_counts();
            let payload = input
                .into_wire_bytes_as(EncoderDtype::Uint8)
                .unwrap()
                .into_payload();
            assert_eq!(take_u8_road_counts(), (1, 0));
            assert_eq!(payload.as_ptr(), ptr);
            assert_eq!(payload.as_ref(), expected.as_slice());
            assert_eq!(
                ISOLATED_POOL.held(),
                buffer_pool::SMALLEST,
                "payload must still own the moved buffer before drop"
            );
            drop(payload);
            assert_eq!(ISOLATED_POOL.held(), 2 * buffer_pool::SMALLEST);

            let slice_rows = buffer_pool::SMALLEST / 16;
            let mut raw = vec![0_u8; (slice_rows + 1) * 16];
            for (i, slot) in raw.iter_mut().enumerate() {
                *slot = ((i * 17 + 3) % 251) as u8;
            }
            let expected = raw[16..].to_vec();
            let base = ArrayD::from_shape_vec(IxDyn(&[slice_rows + 1, 16]), raw).unwrap();
            let sliced = base.slice_move(ndarray::s![1.., ..]).into_dyn();
            let input = EncoderInput::U8 {
                patches: sliced,
                norm,
            };
            take_u8_road_counts();
            let copied = input.into_bytes_as(EncoderDtype::Uint8).unwrap();
            assert_eq!(take_u8_road_counts(), (0, 1));
            assert_eq!(copied, expected, "sliced copy into 0xA5 pool buffer");
            assert_eq!(ISOLATED_POOL.held(), buffer_pool::SMALLEST);
            buffer_pool::recycle(copied);
            assert_eq!(ISOLATED_POOL.held(), 2 * buffer_pool::SMALLEST);
            assert_eq!(ISOLATED_POOL.trim_if_quiet(), 0);
            assert_eq!(ISOLATED_POOL.trim_if_quiet(), 2 * buffer_pool::SMALLEST);
            assert_eq!(ISOLATED_POOL.trim_if_quiet(), 0);
        });
    }

    #[test]
    fn direct_copy_reuses_poisoned_pool_respects_floor_and_bound_and_returns_f32_shelf() {
        static ISOLATED_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        static ISOLATED_SHELF: scratch::Shelf<f32> = scratch::Shelf::new();

        let expected_calls = usize::from(cfg!(target_endian = "little"));
        std::thread::spawn(move || {
            buffer_pool::with_pool(&ISOLATED_POOL, || {
                scratch::with_f32_shelf(&ISOLATED_SHELF, || {
                    let _ = ISOLATED_POOL.trim_if_quiet() + ISOLATED_POOL.trim_if_quiet();
                    let _ = scratch::trim_shelf_if_quiet() + scratch::trim_shelf_if_quiet();

                    // 30 s 16 kHz mono float32 waveform (1,920,000 B -> 2 MiB pool class).
                    let poisoned = vec![0xFF_u8; 2_097_152];
                    let poisoned_ptr = poisoned.as_ptr();
                    buffer_pool::recycle(poisoned);
                    assert_eq!(ISOLATED_POOL.held(), 2_097_152);

                    let samples: Vec<f32> = (0..480_000)
                        .map(|i| ((i % 257) as f32 - 128.0) * 0.007_812_5)
                        .collect();
                    let expected_bytes: Vec<u8> =
                        samples.iter().flat_map(|v| v.to_le_bytes()).collect();
                    let tensor = ArrayD::from_shape_vec(IxDyn(&[1, 480_000]), samples).unwrap();
                    let input = EncoderInput::F32(tensor);

                    take_direct_copy_empty_calls();
                    let out = input.into_bytes_as(EncoderDtype::Float32).unwrap();
                    assert_eq!(take_direct_copy_empty_calls(), expected_calls);
                    assert_eq!(out.as_ptr(), poisoned_ptr);
                    assert_eq!(out.len(), 1_920_000);
                    assert_eq!(out.capacity(), 2_097_152);
                    assert_eq!(out, expected_bytes);
                    assert_eq!(ISOLATED_POOL.held(), 0);
                    assert_eq!(ISOLATED_SHELF.held(), 1_920_000);

                    // Two 2 MiB buffers in flight respect the 256 MiB pool bound.
                    let second_tensor =
                        ArrayD::from_shape_vec(IxDyn(&[1, 480_000]), vec![0.25_f32; 480_000])
                            .unwrap();
                    let out_two = EncoderInput::F32(second_tensor)
                        .into_bytes_as(EncoderDtype::Float32)
                        .unwrap();
                    assert_eq!(take_direct_copy_empty_calls(), expected_calls);
                    assert_eq!(out_two.len(), 1_920_000);
                    assert_eq!(out_two.capacity(), 2_097_152);

                    // Fill the shared bound, then recycle two in-flight buffers.
                    for _ in 0..127 {
                        buffer_pool::recycle(Vec::with_capacity(2_097_152));
                    }
                    assert_eq!(ISOLATED_POOL.held(), 266_338_304);
                    buffer_pool::recycle(out);
                    assert_eq!(ISOLATED_POOL.held(), 268_435_456);
                    buffer_pool::recycle(out_two);
                    assert_eq!(ISOLATED_POOL.held(), 268_435_456);

                    let _ = ISOLATED_POOL.trim_if_quiet() + ISOLATED_POOL.trim_if_quiet();
                    let _ = scratch::trim_shelf_if_quiet() + scratch::trim_shelf_if_quiet();
                    assert_eq!(ISOLATED_POOL.held(), 0);
                    assert_eq!(ISOLATED_SHELF.held(), 0);

                    // Floor boundary: one float under stays unpooled; exact floor reuses.
                    let below =
                        ArrayD::from_shape_vec(IxDyn(&[65_535]), vec![1.5_f32; 65_535]).unwrap();
                    let below_bytes = EncoderInput::F32(below)
                        .into_bytes_as(EncoderDtype::Float32)
                        .unwrap();
                    assert_eq!(take_direct_copy_empty_calls(), expected_calls);
                    assert_eq!(below_bytes.len(), 262_140);
                    assert_eq!(below_bytes.capacity(), 262_140);
                    buffer_pool::recycle(below_bytes);
                    assert_eq!(ISOLATED_POOL.held(), 0);

                    let floor_buf = vec![0xA5_u8; 262_144];
                    let floor_ptr = floor_buf.as_ptr();
                    buffer_pool::recycle(floor_buf);
                    assert_eq!(ISOLATED_POOL.held(), 262_144);
                    let floor_samples: Vec<f32> = (0..65_536)
                        .map(|i| ((i % 251) as f32 - 125.0) * 0.031_25)
                        .collect();
                    let expected_floor: Vec<u8> =
                        floor_samples.iter().flat_map(|v| v.to_le_bytes()).collect();
                    let at_floor = ArrayD::from_shape_vec(IxDyn(&[65_536]), floor_samples).unwrap();
                    let floor_bytes = EncoderInput::F32(at_floor)
                        .into_bytes_as(EncoderDtype::Float32)
                        .unwrap();
                    assert_eq!(take_direct_copy_empty_calls(), expected_calls);
                    assert_eq!(floor_bytes.as_ptr(), floor_ptr);
                    assert_eq!(floor_bytes.len(), 262_144);
                    assert_eq!(floor_bytes.capacity(), 262_144);
                    assert_eq!(floor_bytes, expected_floor);
                    assert_eq!(ISOLATED_POOL.held(), 0);
                });
            });
        })
        .join()
        .unwrap();
    }

    #[test]
    fn direct_copy_gates_cover_pooled_arms_layouts_wire_errors_and_other_dtypes() {
        static ISOLATED_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        let norm = PixelNorm {
            scale: 1.0,
            offset: [0.0; 3],
            divisor: [1.0; 3],
            channel_block: 1,
        };
        let f32_calls = usize::from(cfg!(target_endian = "little"));
        buffer_pool::with_pool(&ISOLATED_POOL, || {
            let _ = ISOLATED_POOL.trim_if_quiet() + ISOLATED_POOL.trim_if_quiet();

            // Transposed and strided F32 views take the direct road and match row-major bytes.
            let raw: Vec<f32> = (0..24).map(|i| i as f32 * 0.5 - 3.0).collect();
            let base = Array::from_shape_vec((4, 6), raw.clone())
                .unwrap()
                .into_dyn();
            let transposed = base.view().reversed_axes();
            assert!(transposed.as_slice().is_none());
            let raw_slice = raw.as_slice();
            let expected_t: Vec<u8> = (0..6)
                .flat_map(|c| (0..4).map(move |r| raw_slice[r * 6 + c]))
                .flat_map(f32::to_le_bytes)
                .collect();
            let view = EncoderInputView::F32(transposed);
            take_direct_copy_empty_calls();
            let direct_t = view.try_write_as(EncoderDtype::Float32).unwrap();
            assert_eq!(take_direct_copy_empty_calls(), f32_calls);
            assert_eq!(direct_t, expected_t);

            let strided = base.slice(ndarray::s![..;2, ..;2]).into_dyn();
            assert!(strided.as_slice().is_none());
            let expected_s: Vec<u8> = [0_usize, 2]
                .into_iter()
                .flat_map(|r| {
                    [0_usize, 2, 4]
                        .into_iter()
                        .map(move |c| raw_slice[r * 6 + c])
                })
                .flat_map(f32::to_le_bytes)
                .collect();
            let direct_s = EncoderInputView::F32(strided)
                .try_write_as(EncoderDtype::Float32)
                .unwrap();
            assert_eq!(take_direct_copy_empty_calls(), f32_calls);
            assert_eq!(direct_s, expected_s);

            // Non-Float32 conversions fall through to the general path.
            let bf16 = view.try_write_as(EncoderDtype::BFloat16).unwrap();
            assert_eq!(take_direct_copy_empty_calls(), 0);
            assert_eq!(bf16.len(), 48);

            // Same-dtype Wire at pooled size reuses a poisoned buffer.
            let wire_bytes: Vec<u8> = (0..262_144).map(|i| ((i * 29 + 7) % 251) as u8).collect();
            let poisoned_wire = vec![0xFF_u8; 262_144];
            let wire_ptr = poisoned_wire.as_ptr();
            buffer_pool::recycle(poisoned_wire);
            assert_eq!(ISOLATED_POOL.held(), 262_144);
            let ok_wire = EncoderInputView::Wire {
                bytes: &wire_bytes,
                dtype: EncoderDtype::BFloat16,
                shape: vec![256, 512],
                norm,
            };
            let copied_wire = ok_wire.try_write_as(EncoderDtype::BFloat16).unwrap();
            assert_eq!(take_direct_copy_empty_calls(), 1);
            assert_eq!(copied_wire.as_ptr(), wire_ptr);
            assert_eq!(copied_wire.len(), 262_144);
            assert_eq!(copied_wire, wire_bytes);
            assert_eq!(ISOLATED_POOL.held(), 0);

            // Mismatched Wire falls through to write_wire and recycles its pool buffer.
            let bad_wire = EncoderInputView::Wire {
                bytes: &wire_bytes[..10],
                dtype: EncoderDtype::BFloat16,
                shape: vec![2, 4],
                norm,
            };
            let err = bad_wire.try_write_as(EncoderDtype::BFloat16).unwrap_err();
            assert_eq!(take_direct_copy_empty_calls(), 0);
            assert_eq!(
                err,
                "wire holds 10 bytes, 16 needed for its shape in bfloat16"
            );

            buffer_pool::recycle(copied_wire);
            assert_eq!(ISOLATED_POOL.held(), 262_144);
            let bad_pooled_wire = EncoderInputView::Wire {
                bytes: &wire_bytes[..262_140],
                dtype: EncoderDtype::BFloat16,
                shape: vec![256, 512],
                norm,
            };
            let pooled_err = bad_pooled_wire
                .try_write_as(EncoderDtype::BFloat16)
                .unwrap_err();
            assert_eq!(take_direct_copy_empty_calls(), 0);
            assert_eq!(
                pooled_err,
                "wire holds 262140 bytes, 262144 needed for its shape in bfloat16"
            );
            assert_eq!(ISOLATED_POOL.held(), 262_144);

            // Equal-width 2-byte Wire conversions (bf16 <-> f16) must not enter direct copy.
            for (held, asked, expected_err) in [
                (
                    EncoderDtype::BFloat16,
                    EncoderDtype::Float16,
                    "encoder input holds bfloat16 wire values, which cannot be written as float16",
                ),
                (
                    EncoderDtype::Float16,
                    EncoderDtype::BFloat16,
                    "encoder input holds float16 wire values, which cannot be written as bfloat16",
                ),
            ] {
                let cross_wire = EncoderInputView::Wire {
                    bytes: &wire_bytes,
                    dtype: held,
                    shape: vec![256, 512],
                    norm,
                };
                let cross_err = cross_wire.try_write_as(asked).unwrap_err();
                assert_eq!(take_direct_copy_empty_calls(), 0);
                assert_eq!(cross_err, expected_err);
                assert_eq!(ISOLATED_POOL.held(), 262_144);
            }

            // Transposed U8 view at pooled size reuses a poisoned buffer.
            let u8_raw: Vec<u8> = (0..262_144).map(|i| ((i * 19 + 5) % 251) as u8).collect();
            let u8_arr = Array::from_shape_vec((256, 1024), u8_raw.clone())
                .unwrap()
                .into_dyn();
            let u8_t = u8_arr.view().reversed_axes();
            assert!(u8_t.as_slice().is_none());
            let u8_slice_ref = u8_raw.as_slice();
            let expected_u8_t: Vec<u8> = (0..1024)
                .flat_map(|c| (0..256).map(move |r| u8_slice_ref[r * 1024 + c]))
                .collect();
            let u8_view = EncoderInputView::U8 {
                patches: u8_t,
                norm,
            };
            let u8_direct = u8_view.try_write_as(EncoderDtype::Uint8).unwrap();
            assert_eq!(take_direct_copy_empty_calls(), 1);
            assert_eq!(u8_direct.as_ptr(), wire_ptr);
            assert_eq!(u8_direct.len(), 262_144);
            assert_eq!(u8_direct, expected_u8_t);
            assert_eq!(ISOLATED_POOL.held(), 0);

            // Sliced U8 at pooled size reuses a poisoned buffer and recycles its backing.
            let poisoned_slice = vec![0xFF_u8; 262_144];
            let slice_ptr = poisoned_slice.as_ptr();
            buffer_pool::recycle(poisoned_slice);
            assert_eq!(ISOLATED_POOL.held(), 262_144);
            let mut backing = Vec::with_capacity(524_288);
            backing.extend((0..262_160).map(|i| ((i * 37 + 11) % 251) as u8));
            let expected_sliced = backing[16..].to_vec();
            let backing_arr = Array::from_shape_vec((16_385, 16), backing)
                .unwrap()
                .into_dyn();
            let sliced = backing_arr.slice_move(ndarray::s![1.., ..]).into_dyn();
            take_u8_road_counts();
            let u8_slice = EncoderInput::U8 {
                patches: sliced,
                norm,
            }
            .into_bytes_as(EncoderDtype::Uint8)
            .unwrap();
            assert_eq!(take_u8_road_counts(), (0, 1));
            assert_eq!(take_direct_copy_empty_calls(), 1);
            assert_eq!(u8_slice.as_ptr(), slice_ptr);
            assert_eq!(u8_slice.len(), 262_144);
            assert_eq!(u8_slice, expected_sliced);
            assert_eq!(ISOLATED_POOL.held(), 524_288);

            // Empty F32 tensor returns an empty zero-capacity buffer.
            let empty = ArrayD::from_shape_vec(IxDyn(&[0, 4]), Vec::<f32>::new()).unwrap();
            let empty_out = EncoderInput::F32(empty)
                .into_bytes_as(EncoderDtype::Float32)
                .unwrap();
            assert_eq!(take_direct_copy_empty_calls(), f32_calls);
            assert_eq!((empty_out.len(), empty_out.capacity()), (0, 0));

            let _ = ISOLATED_POOL.trim_if_quiet() + ISOLATED_POOL.trim_if_quiet();
            assert_eq!(ISOLATED_POOL.held(), 0);
        });
    }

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

    #[test]
    fn pixel_bytes_write_the_per_element_normalization_for_every_byte_and_channel() {
        let into_bytes = (1.0_f64 / (1.0 / 255.0)) as f32;
        let norms = [
            PixelNorm {
                scale: 1.0,
                offset: [0.5_f64 as f32 * into_bytes; 3],
                divisor: [0.5_f64 as f32 * into_bytes; 3],
                channel_block: 512,
            },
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
            PixelNorm {
                scale: (1.0_f64 / 255.0) as f32,
                offset: [0.0; 3],
                divisor: [1.0; 3],
                channel_block: 17,
            },
            PixelNorm {
                scale: 1.0,
                offset: [0.5, 0.4, 0.3],
                divisor: [0.25, 0.2, 0.3],
                channel_block: 7,
            },
        ];
        for norm in norms {
            let block = norm.channel_block;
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
                let rounded: Vec<f32> = patches
                    .as_f32()
                    .iter()
                    .map(|value| f16_bits_to_f32(f32_to_f16_bits(*value)))
                    .collect();
                assert_eq!(wire.as_f32().as_slice().unwrap(), &rounded[..]);
            }
            if dtype == EncoderDtype::Float32 {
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
        let empty = wire(Vec::new(), EncoderDtype::BFloat16, &[2, 0]);
        assert_eq!(empty.slice_axis0(1, 1).unwrap().shape(), &[1, 0]);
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

    /// Pins `write_u8` on `Float16` against scalar `write_u16` across dirty buffers, unaligned
    /// tails, non-standard layouts, and non-reproducing norms.
    #[test]
    fn write_u8_float16_matches_scalar_table_across_tails_layouts_and_norms() {
        let into_bytes = (1.0_f64 / (1.0 / 255.0)) as f32;
        let clip_norm = PixelNorm {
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
        };
        let clip_table = clip_norm.table_u16(f32_to_f16_bits);

        assert_eq!(
            pixel_convert::F16Formula::for_norm(&clip_norm).is_some(),
            f16c_kernel_runs(),
            "CLIP norm must select F16Formula iff runtime AVX2+F16C dispatch is active"
        );

        // Unaligned channel blocks, zero-sided tensors, and < 256 B vs >= 256 B slices.
        for (block, n) in [
            (1usize, 3usize),
            (7, 21),
            (8, 24),
            (9, 27),
            (15, 45),
            (85, 255),
            (16, 304),
            (17, 306),
            (31, 310),
            (32, 320),
            (33, 330),
            (63, 315),
            (64, 320),
            (65, 325),
            (255, 765),
            (256, 256),
            (257, 771),
        ] {
            let bytes: Vec<u8> = (0..n).map(|i| ((i * 131 + 17) & 0xff) as u8).collect();
            let bn = PixelNorm {
                channel_block: block,
                ..clip_norm
            };
            let patches = Array2::from_shape_vec((1, n), bytes.clone()).unwrap();
            let mut got = vec![0xA5u8; n * 2];
            let before = WRITE_U8_F16_FORMULA_CALLS.with(std::cell::Cell::get);
            write_u8(
                &patches.view().into_dyn(),
                &bn,
                n,
                EncoderDtype::Float16,
                &mut got,
            );
            let hits = WRITE_U8_F16_FORMULA_CALLS.with(std::cell::Cell::get) - before;
            if f16c_kernel_runs() {
                let want_hits = usize::from(n >= 256);
                assert_eq!(
                    hits, want_hits,
                    "write_u8 f16 formula road block={block} n={n}"
                );
            } else {
                assert_eq!(
                    hits, 0,
                    "no-F16C host must keep write_u8 f16 formula hits at 0"
                );
            }
            let mut want = vec![0x5Au8; n * 2];
            pixel_convert::write_u16(&mut want, &bytes, block, &clip_table);
            assert_eq!(got, want, "block={block} n={n}");
        }

        // Empty (zero-row and zero-column) tensors write zero bytes cleanly.
        for shape in [(0usize, 16usize), (4, 0)] {
            let empty = Array2::<u8>::zeros(shape);
            let mut got = Vec::new();
            write_u8(
                &empty.view().into_dyn(),
                &clip_norm,
                shape.1,
                EncoderDtype::Float16,
                &mut got,
            );
            assert!(got.is_empty());
        }

        // Non-standard (transposed) ndarray layout matches standard layout bit-for-bit.
        let flat: Vec<u8> = (0..(17 * 33))
            .map(|i| ((i * 73 + 5) & 0xff) as u8)
            .collect();
        let transposed = Array2::from_shape_vec((33, 17), flat)
            .unwrap()
            .reversed_axes();
        assert!(
            transposed.as_slice().is_none(),
            "must be non-standard layout"
        );
        let t_norm = PixelNorm {
            channel_block: 19,
            ..clip_norm
        };
        let t_input = EncoderInput::bytes(transposed.clone(), t_norm);
        let got = t_input.write_as(EncoderDtype::Float16);
        let std_bytes = transposed.as_standard_layout();
        let mut want = vec![0xA5u8; got.len()];
        pixel_convert::write_u16(&mut want, std_bytes.as_slice().unwrap(), 19, &clip_table);
        assert_eq!(got, want, "non-standard layout f16");

        // Non-reproducing norm declines F16Formula and matches scalar write_u16 bit-for-bit.
        let mismatch_norm = PixelNorm {
            scale: 1.0 / 255.0,
            offset: [0.2; 3],
            divisor: [0.003; 3],
            channel_block: 256,
        };
        assert!(
            pixel_convert::F16Formula::for_norm(&mismatch_norm).is_none(),
            "mismatch_norm must decline F16Formula"
        );
        let bytes: Vec<u8> = (0..768).map(|i| (i & 0xff) as u8).collect();
        let m_input = EncoderInput::bytes(
            Array2::from_shape_vec((1, 768), bytes.clone()).unwrap(),
            mismatch_norm,
        );
        let m_table = mismatch_norm.table_u16(f32_to_f16_bits);
        let mut want_m = vec![0xA5u8; 768 * 2];
        pixel_convert::write_u16(&mut want_m, &bytes, 256, &m_table);
        let before_m = WRITE_U8_F16_FORMULA_CALLS.with(std::cell::Cell::get);
        let got_m = m_input.write_as(EncoderDtype::Float16);
        assert_eq!(
            WRITE_U8_F16_FORMULA_CALLS.with(std::cell::Cell::get) - before_m,
            0,
            "mismatch_norm must not take write_u8 f16 formula road"
        );
        assert_eq!(got_m, want_m, "mismatch_norm must keep scalar f16 bits");
    }
}
