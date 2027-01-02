//! Nemotron VL / Omni (C-RADIO) image and video preprocessing, a port of the serving engine's
//! dynamic-resolution Nemotron-Omni image path (`DynamicResolutionImageTiler`).

#[cfg(all(
    target_arch = "x86_64",
    not(all(target_feature = "avx2", target_feature = "f16c"))
))]
use std::sync::OnceLock;
use std::{borrow::Cow, sync::Arc};

use image::DynamicImage;
use ndarray::{Array2, ArrayD, IxDyn};
use serde_json::{json, Value};

use crate::{
    buffer_pool,
    encoder_inputs::{
        f32_to_bf16_bits, write_floats, EncoderDtype, EncoderInput, ModelSpecificValue, PixelNorm,
    },
    media::video_max_decoded_bytes,
    pixel_convert::{StripWriter, WireWriter},
    types::{RgbFrameRef, VideoSamplingInfo},
    vision::{
        preprocessor_config::PreProcessorConfig,
        processor::{
            PreprocessedEncoderInputs, VideoClipOptions, VisionPreProcessor,
            VisionPreprocessingContext,
        },
        rgb_runs::RgbSplitter,
        scratch,
        transforms::{
            resize_bicubic_torch_aa_f32, rgb_bytes, torch_bicubic_source, TorchAaBicubicWeights,
            TorchAaScratch, TransformError,
        },
    },
};
#[cfg(any(
    test,
    all(
        target_arch = "x86_64",
        not(all(target_feature = "avx2", target_feature = "f16c"))
    )
))]
use crate::{
    encoder_inputs::{f16c_kernel_runs, f32_to_f16_bits},
    pixel_convert::F16Formula,
};

const PATCH_SIZE: usize = 16;
const MIN_NUM_PATCHES: usize = 1024;
const MAX_NUM_PATCHES: usize = 13312;
const VIDEO_TARGET_PATCHES: usize = 1024;
pub(crate) const VIDEO_TEMPORAL_PATCH_SIZE: usize = 2;
/// The 2x2 pixel shuffle needs an even patch grid.
const GRID_DIVISOR: usize = 2;
/// Tokens the engine keeps back from a request's image budget (`max_num_tokens_available`).
const BUDGET_RESERVED_TOKENS: usize = 4;
/// Rounds the engine's `compute_params` takes to fit a request's images in
/// their budget before it gives up.
const MAX_BUDGET_ROUNDS: usize = 10;

pub(crate) fn grid_tokens(rows: usize, cols: usize) -> usize {
    rows * cols / (GRID_DIVISOR * GRID_DIVISOR)
}
const CLIP_MEAN: [f64; 3] = [0.48145466, 0.4578275, 0.40821073];
const CLIP_STD: [f64; 3] = [0.26862954, 0.26130258, 0.27577711];
/// The engine's tile cap (`DEFAULT_NUM_TILES`).
const DEFAULT_MAX_NUM_TILES: usize = 12;
pub(crate) const DYNAMIC_IMAGE_SIDE_TENSORS: [&str; 3] =
    ["imgs_sizes", "num_tokens_per_image", "image_num_patches"];

fn same_config_value(actual: &Value, expected: &Value) -> bool {
    match (actual, expected) {
        (Value::Number(a), Value::Number(b)) => a.as_f64() == b.as_f64(),
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same_config_value(a, b))
        }
        _ => actual == expected,
    }
}

/// A geometry field a config lacks, or holds with a value the engine would refuse; each names the
/// field, as a JSON pointer into the model config or as a key of the processor config.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NemotronConfigError {
    Missing(&'static str),
    Invalid(&'static str),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoFrameSize {
    Square,
    Patches { patches: usize, keep_aspect: bool },
}

/// The checkpoint fields the engine's processor reads.
#[derive(Debug, Clone, PartialEq)]
pub struct NemotronGeometry {
    pub patch_size: usize,
    pub downsample_ratio: f64,
    pub image_size: usize,
    pub use_thumbnail: bool,
    pub norm_mean: [f64; 3],
    pub norm_std: [f64; 3],
    /// `None` tiles; a non-positive maximum is no maximum.
    pub dynamic: Option<(usize, usize)>,
    pub video_frame_size: VideoFrameSize,
    pub video_temporal_patch_size: usize,
    pub max_num_tiles: usize,
}

impl NemotronGeometry {
    /// Read the geometry from a model config.
    pub fn from_model_config(config: &Value) -> Result<Self, NemotronConfigError> {
        use NemotronConfigError::{Invalid, Missing};
        let field = |ptr: &'static str| config.pointer(ptr).filter(|v| !v.is_null());
        let number = |ptr| field(ptr).ok_or(Missing(ptr))?.as_f64().ok_or(Invalid(ptr));
        let count = |ptr| {
            number(ptr).and_then(|v| {
                (v >= 1.0 && v.fract() == 0.0)
                    .then_some(v as usize)
                    .ok_or(Invalid(ptr))
            })
        };
        let optional_count = |ptr| field(ptr).map(|_| count(ptr)).transpose();
        let flag = |ptr| field(ptr).and_then(Value::as_bool).unwrap_or(false);
        let triple = |ptr| {
            field(ptr)
                .ok_or(Missing(ptr))?
                .as_array()
                .and_then(|values| <[&Value; 3]>::try_from(values.iter().collect::<Vec<_>>()).ok())
                .and_then(|values| {
                    let [a, b, c] = values.map(Value::as_f64);
                    Some([a?, b?, c?])
                })
                .ok_or(Invalid(ptr))
        };

        let patch_size = count("/patch_size")?;
        let downsample_ratio = number("/downsample_ratio")?;
        if !(downsample_ratio > 0.0 && downsample_ratio <= 1.0) {
            return Err(Invalid("/downsample_ratio"));
        }
        // The engine picks dynamic resolution by the key's presence, and its
        // tiler takes no other shuffle than 2x2.
        let dynamic = match config.pointer("/vision_config/args/min_num_patches") {
            None => None,
            Some(_) if downsample_ratio != 0.5 => return Err(Invalid("/downsample_ratio")),
            Some(_) => {
                let max = match number("/vision_config/args/max_num_patches")? {
                    max if max <= 0.0 => usize::MAX,
                    max if max.fract() == 0.0 => max as usize,
                    _ => return Err(Invalid("/vision_config/args/max_num_patches")),
                };
                Some((count("/vision_config/args/min_num_patches")?, max))
            }
        };
        let target_patches = optional_count("/vision_config/video_target_num_patches")?;
        let target_size = optional_count("/vision_config/video_target_img_size")?;
        let video_frame_size = match (target_patches, target_size) {
            (Some(_), Some(_)) => return Err(Invalid("/vision_config/video_target_img_size")),
            (Some(patches), None) => Some(patches),
            (None, Some(size)) => Some(
                size.div_ceil(patch_size)
                    .checked_pow(2)
                    .ok_or(Invalid("/vision_config/video_target_img_size"))?,
            ),
            (None, None) => None,
        }
        .map_or(VideoFrameSize::Square, |patches| VideoFrameSize::Patches {
            patches,
            keep_aspect: flag("/vision_config/video_maintain_aspect_ratio"),
        });
        Ok(Self {
            patch_size,
            downsample_ratio,
            image_size: count("/force_image_size")?,
            use_thumbnail: flag("/use_thumbnail"),
            norm_mean: triple("/norm_mean")?,
            // The writer divides by the std as `f32`.
            norm_std: triple("/norm_std").and_then(|std| {
                let usable = |&v: &f64| (v as f32).is_finite() && v as f32 > 0.0;
                std.iter()
                    .all(usable)
                    .then_some(std)
                    .ok_or(Invalid("/norm_std"))
            })?,
            dynamic,
            video_frame_size,
            video_temporal_patch_size: optional_count("/vision_config/video_temporal_patch_size")?
                .unwrap_or(1),
            max_num_tiles: DEFAULT_MAX_NUM_TILES,
        })
    }

    /// Nemotron 3.5 Super VL sizes its video frames only in the processor config; a `null` there
    /// names nothing.
    pub fn with_preprocessor_config(
        mut self,
        config: &PreProcessorConfig,
    ) -> Result<Self, NemotronConfigError> {
        use NemotronConfigError::Invalid;
        let named = |key: &'static str| config.extra.get(key).filter(|v| !v.is_null());
        let count = |key: &'static str| match (named(key), config.extra_usize(key)) {
            (None, _) => Ok(None),
            (Some(_), Ok(Some(count))) if count >= 1 => Ok(Some(count)),
            _ => Err(Invalid(key)),
        };
        let keep_aspect = named("video_maintain_aspect_ratio")
            .map(|flag| flag.as_bool().ok_or(Invalid("video_maintain_aspect_ratio")))
            .transpose()?;
        let (own_patches, own_keep_aspect) = match self.video_frame_size {
            VideoFrameSize::Patches {
                patches,
                keep_aspect,
            } => (Some(patches), keep_aspect),
            VideoFrameSize::Square => (None, false),
        };
        if let Some(patches) = count("video_target_num_patches")?.or(own_patches) {
            self.video_frame_size = VideoFrameSize::Patches {
                patches,
                keep_aspect: keep_aspect.unwrap_or(own_keep_aspect),
            };
        }
        if let Some(max_num_tiles) = count("max_num_tiles")? {
            self.max_num_tiles = max_num_tiles;
        }
        Ok(self)
    }

    /// The pixel-shuffle factor per side, `round(1 / downsample_ratio)`; the patch grids are kept
    /// multiples of it.
    pub fn shuffle(&self) -> usize {
        (1.0 / self.downsample_ratio).round() as usize
    }

    /// Tokens of one `force_image_size` tile or square frame (`num_image_token`).
    pub fn tile_tokens(&self) -> usize {
        let side = self.image_size / self.patch_size;
        ((side * side) as f64 * self.downsample_ratio * self.downsample_ratio) as usize
    }

    /// Tokens of one video frame (one tubelet) of `rows x cols` patches.
    pub fn frame_tokens(&self, rows: usize, cols: usize) -> usize {
        match self.video_frame_size {
            VideoFrameSize::Square => self.tile_tokens(),
            VideoFrameSize::Patches { .. } => {
                (rows as f64 * self.downsample_ratio) as usize
                    * (cols as f64 * self.downsample_ratio) as usize
            }
        }
    }

    /// A short last tubelet is padded by the engine.
    pub fn tubelets(&self, frames: usize) -> usize {
        frames.div_ceil(self.video_temporal_patch_size.max(1))
    }
}

fn clip_len(frames: usize, frame_len: usize, max_bytes: usize) -> Result<usize, TransformError> {
    frames
        .checked_mul(frame_len)
        .filter(|len| {
            len.checked_mul(size_of::<f32>())
                .is_some_and(|bytes| bytes <= max_bytes)
        })
        .ok_or_else(|| {
            TransformError::ShapeError(format!(
                "a Nemotron-H Omni clip of {frames} frames of {frame_len} floats is past \
                 {max_bytes} bytes (SMG_VIDEO_MAX_DECODED_BYTES)"
            ))
        })
}

fn clip_storage(len: usize) -> Result<Vec<f32>, TransformError> {
    scratch::try_take_f32_cap(len).map_err(|error| {
        TransformError::ReserveRefused(format!(
            "cannot reserve a Nemotron-H Omni clip of {len} floats: {error}"
        ))
    })
}

fn float_storage(len: usize, what: impl FnOnce() -> String) -> Result<Vec<f32>, TransformError> {
    scratch::try_take_f32_cap(len).map_err(|error| {
        TransformError::ReserveRefused(format!("cannot reserve {}: {error}", what()))
    })
}

const NORM_BLOCK: usize = 16;
const _: () = assert!(PATCH_SIZE == NORM_BLOCK);
const PATCH_VALUES: usize = 3 * PATCH_SIZE * PATCH_SIZE;
const PATCH_BLOCKS: usize = PATCH_VALUES / NORM_BLOCK;

/// Normalizes as `(x / 255 - mean) / std` in the reference's `f32` op order; gathering the channel
/// first lets the block's divisions run as one vector block.
#[inline(always)]
fn normalized_block<T: Copy + Into<f32>>(
    pixels: &[[T; 3]],
    channel: usize,
    mean: f32,
    std: f32,
) -> [f32; NORM_BLOCK] {
    debug_assert_eq!(
        pixels.len(),
        NORM_BLOCK,
        "a short block would hand on -mean / std for each missing pixel"
    );
    let mut values = [0.0_f32; NORM_BLOCK];
    for (value, pixel) in values.iter_mut().zip(pixels) {
        *value = pixel[channel].into();
    }
    for value in &mut values {
        *value = (*value / 255.0 - mean) / std;
    }
    values
}

#[inline(always)]
fn strip_blocks(strip: &[u8], cols: usize, emit: &mut impl FnMut(usize, &[f32; NORM_BLOCK])) {
    let out_w = cols * PATCH_SIZE;
    let scale = CLIP_STD.map(|s| s as f32);
    let mean = CLIP_MEAN.map(|m| m as f32);
    let (pixels, _) = strip.as_chunks::<3>();
    for j in 0..cols {
        for c in 0..3 {
            let (mean, scale) = (mean[c], scale[c]);
            for dy in 0..PATCH_SIZE {
                let row = &pixels[dy * out_w + j * PATCH_SIZE..][..PATCH_SIZE];
                emit(c * PATCH_SIZE + dy, &normalized_block(row, c, mean, scale));
            }
        }
    }
}

struct WireRuns<'a> {
    runs: std::slice::ChunksExactMut<'a, u8>,
    patch: [[f32; NORM_BLOCK]; PATCH_BLOCKS],
    dtype: EncoderDtype,
    #[cfg(debug_assertions)]
    next: usize,
}

impl WireRuns<'_> {
    #[inline(always)]
    fn block(&mut self, place: usize, values: &[f32; NORM_BLOCK]) {
        #[cfg(debug_assertions)]
        {
            debug_assert_eq!(
                place, self.next,
                "a patch's blocks came out of their order: its run would be written with blocks \
                 of the patch before it"
            );
            self.next = (place + 1) % PATCH_BLOCKS;
        }
        debug_assert!(
            place < PATCH_BLOCKS,
            "a block at place {place} of a patch of {PATCH_BLOCKS}: it would be dropped"
        );
        if let Some(block) = self.patch.get_mut(place) {
            *block = *values;
        }
        if place == PATCH_BLOCKS - 1 {
            let run = self.runs.next();
            debug_assert!(
                run.is_some(),
                "a patch past the wire's runs: the walk strayed from the planned grids, and the \
                 patch would be dropped"
            );
            if let Some(run) = run {
                write_floats(run, self.patch.as_flattened(), self.dtype);
            }
        }
    }
}

struct PackedPlan {
    grids: Vec<(usize, usize)>,
    patches: usize,
    values: usize,
}

impl PackedPlan {
    fn of(grids: Vec<(usize, usize)>) -> Option<Self> {
        let patches = grids.iter().try_fold(0_usize, |sum, &(rows, cols)| {
            rows.checked_mul(cols)
                .and_then(|patches| sum.checked_add(patches))
        })?;
        let values = patches.checked_mul(PATCH_VALUES)?;
        Some(Self {
            grids,
            patches,
            values,
        })
    }

    fn floats(&self) -> Result<Vec<f32>, TransformError> {
        float_storage(self.values, || {
            format!("{} Nemotron-H Omni patches", self.patches)
        })
    }

    /// A pooled wire whose bytes are a previous request's until they are written.
    fn wire(&self, dtype: EncoderDtype) -> Result<Vec<u8>, TransformError> {
        let refused = |reason: &dyn std::fmt::Display| {
            TransformError::ReserveRefused(format!(
                "cannot reserve the wire of {} Nemotron-H Omni patches: {reason}",
                self.patches
            ))
        };
        let len = self
            .values
            .checked_mul(dtype.element_size())
            .ok_or_else(|| refused(&"its size overflows usize"))?;
        buffer_pool::try_take(len).map_err(|error| refused(&error))
    }
}

fn target_ratios(max_tiles: usize) -> Vec<(usize, usize)> {
    let mut ratios: Vec<_> = (1..=max_tiles)
        .flat_map(|columns| (1..=max_tiles / columns).map(move |rows| (columns, rows)))
        .collect();
    ratios.sort_by_key(|(columns, rows)| columns * rows);
    ratios
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Layout {
    Packed,
    Reference,
}

enum Resized<'a> {
    Bytes(&'a [u8]),
    Floats(Vec<f32>),
}

impl Resized<'_> {
    fn into_floats(self) -> Vec<f32> {
        match self {
            Self::Bytes(_) => Vec::new(),
            Self::Floats(floats) => floats,
        }
    }
}

fn kept_norm_candidates(mean: [f32; 3], std: [f32; 3]) -> [PixelNorm; 2] {
    let packed = PixelNorm {
        scale: 1.0,
        offset: mean.map(|m| m * 255.0),
        divisor: std.map(|s| s * 255.0),
        channel_block: PATCH_SIZE * PATCH_SIZE,
    };
    let scaled = PixelNorm {
        scale: 1.0 / 255.0,
        offset: mean,
        divisor: std,
        channel_block: PATCH_SIZE * PATCH_SIZE,
    };
    [packed, scaled]
}

/// Returns `None` where no [`PixelNorm`] reproduces the reference `bfloat16` words exactly, so the
/// caller keeps the `f32` normalization walk.
fn kept_bf16_writer(mean: [f64; 3], std: [f64; 3]) -> Option<WireWriter> {
    let mean = mean.map(|m| m as f32);
    let std = std.map(|s| s as f32);
    let reference: [[u16; 256]; 3] = std::array::from_fn(|channel| {
        std::array::from_fn(|value| {
            f32_to_bf16_bits((value as f32 / 255.0 - mean[channel]) / std[channel])
        })
    });
    for norm in kept_norm_candidates(mean, std) {
        let matches = norm
            .table_f32()
            .map(|channel| channel.map(f32_to_bf16_bits))
            == reference;
        if matches {
            return WireWriter::new(&norm, EncoderDtype::BFloat16);
        }
    }
    None
}

#[cfg(all(
    target_arch = "x86_64",
    not(all(target_feature = "avx2", target_feature = "f16c"))
))]
static KEPT_F16_DEFAULT: OnceLock<Option<F16Formula>> = OnceLock::new();

#[cfg(test)]
thread_local! {
    static F16_VERDICT_EVALS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static KEPT_F16_ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static RESIZED_F16_ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Returns `None` where no [`F16Formula`] reproduces all 768 reference `float16` words.
#[cfg(any(
    test,
    all(
        target_arch = "x86_64",
        not(all(target_feature = "avx2", target_feature = "f16c"))
    )
))]
fn kept_f16_formula(mean: [f64; 3], std: [f64; 3]) -> Option<F16Formula> {
    #[cfg(test)]
    F16_VERDICT_EVALS.set(F16_VERDICT_EVALS.get() + 1);
    let mean = mean.map(|m| m as f32);
    let std = std.map(|s| s as f32);
    let reference: [[u16; 256]; 3] = std::array::from_fn(|channel| {
        std::array::from_fn(|value| {
            f32_to_f16_bits((value as f32 / 255.0 - mean[channel]) / std[channel])
        })
    });
    for norm in kept_norm_candidates(mean, std) {
        let matches = norm.table_f32().map(|channel| channel.map(f32_to_f16_bits)) == reference;
        if matches {
            if let Some(formula) = F16Formula::for_norm(&norm) {
                return Some(formula);
            }
        }
    }
    None
}

#[cfg(all(
    target_arch = "x86_64",
    not(all(target_feature = "avx2", target_feature = "f16c"))
))]
#[inline(never)]
fn write_resized_f16_patches(
    raw: &[u8],
    weights: &TorchAaBicubicWeights,
    cols: usize,
    runs: &mut std::slice::ChunksExactMut<'_, u8>,
    planned_values: usize,
) -> Result<(), TransformError> {
    #[cfg(test)]
    RESIZED_F16_ENTRIES.set(RESIZED_F16_ENTRIES.get() + 1);
    let mut short = false;
    weights.resize_strips(raw, PATCH_SIZE, |strip: &[f32]| {
        if !avx2::write_resized_f16_strip(strip, cols, runs) {
            short = true;
        }
    })?;
    if short {
        return Err(TransformError::ShapeError(format!(
            "more Nemotron-H Omni patch values than the {planned_values} planned"
        )));
    }
    Ok(())
}

#[cfg(all(
    target_arch = "x86_64",
    not(all(target_feature = "avx2", target_feature = "f16c"))
))]
fn write_resized_f16_strip_scalar(
    strip: &[f32],
    cols: usize,
    runs: &mut std::slice::ChunksExactMut<'_, u8>,
) -> bool {
    const PLANE_BYTES: usize = PATCH_SIZE * PATCH_SIZE * 2;
    const ROW_BYTES: usize = PATCH_SIZE * 2;
    let out_w = cols * PATCH_SIZE;
    let (pixels, _) = strip.as_chunks::<3>();
    if pixels.len() < PATCH_SIZE * out_w {
        return false;
    }
    let mean = CLIP_MEAN.map(|m| m as f32);
    let std = CLIP_STD.map(|s| s as f32);
    for j in 0..cols {
        let Some(run) = runs.next() else {
            return false;
        };
        let Some((planes, _)) = run
            .get_mut(..3 * PLANE_BYTES)
            .map(|r| r.as_chunks_mut::<PLANE_BYTES>())
        else {
            return false;
        };
        for c in 0..3 {
            let (rows, _) = planes[c].as_chunks_mut::<ROW_BYTES>();
            for dy in 0..PATCH_SIZE {
                let row = &pixels[dy * out_w + j * PATCH_SIZE..][..PATCH_SIZE];
                let block = normalized_block(row, c, mean[c], std[c]);
                let (dst_words, _) = rows[dy].as_chunks_mut::<2>();
                for x in 0..PATCH_SIZE {
                    dst_words[x] = f32_to_f16_bits(block[x]).to_le_bytes();
                }
            }
        }
    }
    true
}

#[inline(never)]
fn write_kept_half_patches<W: StripWriter>(
    raw: &[u8],
    (width, height): (usize, usize),
    cols: usize,
    runs: &mut std::slice::ChunksExactMut<'_, u8>,
    writer: &W,
    planned_values: usize,
) -> Result<(), TransformError> {
    debug_assert_eq!(
        width,
        cols * PATCH_SIZE,
        "a kept image is its grid's width: its strips would be cut across patches"
    );
    debug_assert_eq!(
        height % PATCH_SIZE,
        0,
        "a kept image is its grid's height: its last rows would be left out of every patch"
    );
    torch_bicubic_source(raw, width, height)?;
    const PLANE_BYTES: usize = PATCH_SIZE * PATCH_SIZE * 2;
    let splitter = RgbSplitter::detect();
    let mut planes = [[0_u8; PATCH_SIZE * PATCH_SIZE]; 3];
    for strip in raw.chunks_exact(PATCH_SIZE * width * 3) {
        for j in 0..cols {
            let Some(run) = runs.next() else {
                return Err(TransformError::ShapeError(format!(
                    "more Nemotron-H Omni patch values than the {planned_values} planned"
                )));
            };
            debug_assert_eq!(run.len(), 3 * PLANE_BYTES);
            let first = j * PATCH_SIZE * 3;
            let end = ((PATCH_SIZE - 1) * width + (j + 1) * PATCH_SIZE) * 3;
            let [r, g, b] = &mut planes;
            splitter.split_rows(&strip[first..end], width, r, g, b, PATCH_SIZE);
            for (channel, (plane, dst)) in planes
                .iter()
                .zip(run.as_chunks_mut::<PLANE_BYTES>().0)
                .enumerate()
            {
                writer.write_run(dst, plane, channel);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
thread_local! {
    static KEPT_F32_ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static KEPT_F32_FUSED_AVX2_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn kept_f32_entries() -> usize {
    KEPT_F32_ENTRIES.get()
}

#[cfg(test)]
fn kept_f32_fused_avx2_calls() -> usize {
    KEPT_F32_FUSED_AVX2_CALLS.get()
}

#[cfg(test)]
fn kept_f32_avx2_runs() -> bool {
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
    {
        false
    }
}

const KEPT_F32_PLANE_BYTES: usize = PATCH_SIZE * PATCH_SIZE * 4;
const KEPT_F32_ROW_BYTES: usize = PATCH_SIZE * 4;

#[inline(always)]
fn kept_f32_strip_stride(strip: &[u8], cols: usize) -> Option<usize> {
    let row_bytes_in = cols.checked_mul(PATCH_SIZE * 3).filter(|&n| n > 0)?;
    let strip_bytes = row_bytes_in.checked_mul(PATCH_SIZE)?;
    (strip.len() == strip_bytes).then_some(row_bytes_in)
}

#[inline(always)]
fn kept_f32_patch_planes<'a>(
    runs: &mut std::slice::ChunksExactMut<'a, u8>,
) -> Option<[&'a mut [[u8; KEPT_F32_ROW_BYTES]; PATCH_SIZE]; 3]> {
    let run: &'a mut [u8; 3 * KEPT_F32_PLANE_BYTES] = runs.next()?.try_into().ok()?;
    let [p_r, p_g, p_b] = run
        .as_chunks_mut::<KEPT_F32_PLANE_BYTES>()
        .0
        .first_chunk_mut::<3>()?;
    let r = p_r
        .as_chunks_mut::<KEPT_F32_ROW_BYTES>()
        .0
        .first_chunk_mut::<PATCH_SIZE>()?;
    let g = p_g
        .as_chunks_mut::<KEPT_F32_ROW_BYTES>()
        .0
        .first_chunk_mut::<PATCH_SIZE>()?;
    let b = p_b
        .as_chunks_mut::<KEPT_F32_ROW_BYTES>()
        .0
        .first_chunk_mut::<PATCH_SIZE>()?;
    Some([r, g, b])
}

#[inline]
fn write_kept_f32_strip(
    strip: &[u8],
    cols: usize,
    mean: [f32; 3],
    std: [f32; 3],
    runs: &mut std::slice::ChunksExactMut<'_, u8>,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        avx2::write_kept_f32_strip(strip, cols, mean, std, runs)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        write_kept_f32_strip_scalar(strip, cols, mean, std, runs)
    }
}

fn write_kept_f32_strip_scalar(
    strip: &[u8],
    cols: usize,
    mean: [f32; 3],
    std: [f32; 3],
    runs: &mut std::slice::ChunksExactMut<'_, u8>,
) -> bool {
    let Some(row_bytes_in) = kept_f32_strip_stride(strip, cols) else {
        return false;
    };
    for j in 0..cols {
        let Some([r_rows, g_rows, b_rows]) = kept_f32_patch_planes(runs) else {
            return false;
        };
        let col_byte = j * PATCH_SIZE * 3;
        for (dy, row_in) in strip
            .chunks_exact(row_bytes_in)
            .take(PATCH_SIZE)
            .enumerate()
        {
            let Some(chunk) = row_in.get(col_byte..).and_then(|s| s.first_chunk::<48>()) else {
                return false;
            };
            let Some(px16) = chunk.as_chunks::<3>().0.first_chunk::<PATCH_SIZE>() else {
                return false;
            };
            for (c, dst_row) in [&mut r_rows[dy], &mut g_rows[dy], &mut b_rows[dy]]
                .into_iter()
                .enumerate()
            {
                let (m, s) = (mean[c], std[c]);
                let Some(dst_cells) = dst_row
                    .as_chunks_mut::<4>()
                    .0
                    .first_chunk_mut::<PATCH_SIZE>()
                else {
                    return false;
                };
                for i in 0..PATCH_SIZE {
                    dst_cells[i] = ((f32::from(px16[i][c]) / 255.0 - m) / s).to_le_bytes();
                }
            }
        }
    }
    true
}

#[inline(never)]
fn write_kept_f32_patches(
    raw: &[u8],
    (width, height): (usize, usize),
    cols: usize,
    runs: &mut std::slice::ChunksExactMut<'_, u8>,
    planned_values: usize,
) -> Result<(), TransformError> {
    #[cfg(test)]
    KEPT_F32_ENTRIES.set(KEPT_F32_ENTRIES.get() + 1);
    if width == 0 || width != cols.saturating_mul(PATCH_SIZE) || !height.is_multiple_of(PATCH_SIZE)
    {
        return Err(TransformError::ShapeError(format!(
            "kept Nemotron-H Omni grid {width}x{height} disagrees with {cols} patch columns"
        )));
    }
    let Some(strip_bytes) = width.checked_mul(PATCH_SIZE * 3) else {
        return Err(TransformError::ShapeError(format!(
            "kept Nemotron-H Omni strip width {width} overflows"
        )));
    };
    torch_bicubic_source(raw, width, height)?;
    let mean = CLIP_MEAN.map(|m| m as f32);
    let std = CLIP_STD.map(|s| s as f32);
    let mut off: usize = 0;
    while let Some(end) = off.checked_add(strip_bytes) {
        let Some(strip) = raw.get(off..end) else {
            break;
        };
        if !write_kept_f32_strip(strip, cols, mean, std, runs) {
            return Err(TransformError::ShapeError(format!(
                "more Nemotron-H Omni patch values than the {planned_values} planned"
            )));
        }
        off = end;
    }
    Ok(())
}

#[cfg(all(test, target_arch = "x86_64"))]
thread_local! {
    static RESIZED_F32_ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn resized_f32_entries() -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        RESIZED_F32_ENTRIES.get()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        0
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
fn write_resized_f32_patches(
    raw: &[u8],
    weights: &TorchAaBicubicWeights,
    cols: usize,
    runs: &mut std::slice::ChunksExactMut<'_, u8>,
    planned_values: usize,
) -> Result<(), TransformError> {
    #[cfg(test)]
    RESIZED_F32_ENTRIES.set(RESIZED_F32_ENTRIES.get() + 1);
    let mut short = false;
    weights.resize_strips(raw, PATCH_SIZE, |strip: &[f32]| {
        if !avx2::write_resized_f32_strip(strip, cols, runs) {
            short = true;
        }
    })?;
    if short {
        return Err(TransformError::ShapeError(format!(
            "more Nemotron-H Omni patch values than the {planned_values} planned"
        )));
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
fn write_resized_f32_strip_scalar(
    strip: &[f32],
    cols: usize,
    runs: &mut std::slice::ChunksExactMut<'_, u8>,
) -> bool {
    const PLANE_BYTES: usize = PATCH_SIZE * PATCH_SIZE * 4;
    const ROW_BYTES: usize = PATCH_SIZE * 4;
    let out_w = cols * PATCH_SIZE;
    let (pixels, _) = strip.as_chunks::<3>();
    if pixels.len() < PATCH_SIZE * out_w {
        return false;
    }
    let mean = CLIP_MEAN.map(|m| m as f32);
    let std = CLIP_STD.map(|s| s as f32);
    for j in 0..cols {
        let Some(run) = runs.next() else {
            return false;
        };
        let Some((planes, _)) = run
            .get_mut(..3 * PLANE_BYTES)
            .map(|r| r.as_chunks_mut::<PLANE_BYTES>())
        else {
            return false;
        };
        for (c, plane) in planes.iter_mut().enumerate() {
            for (dy, dst_row) in plane.as_chunks_mut::<ROW_BYTES>().0.iter_mut().enumerate() {
                let row = &pixels[dy * out_w + j * PATCH_SIZE..][..PATCH_SIZE];
                let block = normalized_block(row, c, mean[c], std[c]);
                for (dst, &v) in dst_row.as_chunks_mut::<4>().0.iter_mut().zip(&block) {
                    *dst = v.to_le_bytes();
                }
            }
        }
    }
    true
}

fn write_resized_f32_strip_floats_scalar(strip: &[f32], cols: usize, out: &mut Vec<f32>) -> bool {
    let Some(out_w) = cols.checked_mul(PATCH_SIZE) else {
        return false;
    };
    let Some(needed) = PATCH_SIZE.checked_mul(out_w) else {
        return false;
    };
    let (pixels, _) = strip.as_chunks::<3>();
    if pixels.len() < needed {
        return false;
    }
    let mean = CLIP_MEAN.map(|m| m as f32);
    let scale = CLIP_STD.map(|s| s as f32);
    for j in 0..cols {
        for c in 0..3 {
            let (mean, scale) = (mean[c], scale[c]);
            for dy in 0..PATCH_SIZE {
                let row = &pixels[dy * out_w + j * PATCH_SIZE..][..PATCH_SIZE];
                out.extend_from_slice(&normalized_block(row, c, mean, scale));
            }
        }
    }
    true
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct VideoPatchPlan {
    width: u32,
    height: u32,
    rows: usize,
    cols: usize,
    len: usize,
    kept: bool,
}

#[cfg(all(test, target_arch = "x86_64"))]
thread_local! {
    static RESIZED_BF16_ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn resized_bf16_entries() -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        RESIZED_BF16_ENTRIES.get()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        0
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
fn write_resized_bf16_patches(
    raw: &[u8],
    weights: &TorchAaBicubicWeights,
    cols: usize,
    runs: &mut std::slice::ChunksExactMut<'_, u8>,
    planned_values: usize,
) -> Result<(), TransformError> {
    #[cfg(test)]
    RESIZED_BF16_ENTRIES.set(RESIZED_BF16_ENTRIES.get() + 1);
    let mut short = false;
    weights.resize_strips(raw, PATCH_SIZE, |strip: &[f32]| {
        if !avx2::write_resized_bf16_strip(strip, cols, runs) {
            short = true;
        }
    })?;
    if short {
        return Err(TransformError::ShapeError(format!(
            "more Nemotron-H Omni patch values than the {planned_values} planned"
        )));
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
fn write_resized_bf16_strip_scalar(
    strip: &[f32],
    cols: usize,
    runs: &mut std::slice::ChunksExactMut<'_, u8>,
) -> bool {
    const PLANE_BYTES: usize = PATCH_SIZE * PATCH_SIZE * 2;
    const ROW_BYTES: usize = PATCH_SIZE * 2;
    let out_w = cols * PATCH_SIZE;
    let (pixels, _) = strip.as_chunks::<3>();
    if pixels.len() < PATCH_SIZE * out_w {
        return false;
    }
    let mean = CLIP_MEAN.map(|m| m as f32);
    let std = CLIP_STD.map(|s| s as f32);
    for j in 0..cols {
        let Some(run) = runs.next() else {
            return false;
        };
        let Some((planes, _)) = run
            .get_mut(..3 * PLANE_BYTES)
            .map(|r| r.as_chunks_mut::<PLANE_BYTES>())
        else {
            return false;
        };
        for (c, plane) in planes.iter_mut().enumerate() {
            for (dy, dst_row) in plane.as_chunks_mut::<ROW_BYTES>().0.iter_mut().enumerate() {
                let row = &pixels[dy * out_w + j * PATCH_SIZE..][..PATCH_SIZE];
                let block = normalized_block(row, c, mean[c], std[c]);
                for (dst, &v) in dst_row.as_chunks_mut::<2>().0.iter_mut().zip(&block) {
                    *dst = f32_to_bf16_bits(v).to_le_bytes();
                }
            }
        }
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[cfg_attr(
    target_feature = "avx2",
    expect(
        dead_code,
        reason = "a build with AVX2 enabled globally runs the plain path via kernel_or_plain!"
    )
)]
mod avx2 {
    use core::arch::x86_64::{
        __m128i, __m256, __m256i, _mm256_add_epi32, _mm256_and_si256, _mm256_castps_si256,
        _mm256_cvtepi32_ps, _mm256_cvtepu8_epi32, _mm256_div_ps, _mm256_packus_epi32,
        _mm256_permute2f128_ps, _mm256_permute4x64_epi64, _mm256_set1_epi32, _mm256_set1_ps,
        _mm256_shuffle_ps, _mm256_srli_epi32, _mm256_sub_ps, _mm_srli_si128,
    };

    use super::{CLIP_MEAN, CLIP_STD, PATCH_SIZE};
    use crate::vision::rgb_runs::avx2::deinterleave16;

    #[multiversion::multiversion(targets("x86_64+avx2"))]
    pub(super) fn write_resized_bf16_strip(
        strip: &[f32],
        cols: usize,
        runs: &mut std::slice::ChunksExactMut<'_, u8>,
    ) -> bool {
        crate::vision::rgb_runs::avx2::kernel_or_plain!(
            write_resized_bf16_strip_avx2(strip, cols, runs),
            super::write_resized_bf16_strip_scalar(strip, cols, runs)
        )
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn deinterleave_8_rgb_avx2(half: &[[f32; 3]; 8]) -> [__m256; 3] {
        let [v0, v1, v2]: [__m256; 3] = bytemuck::must_cast(*half);
        let p0 = _mm256_permute2f128_ps::<0x30>(v0, v1);
        let p1 = _mm256_permute2f128_ps::<0x21>(v0, v2);
        let p2 = _mm256_permute2f128_ps::<0x30>(v1, v2);
        let t0 = _mm256_shuffle_ps::<0b10_01_11_10>(p1, p2);
        let t1 = _mm256_shuffle_ps::<0b01_00_10_01>(p0, p1);
        [
            _mm256_shuffle_ps::<0b10_00_11_00>(p0, t0),
            _mm256_shuffle_ps::<0b11_01_10_00>(t1, t0),
            _mm256_shuffle_ps::<0b11_00_11_01>(t1, p2),
        ]
    }

    /// The shift is logical so every lane lies in `0..=0xFFFF` and `_mm256_packus_epi32` is
    /// lossless; an arithmetic shift would saturate negative values to 0.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn norm_to_bf16_u32_avx2(chans: [__m256; 3]) -> [__m256i; 3] {
        let inv_scale = _mm256_set1_ps(255.0);
        let c7fff = _mm256_set1_epi32(0x7fff);
        let ones = _mm256_set1_epi32(1);
        let mean = CLIP_MEAN.map(|m| _mm256_set1_ps(m as f32));
        let std = CLIP_STD.map(|s| _mm256_set1_ps(s as f32));
        let s0 = _mm256_div_ps(chans[0], inv_scale);
        let s1 = _mm256_div_ps(chans[1], inv_scale);
        let s2 = _mm256_div_ps(chans[2], inv_scale);
        let n0 = _mm256_div_ps(_mm256_sub_ps(s0, mean[0]), std[0]);
        let n1 = _mm256_div_ps(_mm256_sub_ps(s1, mean[1]), std[1]);
        let n2 = _mm256_div_ps(_mm256_sub_ps(s2, mean[2]), std[2]);
        [n0, n1, n2].map(|n| {
            let bits = _mm256_castps_si256(n);
            let bias =
                _mm256_add_epi32(c7fff, _mm256_and_si256(_mm256_srli_epi32::<16>(bits), ones));
            _mm256_srli_epi32::<16>(_mm256_add_epi32(bits, bias))
        })
    }

    #[target_feature(enable = "avx2")]
    fn write_resized_bf16_strip_avx2(
        strip: &[f32],
        cols: usize,
        runs: &mut std::slice::ChunksExactMut<'_, u8>,
    ) -> bool {
        const PLANE_BYTES: usize = PATCH_SIZE * PATCH_SIZE * 2;
        const ROW_BYTES: usize = PATCH_SIZE * 2;
        let out_w = cols * PATCH_SIZE;
        let (pixels, _) = strip.as_chunks::<3>();
        let Some(pixels) = pixels.get(..PATCH_SIZE * out_w) else {
            return false;
        };

        for j in 0..cols {
            let Some(run) = runs.next() else {
                return false;
            };
            let Some([p_r, p_g, p_b]) = run
                .get_mut(..3 * PLANE_BYTES)
                .and_then(|r| r.as_chunks_mut::<PLANE_BYTES>().0.first_chunk_mut::<3>())
            else {
                return false;
            };
            let (r_rows, _) = p_r.as_chunks_mut::<ROW_BYTES>();
            let (g_rows, _) = p_g.as_chunks_mut::<ROW_BYTES>();
            let (b_rows, _) = p_b.as_chunks_mut::<ROW_BYTES>();
            let col_off = j * PATCH_SIZE;
            for (dy, ((dst_r, dst_g), dst_b)) in r_rows
                .iter_mut()
                .zip(g_rows.iter_mut())
                .zip(b_rows.iter_mut())
                .enumerate()
            {
                let row_start = dy * out_w + col_off;
                let Some([h0, h1]) = pixels
                    .get(row_start..row_start + PATCH_SIZE)
                    .and_then(|r| r.as_chunks::<8>().0.first_chunk::<2>())
                else {
                    return false;
                };
                let lo = norm_to_bf16_u32_avx2(deinterleave_8_rgb_avx2(h0));
                let hi = norm_to_bf16_u32_avx2(deinterleave_8_rgb_avx2(h1));
                *dst_r = bytemuck::must_cast(_mm256_permute4x64_epi64::<0xD8>(
                    _mm256_packus_epi32(lo[0], hi[0]),
                ));
                *dst_g = bytemuck::must_cast(_mm256_permute4x64_epi64::<0xD8>(
                    _mm256_packus_epi32(lo[1], hi[1]),
                ));
                *dst_b = bytemuck::must_cast(_mm256_permute4x64_epi64::<0xD8>(
                    _mm256_packus_epi32(lo[2], hi[2]),
                ));
            }
        }
        true
    }

    #[multiversion::multiversion(targets("x86_64+avx2"))]
    pub(super) fn write_kept_f32_strip(
        strip: &[u8],
        cols: usize,
        mean: [f32; 3],
        std: [f32; 3],
        runs: &mut std::slice::ChunksExactMut<'_, u8>,
    ) -> bool {
        crate::vision::rgb_runs::avx2::kernel_or_plain!(
            write_kept_f32_strip_avx2(strip, cols, mean, std, runs),
            super::write_kept_f32_strip_scalar(strip, cols, mean, std, runs)
        )
    }

    /// Keeps exact `(v / 255.0 - mean) / std` divisions because reciprocal and FMA forms change
    /// `f32` bits on CLIP normalization; `float16` stays on `write_kept_half_patches` (bandwidth-bound).
    #[target_feature(enable = "avx2")]
    fn write_kept_f32_strip_avx2(
        strip: &[u8],
        cols: usize,
        mean: [f32; 3],
        std: [f32; 3],
        runs: &mut std::slice::ChunksExactMut<'_, u8>,
    ) -> bool {
        #[cfg(test)]
        super::KEPT_F32_FUSED_AVX2_CALLS.set(super::KEPT_F32_FUSED_AVX2_CALLS.get() + 1);
        let Some(row_bytes_in) = super::kept_f32_strip_stride(strip, cols) else {
            return false;
        };
        let byte_max = _mm256_set1_ps(255.0);
        let vmean = [
            _mm256_set1_ps(mean[0]),
            _mm256_set1_ps(mean[1]),
            _mm256_set1_ps(mean[2]),
        ];
        let vstd = [
            _mm256_set1_ps(std[0]),
            _mm256_set1_ps(std[1]),
            _mm256_set1_ps(std[2]),
        ];
        for j in 0..cols {
            let Some([r_rows, g_rows, b_rows]) = super::kept_f32_patch_planes(runs) else {
                return false;
            };
            let col_byte = j * PATCH_SIZE * 3;
            for (dy, row_in) in strip
                .chunks_exact(row_bytes_in)
                .take(PATCH_SIZE)
                .enumerate()
            {
                let Some(chunk) = row_in.get(col_byte..).and_then(|s| s.first_chunk::<48>()) else {
                    return false;
                };
                let [r, g, b] = deinterleave16(*chunk);
                for (c, (chan, dst_row)) in [
                    (r, &mut r_rows[dy]),
                    (g, &mut g_rows[dy]),
                    (b, &mut b_rows[dy]),
                ]
                .into_iter()
                .enumerate()
                {
                    let raw: __m128i = bytemuck::must_cast(chan);
                    let lo = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(raw));
                    let hi = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(raw)));
                    let n0 = _mm256_div_ps(
                        _mm256_sub_ps(_mm256_div_ps(lo, byte_max), vmean[c]),
                        vstd[c],
                    );
                    let n1 = _mm256_div_ps(
                        _mm256_sub_ps(_mm256_div_ps(hi, byte_max), vmean[c]),
                        vstd[c],
                    );
                    let (d0, d1) = dst_row.split_at_mut(32);
                    d0.copy_from_slice(&bytemuck::must_cast::<__m256, [u8; 32]>(n0));
                    d1.copy_from_slice(&bytemuck::must_cast::<__m256, [u8; 32]>(n1));
                }
            }
        }
        true
    }

    #[multiversion::multiversion(targets("x86_64+avx2"))]
    pub(super) fn write_resized_f32_strip(
        strip: &[f32],
        cols: usize,
        runs: &mut std::slice::ChunksExactMut<'_, u8>,
    ) -> bool {
        crate::vision::rgb_runs::avx2::kernel_or_plain!(
            write_resized_f32_strip_avx2(strip, cols, runs),
            super::write_resized_f32_strip_scalar(strip, cols, runs)
        )
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn norm_to_f32_avx2(chans: [__m256; 3]) -> [__m256; 3] {
        let inv_scale = _mm256_set1_ps(255.0);
        let mean = CLIP_MEAN.map(|m| _mm256_set1_ps(m as f32));
        let std = CLIP_STD.map(|s| _mm256_set1_ps(s as f32));
        [
            _mm256_div_ps(
                _mm256_sub_ps(_mm256_div_ps(chans[0], inv_scale), mean[0]),
                std[0],
            ),
            _mm256_div_ps(
                _mm256_sub_ps(_mm256_div_ps(chans[1], inv_scale), mean[1]),
                std[1],
            ),
            _mm256_div_ps(
                _mm256_sub_ps(_mm256_div_ps(chans[2], inv_scale), mean[2]),
                std[2],
            ),
        ]
    }

    #[target_feature(enable = "avx2")]
    fn write_resized_f32_strip_avx2(
        strip: &[f32],
        cols: usize,
        runs: &mut std::slice::ChunksExactMut<'_, u8>,
    ) -> bool {
        const PLANE_BYTES: usize = PATCH_SIZE * PATCH_SIZE * 4;
        const ROW_BYTES: usize = PATCH_SIZE * 4;
        let out_w = cols * PATCH_SIZE;
        let (pixels, _) = strip.as_chunks::<3>();
        let Some(pixels) = pixels.get(..PATCH_SIZE * out_w) else {
            return false;
        };

        for j in 0..cols {
            let Some(run) = runs.next() else {
                return false;
            };
            let Some([p_r, p_g, p_b]) = run
                .get_mut(..3 * PLANE_BYTES)
                .and_then(|r| r.as_chunks_mut::<PLANE_BYTES>().0.first_chunk_mut::<3>())
            else {
                return false;
            };
            let (r_rows, _) = p_r.as_chunks_mut::<ROW_BYTES>();
            let (g_rows, _) = p_g.as_chunks_mut::<ROW_BYTES>();
            let (b_rows, _) = p_b.as_chunks_mut::<ROW_BYTES>();
            let col_off = j * PATCH_SIZE;
            for (dy, ((dst_r, dst_g), dst_b)) in r_rows
                .iter_mut()
                .zip(g_rows.iter_mut())
                .zip(b_rows.iter_mut())
                .enumerate()
            {
                let row_start = dy * out_w + col_off;
                let Some([h0, h1]) = pixels
                    .get(row_start..row_start + PATCH_SIZE)
                    .and_then(|r| r.as_chunks::<8>().0.first_chunk::<2>())
                else {
                    return false;
                };
                let lo = norm_to_f32_avx2(deinterleave_8_rgb_avx2(h0));
                let hi = norm_to_f32_avx2(deinterleave_8_rgb_avx2(h1));
                for (dst, (a, b)) in [dst_r, dst_g, dst_b]
                    .into_iter()
                    .zip(lo.into_iter().zip(hi))
                {
                    let (d0, d1) = dst.split_at_mut(32);
                    d0.copy_from_slice(&bytemuck::must_cast::<__m256, [u8; 32]>(a));
                    d1.copy_from_slice(&bytemuck::must_cast::<__m256, [u8; 32]>(b));
                }
            }
        }
        true
    }

    #[cfg(not(all(target_feature = "avx2", target_feature = "f16c")))]
    #[multiversion::multiversion(targets("x86_64+avx2+f16c"))]
    pub(super) fn write_resized_f16_strip(
        strip: &[f32],
        cols: usize,
        runs: &mut std::slice::ChunksExactMut<'_, u8>,
    ) -> bool {
        multiversion::target::match_target! {
            "x86_64+avx2+f16c" => write_resized_f16_strip_f16c(strip, cols, runs),
            _ => super::write_resized_f16_strip_scalar(strip, cols, runs),
        }
    }

    #[cfg(not(all(target_feature = "avx2", target_feature = "f16c")))]
    #[target_feature(enable = "avx2,f16c")]
    fn write_resized_f16_strip_f16c(
        strip: &[f32],
        cols: usize,
        runs: &mut std::slice::ChunksExactMut<'_, u8>,
    ) -> bool {
        use core::arch::x86_64::{
            _mm256_andnot_si256, _mm256_cmpgt_epi16, _mm256_cvtps_ph, _mm256_set1_epi16,
            _mm256_set_m128i, _MM_FROUND_TO_NEAREST_INT,
        };
        const PLANE_BYTES: usize = PATCH_SIZE * PATCH_SIZE * 2;
        const ROW_BYTES: usize = PATCH_SIZE * 2;
        let out_w = cols * PATCH_SIZE;
        let (pixels, _) = strip.as_chunks::<3>();
        let Some(pixels) = pixels.get(..PATCH_SIZE * out_w) else {
            return false;
        };
        let mask_abs = _mm256_set1_epi16(0x7fff);
        let inf_bits = _mm256_set1_epi16(0x7c00);
        let mask_payload = _mm256_set1_epi16(0x01ff);
        for j in 0..cols {
            let Some(run) = runs.next() else {
                return false;
            };
            let Some([p_r, p_g, p_b]) = run
                .get_mut(..3 * PLANE_BYTES)
                .and_then(|r| r.as_chunks_mut::<PLANE_BYTES>().0.first_chunk_mut::<3>())
            else {
                return false;
            };
            let (r_rows, _) = p_r.as_chunks_mut::<ROW_BYTES>();
            let (g_rows, _) = p_g.as_chunks_mut::<ROW_BYTES>();
            let (b_rows, _) = p_b.as_chunks_mut::<ROW_BYTES>();
            let col_off = j * PATCH_SIZE;
            for dy in 0..PATCH_SIZE {
                let row_start = dy * out_w + col_off;
                let Some([h0, h1]) = pixels
                    .get(row_start..row_start + PATCH_SIZE)
                    .and_then(|r| r.as_chunks::<8>().0.first_chunk::<2>())
                else {
                    return false;
                };
                let lo = norm_to_f32_avx2(deinterleave_8_rgb_avx2(h0));
                let hi = norm_to_f32_avx2(deinterleave_8_rgb_avx2(h1));
                let dsts = [&mut r_rows[dy], &mut g_rows[dy], &mut b_rows[dy]];
                for c in 0..3 {
                    let h_lo = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(lo[c]);
                    let h_hi = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(hi[c]);
                    let h = _mm256_set_m128i(h_hi, h_lo);
                    let is_nan = _mm256_cmpgt_epi16(_mm256_and_si256(h, mask_abs), inf_bits);
                    let h = _mm256_andnot_si256(_mm256_and_si256(is_nan, mask_payload), h);
                    *dsts[c] = bytemuck::must_cast(h);
                }
            }
        }
        true
    }

    #[multiversion::multiversion(targets("x86_64+avx2"))]
    pub(super) fn write_resized_f32_strip_floats(
        strip: &[f32],
        cols: usize,
        out: &mut Vec<f32>,
    ) -> bool {
        crate::vision::rgb_runs::avx2::kernel_or_plain!(
            write_resized_f32_strip_floats_avx2(strip, cols, out),
            super::write_resized_f32_strip_floats_scalar(strip, cols, out)
        )
    }

    #[target_feature(enable = "avx2")]
    fn write_resized_f32_strip_floats_avx2(strip: &[f32], cols: usize, out: &mut Vec<f32>) -> bool {
        let Some(out_w) = cols.checked_mul(PATCH_SIZE) else {
            return false;
        };
        let Some(needed) = PATCH_SIZE.checked_mul(out_w) else {
            return false;
        };
        let (pixels, _) = strip.as_chunks::<3>();
        let Some(pixels) = pixels.get(..needed) else {
            return false;
        };
        let mut patch = [[[0.0_f32; PATCH_SIZE]; PATCH_SIZE]; 3];
        for j in 0..cols {
            let col_off = j * PATCH_SIZE;
            for dy in 0..PATCH_SIZE {
                let row_start = dy * out_w + col_off;
                let Some([h0, h1]) = pixels
                    .get(row_start..row_start + PATCH_SIZE)
                    .and_then(|r| r.as_chunks::<8>().0.first_chunk::<2>())
                else {
                    return false;
                };
                let lo = norm_to_f32_avx2(deinterleave_8_rgb_avx2(h0));
                let hi = norm_to_f32_avx2(deinterleave_8_rgb_avx2(h1));
                patch[0][dy][..8].copy_from_slice(&bytemuck::must_cast::<__m256, [f32; 8]>(lo[0]));
                patch[0][dy][8..].copy_from_slice(&bytemuck::must_cast::<__m256, [f32; 8]>(hi[0]));
                patch[1][dy][..8].copy_from_slice(&bytemuck::must_cast::<__m256, [f32; 8]>(lo[1]));
                patch[1][dy][8..].copy_from_slice(&bytemuck::must_cast::<__m256, [f32; 8]>(hi[1]));
                patch[2][dy][..8].copy_from_slice(&bytemuck::must_cast::<__m256, [f32; 8]>(lo[2]));
                patch[2][dy][8..].copy_from_slice(&bytemuck::must_cast::<__m256, [f32; 8]>(hi[2]));
            }
            out.extend_from_slice(patch.as_flattened().as_flattened());
            #[cfg(all(test, not(target_feature = "avx2")))]
            super::tests::record_f32_strip_append();
        }
        true
    }
}

/// C-RADIO image and video preprocessor for the Nemotron VL / Omni family.
#[derive(Debug, Clone)]
pub struct NemotronOmniProcessor {
    geometry: NemotronGeometry,
    layout: Layout,
    kept_bf16: Option<Arc<WireWriter>>,
}

impl Default for NemotronOmniProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl NemotronOmniProcessor {
    /// Nemotron 3 Nano Omni in the packed layout; the write path is tuned for its 16-pixel patch,
    /// so the geometry is not a parameter.
    pub fn new() -> Self {
        let geometry = NemotronGeometry {
            patch_size: PATCH_SIZE,
            downsample_ratio: 0.5,
            image_size: 512,
            use_thumbnail: true,
            norm_mean: CLIP_MEAN,
            norm_std: CLIP_STD,
            dynamic: Some((MIN_NUM_PATCHES, MAX_NUM_PATCHES)),
            video_frame_size: VideoFrameSize::Patches {
                patches: VIDEO_TARGET_PATCHES,
                keep_aspect: true,
            },
            video_temporal_patch_size: VIDEO_TEMPORAL_PATCH_SIZE,
            max_num_tiles: DEFAULT_MAX_NUM_TILES,
        };
        let kept_bf16 = kept_bf16_writer(CLIP_MEAN, CLIP_STD).map(Arc::new);
        Self {
            geometry,
            layout: Layout::Packed,
            kept_bf16,
        }
    }

    /// The processor of a checkpoint's geometry, in the reference processor's output layout.
    pub fn reference(geometry: NemotronGeometry) -> Self {
        Self {
            geometry,
            layout: Layout::Reference,
            kept_bf16: None,
        }
    }

    pub(crate) fn mismatched_config_field(config: &Value) -> Option<&'static str> {
        [
            ("/patch_size", json!(PATCH_SIZE)),
            ("/downsample_ratio", json!(0.5)),
            ("/norm_mean", json!(CLIP_MEAN)),
            ("/norm_std", json!(CLIP_STD)),
            (
                "/vision_config/args/min_num_patches",
                json!(MIN_NUM_PATCHES),
            ),
            (
                "/vision_config/args/max_num_patches",
                json!(MAX_NUM_PATCHES),
            ),
            (
                "/vision_config/video_target_num_patches",
                json!(VIDEO_TARGET_PATCHES),
            ),
            (
                "/vision_config/video_temporal_patch_size",
                json!(VIDEO_TEMPORAL_PATCH_SIZE),
            ),
            ("/vision_config/video_maintain_aspect_ratio", json!(true)),
        ]
        .into_iter()
        .find(|(pointer, value)| {
            !config
                .pointer(pointer)
                .is_some_and(|actual| same_config_value(actual, value))
        })
        .map(|(pointer, _)| pointer)
        .or_else(|| {
            // The engine sizes video frames by exactly one of these two.
            let size = "/vision_config/video_target_img_size";
            config
                .pointer(size)
                .is_some_and(|v| !v.is_null())
                .then_some(size)
        })
    }

    /// `None` for a strip so thin it rounds to no patches, which the engine fails on too, or for a
    /// tiling geometry.
    pub(crate) fn plan_grid(&self, width: u32, height: u32) -> Option<(usize, usize)> {
        let (_, max) = self.geometry.dynamic?;
        self.plan_grid_within(width, height, max)
    }

    /// The minimum is enforced only above `budget`: an image whose budget is the minimum keeps the
    /// grid the budget scales it to, however small.
    fn plan_grid_within(&self, width: u32, height: u32, budget: usize) -> Option<(usize, usize)> {
        let (min, _) = self.geometry.dynamic?;
        let divisor = self.geometry.shuffle();
        let p = self.geometry.patch_size as f64;
        // Python's round() of `x + 0.5`: ties go to even.
        let closest_h = (f64::from(height) / p + 0.5).round_ties_even() as usize;
        let closest_w = (f64::from(width) / p + 0.5).round_ties_even() as usize;
        let factor = (budget as f64 / (closest_h * closest_w) as f64)
            .sqrt()
            .min(1.0);
        let mut rows = (factor * closest_h as f64).floor() as usize;
        let mut cols = (factor * closest_w as f64).floor() as usize;
        if rows * cols == 0 {
            return None;
        }
        if budget > min && rows * cols < min {
            let up = (min as f64 / (rows * cols) as f64).sqrt();
            rows = (up * rows as f64).ceil() as usize;
            cols = (up * cols as f64).ceil() as usize;
        }
        if !rows.is_multiple_of(divisor) {
            let rem = rows % divisor;
            rows = if (rows + divisor - rem) * cols <= budget {
                rows + divisor - rem
            } else {
                divisor.max(rows - rem)
            };
        }
        if !cols.is_multiple_of(divisor) {
            let rem = cols % divisor;
            cols = if rows * (cols + divisor - rem) <= budget {
                cols + divisor - rem
            } else {
                divisor.max(cols - rem)
            };
        }
        Some((rows, cols))
    }

    fn plan_grids(
        &self,
        sizes: &[(u32, u32)],
        token_budget: Option<usize>,
    ) -> Result<Vec<(usize, usize)>, TransformError> {
        let (min, max) = self.geometry.dynamic.ok_or_else(|| {
            TransformError::ShapeError("a tiling geometry plans no dynamic grids".to_string())
        })?;
        let grid = |&(width, height): &(u32, u32), budget| {
            self.plan_grid_within(width, height, budget).ok_or_else(|| {
                TransformError::ShapeError(format!(
                    "a {width}x{height} image is too thin for Nemotron-H Omni's patch grid"
                ))
            })
        };
        let Some(token_budget) = token_budget else {
            return sizes.iter().map(|size| grid(size, max)).collect();
        };
        let available = token_budget
            .saturating_sub(BUDGET_RESERVED_TOKENS)
            .saturating_mul(self.geometry.shuffle().pow(2))
            .max(min * sizes.len());
        let mut budgets = vec![available.clamp(min, max.max(min)); sizes.len()];
        for _ in 0..MAX_BUDGET_ROUNDS {
            let grids = sizes
                .iter()
                .zip(&budgets)
                .map(|(size, &budget)| grid(size, budget))
                .collect::<Result<Vec<_>, _>>()?;
            let used: usize = grids.iter().map(|(rows, cols)| rows * cols).sum();
            if used <= available {
                return Ok(grids);
            }
            let scale = available as f64 / used as f64;
            let scaled: Vec<usize> = grids
                .iter()
                .map(|(rows, cols)| (((rows * cols) as f64 * scale) as usize).max(min))
                .collect();
            // Shares that no longer shrink are stuck at the minimum.
            budgets = if scaled.iter().zip(&budgets).any(|(new, old)| new < old) {
                scaled
            } else {
                vec![min; sizes.len()]
            };
        }
        Err(TransformError::ShapeError(format!(
            "Nemotron-H Omni's images did not fit a {token_budget}-token budget in \
             {MAX_BUDGET_ROUNDS} rounds"
        )))
    }

    /// The `(columns, rows)` tile grid whose aspect is closest to the image's; of equally close
    /// grids, a later one wins when the image covers more than half its tiles.
    pub fn plan_tiles(&self, width: u32, height: u32) -> (usize, usize) {
        let aspect = f64::from(width) / f64::from(height);
        let area = f64::from(width) * f64::from(height);
        let side = self.geometry.image_size as f64;
        let mut best = (f64::INFINITY, (1, 1));
        for (columns, rows) in target_ratios(self.geometry.max_num_tiles) {
            let diff = (aspect - columns as f64 / rows as f64).abs();
            if diff < best.0
                || (diff == best.0 && area > 0.5 * side * side * (columns * rows) as f64)
            {
                best = (diff, (columns, rows));
            }
        }
        best.1
    }

    fn tile_count(&self, columns: usize, rows: usize) -> usize {
        let tiles = columns * rows;
        tiles + usize::from(self.geometry.use_thumbnail && tiles != 1)
    }

    /// The `(height, width)` in pixels a clip's frames are resized to
    /// (`get_video_target_size_and_feature_size`).
    pub fn plan_video_size(&self, width: u32, height: u32) -> (usize, usize) {
        let p = self.geometry.patch_size;
        let divisor = self.geometry.shuffle();
        match self.geometry.video_frame_size {
            VideoFrameSize::Square => (self.geometry.image_size, self.geometry.image_size),
            VideoFrameSize::Patches {
                patches,
                keep_aspect: false,
            } => {
                let side = divisor.max((patches as f64).sqrt() as usize / divisor * divisor);
                (side * p, side * p)
            }
            VideoFrameSize::Patches {
                patches,
                keep_aspect: true,
            } => {
                let target = patches as f64;
                let aspect = f64::from(width) / f64::from(height.max(1));
                let rows = ((target / aspect).sqrt().round_ties_even() as usize).max(1);
                let cols = ((target * aspect).sqrt().round_ties_even() as usize).max(1);
                let (rows_up, cols_up) = (
                    rows.next_multiple_of(divisor),
                    cols.next_multiple_of(divisor),
                );
                let (rows, cols) = if rows_up * cols_up <= patches {
                    (rows_up, cols_up)
                } else {
                    (
                        divisor.max(rows - rows % divisor),
                        divisor.max(cols - cols % divisor),
                    )
                };
                (rows * p, cols * p)
            }
        }
    }

    /// The image's RGB bytes with any transparency composited onto white the
    /// way the engine's loader does it: PIL's `paste` with the alpha as mask.
    fn rgb_on_white(image: &DynamicImage) -> (usize, usize, Cow<'_, [u8]>) {
        if !image.color().has_alpha() {
            return rgb_bytes(image);
        }
        let rgba = image
            .as_rgba8()
            .map_or_else(|| Cow::Owned(image.to_rgba8()), Cow::Borrowed);
        let (width, height) = (rgba.width() as usize, rgba.height() as usize);
        // The container may be longer than its pixels.
        let (pixels, _) = rgba.as_raw()[..4 * width * height].as_chunks::<4>();
        let out = pixels
            .iter()
            .map(|px| {
                let alpha = u32::from(px[3]);
                // PIL's BLEND: (255 * (255 - a) + c * a) / 255, rounded with its DIV255.
                [px[0], px[1], px[2]].map(|c| {
                    let v = 255 * (255 - alpha) + u32::from(c) * alpha + 128;
                    ((v + (v >> 8)) >> 8) as u8
                })
            })
            .collect::<Vec<[u8; 3]>>()
            .into_flattened();
        (width, height, Cow::Owned(out))
    }

    /// Torch's weights at an unchanged size are one tap of weight 1, so a kept image's bytes
    /// widened to `f32` are its resized values bit for bit.
    fn keeps_grid(width: u32, height: u32, rows: usize, cols: usize) -> bool {
        let p = PATCH_SIZE;
        width as usize == cols * p && height as usize == rows * p && width != 0 && height != 0
    }

    fn patch_weights(
        width: u32,
        height: u32,
        rows: usize,
        cols: usize,
    ) -> Result<TorchAaBicubicWeights, TransformError> {
        let p = PATCH_SIZE;
        TorchAaBicubicWeights::new(width, height, (cols * p) as u32, (rows * p) as u32)
    }

    fn grid_patches(
        raw: &[u8],
        weights: Option<&TorchAaBicubicWeights>,
        (width, height): (u32, u32),
        cols: usize,
        emit: impl FnMut(usize, &[f32; NORM_BLOCK]),
    ) -> Result<(), TransformError> {
        match weights {
            Some(weights) => Self::patches(raw, weights, cols, emit),
            None => Self::kept_patches(raw, (width as usize, height as usize), cols, emit),
        }
    }

    fn kept_patches(
        raw: &[u8],
        (width, height): (usize, usize),
        cols: usize,
        mut emit: impl FnMut(usize, &[f32; NORM_BLOCK]),
    ) -> Result<(), TransformError> {
        debug_assert_eq!(
            width,
            cols * PATCH_SIZE,
            "a kept image is its grid's width: its strips would be cut across patches"
        );
        debug_assert_eq!(
            height % PATCH_SIZE,
            0,
            "a kept image is its grid's height: its last rows would be left out of every patch"
        );
        torch_bicubic_source(raw, width, height)?;
        for strip in raw.chunks_exact(PATCH_SIZE * width * 3) {
            strip_blocks(strip, cols, &mut emit);
        }
        Ok(())
    }

    fn patches(
        raw: &[u8],
        weights: &TorchAaBicubicWeights,
        cols: usize,
        mut emit: impl FnMut(usize, &[f32; NORM_BLOCK]),
    ) -> Result<(), TransformError> {
        let p = PATCH_SIZE;
        let out_w = cols * p;
        let scale = CLIP_STD.map(|s| s as f32);
        let mean = CLIP_MEAN.map(|m| m as f32);
        // The closure is inlined into the resize so that its divisions compile to the instruction
        // set of the kernel that calls it.
        weights.resize_strips(
            raw,
            p,
            #[inline(always)]
            move |strip: &[f32]| {
                let (pixels, _) = strip.as_chunks::<3>();
                for j in 0..cols {
                    for c in 0..3 {
                        let (mean, scale) = (mean[c], scale[c]);
                        for dy in 0..PATCH_SIZE {
                            let row = &pixels[dy * out_w + j * PATCH_SIZE..][..PATCH_SIZE];
                            emit(c * PATCH_SIZE + dy, &normalized_block(row, c, mean, scale));
                        }
                    }
                }
            },
        )?;
        Ok(())
    }

    /// Validates the clip before any storage is reserved or weights built, so a refused clip
    /// allocates neither.
    fn validate_video_patches_clip(
        &self,
        frames: &[RgbFrameRef<'_>],
        max_bytes: usize,
    ) -> Result<VideoPatchPlan, TransformError> {
        let first = frames.first().ok_or(TransformError::EmptyBatch)?;
        if first.width == 0 || first.height == 0 {
            return Err(TransformError::ShapeError(format!(
                "a {}x{} video frame has no pixels",
                first.width, first.height
            )));
        }
        let (out_h, out_w) = self.plan_video_size(first.width, first.height);
        let (rows, cols) = (out_h / PATCH_SIZE, out_w / PATCH_SIZE);
        let frame_len = rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(PATCH_VALUES))
            .ok_or_else(|| {
                TransformError::ShapeError(format!(
                    "Nemotron-H Omni clip geometry {out_w}x{out_h} overflows"
                ))
            })?;
        let len = clip_len(frames.len(), frame_len, max_bytes)?;
        let kept = Self::keeps_grid(first.width, first.height, rows, cols);
        if !kept && (out_w == 0 || out_h == 0) {
            return Err(TransformError::ShapeError(format!(
                "torch bicubic RGB resize {}x{} -> {out_w}x{out_h} must be non-empty",
                first.width, first.height
            )));
        }
        for frame in frames {
            if (frame.width, frame.height) != (first.width, first.height) {
                return Err(TransformError::ShapeError(format!(
                    "Nemotron-H Omni video frames must share one size, got {}x{} and {}x{}",
                    first.width, first.height, frame.width, frame.height
                )));
            }
            torch_bicubic_source(frame.data, frame.width as usize, frame.height as usize)?;
        }
        Ok(VideoPatchPlan {
            width: first.width,
            height: first.height,
            rows,
            cols,
            len,
            kept,
        })
    }

    #[expect(
        clippy::expect_used,
        reason = "the patch buffer is sized from the grid it is reshaped by"
    )]
    fn video_patches(
        &self,
        frames: &[RgbFrameRef<'_>],
        max_bytes: usize,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        let plan = self.validate_video_patches_clip(frames, max_bytes)?;
        let (rows, cols) = (plan.rows, plan.cols);
        let mut encoder_input = clip_storage(plan.len)?;
        let resize = if plan.kept {
            None
        } else {
            Some(Self::patch_weights(plan.width, plan.height, rows, cols)?)
        };
        let mut scratch = TorchAaScratch::default();
        for frame in frames {
            if let Some(weights) = resize.as_ref() {
                let mut short = false;
                weights.resize_strips_with_scratch(
                    frame.data,
                    PATCH_SIZE,
                    &mut scratch,
                    |strip| {
                        #[cfg(target_arch = "x86_64")]
                        let ok =
                            avx2::write_resized_f32_strip_floats(strip, cols, &mut encoder_input);
                        #[cfg(not(target_arch = "x86_64"))]
                        let ok =
                            write_resized_f32_strip_floats_scalar(strip, cols, &mut encoder_input);
                        if !ok {
                            short = true;
                        }
                    },
                )?;
                if short {
                    return Err(TransformError::ShapeError(format!(
                        "Nemotron-H Omni resized strip shorter than {PATCH_SIZE}x{}",
                        cols * PATCH_SIZE
                    )));
                }
            } else {
                Self::kept_patches(
                    frame.data,
                    (frame.width as usize, frame.height as usize),
                    cols,
                    |_, values| {
                        encoder_input.extend_from_slice(values);
                    },
                )?;
            }
        }
        let tubelets = frames.len().div_ceil(VIDEO_TEMPORAL_PATCH_SIZE);
        let encoder_input =
            Array2::from_shape_vec((frames.len() * rows * cols, PATCH_VALUES), encoder_input)
                .expect("frame patches match their shape by construction");
        Ok(PreprocessedEncoderInputs::new(
            encoder_input,
            vec![tubelets * grid_tokens(rows, cols)],
            vec![(plan.width, plan.height)],
        )
        .with_extra(
            "video_grid_thw",
            ModelSpecificValue::IntTensor {
                data: vec![frames.len() as i64, rows as i64, cols as i64],
                shape: vec![1, 3],
            },
        )
        .with_extra(
            "patches_per_video",
            ModelSpecificValue::int_1d(vec![(frames.len() * rows * cols) as i64]),
        ))
    }

    fn resized<'a>(
        raw: &'a [u8],
        (width, height): (usize, usize),
        (out_w, out_h): (usize, usize),
        weights: Option<&TorchAaBicubicWeights>,
    ) -> Result<Resized<'a>, TransformError> {
        Self::resized_into(raw, (width, height), (out_w, out_h), weights, Vec::new())
    }

    fn resized_into<'a>(
        raw: &'a [u8],
        (width, height): (usize, usize),
        (out_w, out_h): (usize, usize),
        weights: Option<&TorchAaBicubicWeights>,
        buf: Vec<f32>,
    ) -> Result<Resized<'a>, TransformError> {
        if width.checked_mul(height).and_then(|n| n.checked_mul(3)) != Some(raw.len()) {
            return Err(TransformError::ShapeError(format!(
                "a {width}x{height} RGB frame needs {width}*{height}*3 bytes, got {}",
                raw.len()
            )));
        }
        if (width, height) == (out_w, out_h) {
            return Ok(Resized::Bytes(raw));
        }
        if let Some(weights) = weights {
            return weights.resize_into(raw, buf).map(Resized::Floats);
        }
        let (w, h, ow, oh) = (width as u32, height as u32, out_w as u32, out_h as u32);
        resize_bicubic_torch_aa_f32(raw, w, h, ow, oh).map(Resized::Floats)
    }

    fn push_window(
        &self,
        out: &mut Vec<f32>,
        resized: &Resized<'_>,
        stride: usize,
        window: (usize, usize, usize, usize),
    ) {
        match resized {
            Resized::Bytes(bytes) => self.push_window_of(out, bytes, stride, window),
            Resized::Floats(floats) => self.push_window_of(out, floats, stride, window),
        }
    }

    fn push_window_of<T: Copy + Into<f32>>(
        &self,
        out: &mut Vec<f32>,
        resized: &[T],
        stride: usize,
        (x0, y0, w, h): (usize, usize, usize, usize),
    ) {
        let mean = self.geometry.norm_mean.map(|m| m as f32);
        let std = self.geometry.norm_std.map(|s| s as f32);
        let (pixels, _) = resized.as_chunks::<3>();
        for c in 0..3 {
            let (mean, std) = (mean[c], std[c]);
            // f32 op order matches the reference: x / 255, - mean, / std.
            let normalize = |value: f32| (value / 255.0 - mean) / std;
            for y in y0..y0 + h {
                let row = &pixels[y * stride + x0..][..w];
                let (blocks, rest) = row.as_chunks::<NORM_BLOCK>();
                for block in blocks {
                    out.extend_from_slice(&normalized_block(block, c, mean, std));
                }
                out.extend(rest.iter().map(|pixel| normalize(pixel[c].into())));
            }
        }
    }

    fn encoder_input(data: Vec<f32>, shape: [usize; 4]) -> Result<ArrayD<f32>, TransformError> {
        ArrayD::from_shape_vec(IxDyn(&shape), data)
            .map_err(|e| TransformError::ShapeError(format!("{shape:?}: {e}")))
    }

    fn preprocess_tiled(
        &self,
        images: &[&DynamicImage],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        let side = self.geometry.image_size;
        let plans: Vec<_> = images
            .iter()
            .map(|image| self.plan_tiles(image.width(), image.height()))
            .collect();
        let total_tiles: usize = plans
            .iter()
            .map(|&(columns, rows)| self.tile_count(columns, rows))
            .sum();
        let mut pixels = scratch::take_f32_cap(total_tiles * 3 * side * side);
        let mut tiles_per_image = Vec::with_capacity(images.len());
        let mut feature_token_counts = Vec::with_capacity(images.len());
        let mut item_sizes = Vec::with_capacity(images.len());
        for (image, &(columns, rows)) in images.iter().zip(&plans) {
            let (width, height, raw) = Self::rgb_on_white(image);
            let (out_w, out_h) = (columns * side, rows * side);
            {
                let resized = Self::resized(&raw, (width, height), (out_w, out_h), None)?;
                for row in 0..rows {
                    for column in 0..columns {
                        self.push_window(
                            &mut pixels,
                            &resized,
                            out_w,
                            (column * side, row * side, side, side),
                        );
                    }
                }
            }
            let tiles = self.tile_count(columns, rows);
            if tiles > columns * rows {
                let thumbnail = Self::resized(&raw, (width, height), (side, side), None)?;
                self.push_window(&mut pixels, &thumbnail, side, (0, 0, side, side));
            }
            tiles_per_image.push(tiles as i64);
            feature_token_counts.push(tiles * self.geometry.tile_tokens());
            item_sizes.push((image.width(), image.height()));
        }
        Ok(PreprocessedEncoderInputs::new(
            Self::encoder_input(pixels, [total_tiles, 3, side, side])?,
            feature_token_counts,
            item_sizes,
        )
        .with_extra(
            "image_num_patches",
            ModelSpecificValue::int_1d(tiles_per_image),
        ))
    }

    fn preprocess_dynamic(
        &self,
        images: &[&DynamicImage],
        context: &VisionPreprocessingContext,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        let sizes: Vec<_> = images
            .iter()
            .map(|image| (image.width(), image.height()))
            .collect();
        let p = self.geometry.patch_size;
        let shuffle = self.geometry.shuffle();
        let planned = self.plan_grids(&sizes, context.token_budget)?;
        let total_patches: usize = planned.iter().map(|&(rows, cols)| rows * cols).sum();
        let mut pixels = scratch::take_f32_cap(total_patches * 3 * p * p);
        let mut feature_token_counts = Vec::with_capacity(images.len());
        let mut item_sizes = Vec::with_capacity(images.len());
        let mut resized_sizes = Vec::with_capacity(images.len());
        let mut tokens_per_image = Vec::with_capacity(images.len());
        let mut patches_per_image = Vec::with_capacity(images.len());
        for (image, &(rows, cols)) in images.iter().zip(&planned) {
            let (width, height, raw) = Self::rgb_on_white(image);
            let (out_w, out_h) = (cols * p, rows * p);
            let resized = Self::resized(&raw, (width, height), (out_w, out_h), None)?;
            for row in 0..rows {
                for column in 0..cols {
                    self.push_window(&mut pixels, &resized, out_w, (column * p, row * p, p, p));
                }
            }
            let tokens = rows * cols / (shuffle * shuffle);
            feature_token_counts.push(tokens);
            item_sizes.push((image.width(), image.height()));
            resized_sizes.push((out_h as u32, out_w as u32));
            tokens_per_image.push(tokens as i64);
            patches_per_image.push((rows * cols) as i64);
        }
        let encoder_input = Array2::from_shape_vec((total_patches, 3 * p * p), pixels)
            .map_err(|e| TransformError::ShapeError(format!("dynamic image patches: {e}")))?;
        Ok(
            PreprocessedEncoderInputs::new(encoder_input, feature_token_counts, item_sizes)
                .with_extra("imgs_sizes", ModelSpecificValue::TupleVec(resized_sizes))
                .with_extra(
                    "num_tokens_per_image",
                    ModelSpecificValue::IntVec(tokens_per_image),
                )
                .with_extra(
                    "image_num_patches",
                    ModelSpecificValue::int_1d(patches_per_image),
                ),
        )
    }

    fn clip_within(
        &self,
        frames: &[RgbFrameRef<'_>],
        sampling: Option<&VideoSamplingInfo>,
        max_bytes: usize,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        match self.layout {
            Layout::Packed => self.video_patches(frames, max_bytes),
            Layout::Reference => self.preprocess_frames(frames, sampling, max_bytes),
        }
    }

    fn preprocess_frames(
        &self,
        frames: &[RgbFrameRef<'_>],
        sampling: Option<&VideoSamplingInfo>,
        max_bytes: usize,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        let first = frames.first().ok_or(TransformError::EmptyBatch)?;
        let sampling = sampling
            .filter(|s| s.source_fps.is_finite() && s.source_fps > 0.0)
            .ok_or_else(|| {
                TransformError::ShapeError(
                    "Nemotron video needs the frame times the decoder reports (no frame rate)"
                        .to_string(),
                )
            })?;
        if sampling.frame_indices.len() != frames.len() {
            return Err(TransformError::ShapeError(format!(
                "{} frames but {} frame indices",
                frames.len(),
                sampling.frame_indices.len()
            )));
        }
        if first.width == 0 || first.height == 0 {
            return Err(TransformError::ShapeError(format!(
                "a {}x{} video frame has no pixels",
                first.width, first.height
            )));
        }
        let (out_h, out_w) = self.plan_video_size(first.width, first.height);
        let frame_len = out_w
            .checked_mul(out_h)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| {
                TransformError::ShapeError(format!(
                    "Nemotron-H Omni clip geometry {out_w}x{out_h} overflows"
                ))
            })?;
        let len = clip_len(frames.len(), frame_len, max_bytes)?;
        for frame in frames {
            if (frame.width, frame.height) != (first.width, first.height) {
                return Err(TransformError::ShapeError(format!(
                    "Nemotron video frames must share one size, got {}x{} and {}x{}",
                    first.width, first.height, frame.width, frame.height
                )));
            }
            let (fw, fh) = (frame.width as usize, frame.height as usize);
            if fw.checked_mul(fh).and_then(|n| n.checked_mul(3)) != Some(frame.data.len()) {
                return Err(TransformError::ShapeError(format!(
                    "a {fw}x{fh} RGB frame needs {fw}*{fh}*3 bytes, got {}",
                    frame.data.len()
                )));
            }
        }
        let mut pixels = clip_storage(len)?;
        let (w, h) = (first.width, first.height);
        let weights = if (w as usize, h as usize) == (out_w, out_h) {
            None
        } else {
            Some(TorchAaBicubicWeights::new(
                w,
                h,
                out_w as u32,
                out_h as u32,
            )?)
        };
        let mut buf = Vec::new();
        for frame in frames {
            debug_assert_eq!((frame.width, frame.height), (first.width, first.height));
            let size = (frame.width as usize, frame.height as usize);
            let to = (out_w, out_h);
            let resized = Self::resized_into(frame.data, size, to, weights.as_ref(), buf)?;
            self.push_window(&mut pixels, &resized, out_w, (0, 0, out_w, out_h));
            buf = resized.into_floats();
        }
        let p = self.geometry.patch_size;
        let tokens =
            self.geometry.tubelets(frames.len()) * self.geometry.frame_tokens(out_h / p, out_w / p);
        let indices: Vec<i64> = sampling.frame_indices.iter().map(|&i| i as i64).collect();
        Ok(PreprocessedEncoderInputs::new(
            Self::encoder_input(pixels, [frames.len(), 3, out_h, out_w])?,
            vec![tokens],
            vec![(first.width, first.height)],
        )
        .with_extra(
            "video_num_patches",
            ModelSpecificValue::int_1d(vec![frames.len() as i64]),
        )
        .with_extra(
            "frames_indices",
            ModelSpecificValue::int_2d(indices, 1, frames.len()),
        )
        .with_extra(
            "frame_duration_ms",
            ModelSpecificValue::int_1d(vec![(1000.0 / sampling.source_fps).trunc() as i64]),
        ))
    }

    fn packed_plan(
        &self,
        images: &[&DynamicImage],
        budget: Option<usize>,
    ) -> Result<PackedPlan, TransformError> {
        let sizes: Vec<_> = images
            .iter()
            .map(|image| (image.width(), image.height()))
            .collect();
        PackedPlan::of(self.plan_grids(&sizes, budget)?).ok_or_else(|| {
            TransformError::ReserveRefused(format!(
                "cannot reserve the patches of {} Nemotron-H Omni images: their size overflows \
                 usize",
                images.len()
            ))
        })
    }

    fn packed_outputs(
        images: &[&DynamicImage],
        grids: &[(usize, usize)],
        encoder_input: impl Into<EncoderInput>,
    ) -> PreprocessedEncoderInputs {
        let feature_token_counts = grids
            .iter()
            .map(|&(rows, cols)| grid_tokens(rows, cols))
            .collect();
        let item_sizes = images
            .iter()
            .map(|image| (image.width(), image.height()))
            .collect();
        let grid_hw = grids
            .iter()
            .flat_map(|&(rows, cols)| [rows as i64, cols as i64])
            .collect();
        let patches_per_image = grids
            .iter()
            .map(|&(rows, cols)| (rows * cols) as i64)
            .collect();
        PreprocessedEncoderInputs::new(encoder_input, feature_token_counts, item_sizes)
            .with_extra(
                "image_grid_hw",
                ModelSpecificValue::IntTensor {
                    data: grid_hw,
                    shape: vec![images.len(), 2],
                },
            )
            .with_extra(
                "patches_per_image",
                ModelSpecificValue::int_1d(patches_per_image),
            )
    }

    fn packed_norm() -> PixelNorm {
        PixelNorm {
            scale: 1.0,
            offset: CLIP_MEAN.map(|mean| mean as f32 * 255.0),
            divisor: CLIP_STD.map(|std| std as f32 * 255.0),
            channel_block: PATCH_SIZE * PATCH_SIZE,
        }
    }

    fn preprocess_into_wire(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        debug_assert!(
            self.layout == Layout::Packed
                && matches!(dtype, EncoderDtype::BFloat16 | EncoderDtype::Float32),
            "the one-pass wire writes the packed layout in bfloat16 or float32: {:?} in {dtype} \
             is the float path's",
            self.layout
        );
        TransformError::if_empty(images)?;
        let plan = self.packed_plan(images, None)?;
        // The blocks below cover the wire.
        let mut wire = plan.wire(dtype)?;
        let PackedPlan {
            grids,
            patches,
            values,
        } = plan;
        let mut sink = WireRuns {
            runs: wire.chunks_exact_mut(PATCH_VALUES * dtype.element_size()),
            patch: [[0.0; NORM_BLOCK]; PATCH_BLOCKS],
            dtype,
            #[cfg(debug_assertions)]
            next: 0,
        };
        for (image, &(rows, cols)) in images.iter().zip(&grids) {
            let (width, height, raw) = Self::rgb_on_white(image);
            let size = (width as u32, height as u32);
            let kept = Self::keeps_grid(size.0, size.1, rows, cols);
            if kept && dtype == EncoderDtype::BFloat16 {
                if let Some(writer) = self.kept_bf16.as_deref() {
                    write_kept_half_patches(
                        &raw,
                        (width, height),
                        cols,
                        &mut sink.runs,
                        writer,
                        values,
                    )?;
                    continue;
                }
            }
            if kept && dtype == EncoderDtype::Float32 {
                write_kept_f32_patches(&raw, (width, height), cols, &mut sink.runs, values)?;
                continue;
            }
            let resize;
            let weights = if kept {
                None
            } else {
                resize = Self::patch_weights(size.0, size.1, rows, cols)?;
                #[cfg(target_arch = "x86_64")]
                if dtype == EncoderDtype::BFloat16 && std::arch::is_x86_feature_detected!("avx2") {
                    write_resized_bf16_patches(&raw, &resize, cols, &mut sink.runs, values)?;
                    continue;
                }
                #[cfg(target_arch = "x86_64")]
                if dtype == EncoderDtype::Float32 && std::arch::is_x86_feature_detected!("avx2") {
                    write_resized_f32_patches(&raw, &resize, cols, &mut sink.runs, values)?;
                    continue;
                }
                Some(&resize)
            };
            let sink = &mut sink;
            Self::grid_patches(&raw, weights, size, cols, |place, values| {
                sink.block(place, values);
            })?;
        }
        // The walk must hand over every planned block; a run left unwritten would hand on a
        // previous request's bytes.
        if sink.runs.next().is_some() {
            return Err(TransformError::ShapeError(format!(
                "fewer Nemotron-H Omni patch values than the {values} planned"
            )));
        }
        let encoder_input = EncoderInput::wire(
            wire,
            dtype,
            vec![patches, PATCH_VALUES],
            Self::packed_norm(),
        )
        .map_err(TransformError::ShapeError)?;
        Ok(Self::packed_outputs(images, &grids, encoder_input))
    }

    /// Resolves the one-pass `float16` formula lazily on first `float16` wire request.
    #[cfg(all(
        target_arch = "x86_64",
        not(all(target_feature = "avx2", target_feature = "f16c"))
    ))]
    fn f16_formula() -> Option<F16Formula> {
        if !f16c_kernel_runs() {
            return None;
        }
        *KEPT_F16_DEFAULT.get_or_init(|| kept_f16_formula(CLIP_MEAN, CLIP_STD))
    }

    #[cfg(all(
        target_arch = "x86_64",
        not(all(target_feature = "avx2", target_feature = "f16c"))
    ))]
    #[inline(never)]
    fn preprocess_into_f16_wire(
        &self,
        images: &[&DynamicImage],
        formula: F16Formula,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        debug_assert_eq!(self.layout, Layout::Packed);
        TransformError::if_empty(images)?;
        let plan = self.packed_plan(images, None)?;
        let mut wire = plan.wire(EncoderDtype::Float16)?;
        let PackedPlan {
            grids,
            patches,
            values,
        } = plan;
        let mut runs = wire.chunks_exact_mut(PATCH_VALUES * EncoderDtype::Float16.element_size());
        for (image, &(rows, cols)) in images.iter().zip(&grids) {
            let (width, height, raw) = Self::rgb_on_white(image);
            let size = (width as u32, height as u32);
            if Self::keeps_grid(size.0, size.1, rows, cols) {
                #[cfg(test)]
                KEPT_F16_ENTRIES.set(KEPT_F16_ENTRIES.get() + 1);
                write_kept_half_patches(&raw, (width, height), cols, &mut runs, &formula, values)?;
            } else {
                let resize = Self::patch_weights(size.0, size.1, rows, cols)?;
                write_resized_f16_patches(&raw, &resize, cols, &mut runs, values)?;
            }
        }
        if runs.next().is_some() {
            return Err(TransformError::ShapeError(format!(
                "fewer Nemotron-H Omni patch values than the {values} planned"
            )));
        }
        let encoder_input = EncoderInput::wire(
            wire,
            EncoderDtype::Float16,
            vec![patches, PATCH_VALUES],
            Self::packed_norm(),
        )
        .map_err(TransformError::ShapeError)?;
        Ok(Self::packed_outputs(images, &grids, encoder_input))
    }
}

impl VisionPreProcessor for NemotronOmniProcessor {
    /// The packed layout only, and only without a token budget, which the call's images share.
    fn supports_per_image_preprocessing(&self) -> bool {
        self.layout == Layout::Packed
    }

    fn default_mean(&self) -> [f64; 3] {
        self.geometry.norm_mean
    }

    fn default_std(&self) -> [f64; 3] {
        self.geometry.norm_std
    }

    fn preprocess(
        &self,
        images: &[&DynamicImage],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        self.preprocess_with_context(images, &VisionPreprocessingContext::default())
    }

    #[expect(
        clippy::expect_used,
        reason = "the patch buffer is filled from the planned grids it is reshaped by"
    )]
    fn preprocess_with_context(
        &self,
        images: &[&DynamicImage],
        context: &VisionPreprocessingContext,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        TransformError::if_empty(images)?;
        if self.layout == Layout::Reference {
            return match self.geometry.dynamic {
                Some(_) => self.preprocess_dynamic(images, context),
                None => self.preprocess_tiled(images),
            };
        }
        let plan = self.packed_plan(images, context.token_budget)?;
        let mut encoder_input = plan.floats()?;
        let PackedPlan { grids, patches, .. } = plan;
        for (image, &(rows, cols)) in images.iter().zip(&grids) {
            let (width, height, raw) = Self::rgb_on_white(image);
            let size = (width as u32, height as u32);
            let resize;
            let weights = if Self::keeps_grid(size.0, size.1, rows, cols) {
                None
            } else {
                resize = Self::patch_weights(size.0, size.1, rows, cols)?;
                Some(&resize)
            };
            Self::grid_patches(&raw, weights, size, cols, |_, values| {
                encoder_input.extend_from_slice(values);
            })?;
        }
        let encoder_input = Array2::from_shape_vec((patches, PATCH_VALUES), encoder_input)
            .expect("concatenated patch buffer matches its shape by construction");
        Ok(Self::packed_outputs(images, &grids, encoder_input))
    }

    /// One-pass packed wire for `bfloat16`, `float32`, and `float16` (when AVX2+F16C holds and
    /// `F16Formula` reproduces the normalization table); declines otherwise to two-pass.
    fn preprocess_wire(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        match (self.layout, dtype) {
            (Layout::Packed, EncoderDtype::BFloat16 | EncoderDtype::Float32) => {
                Some(self.preprocess_into_wire(images, dtype))
            }
            #[cfg(all(
                target_arch = "x86_64",
                not(all(target_feature = "avx2", target_feature = "f16c"))
            ))]
            (Layout::Packed, EncoderDtype::Float16) => {
                let formula = Self::f16_formula()?;
                Some(self.preprocess_into_f16_wire(images, formula))
            }
            _ => None,
        }
    }

    /// Refused in the reference layout, as
    /// [`preprocess_video_rgb`](Self::preprocess_video_rgb) is.
    fn preprocess_video(
        &self,
        frames: &[DynamicImage],
        clip: &VideoClipOptions,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        self.preprocess_video_sampled(frames, clip, None)
    }

    fn preprocess_video_sampled(
        &self,
        frames: &[DynamicImage],
        clip: &VideoClipOptions,
        sampling: Option<&VideoSamplingInfo>,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        let rgb: Vec<_> = frames.iter().map(rgb_bytes).collect();
        let refs: Vec<_> = rgb
            .iter()
            .map(|(width, height, raw)| RgbFrameRef {
                width: *width as u32,
                height: *height as u32,
                data: raw,
            })
            .collect();
        self.preprocess_video_rgb_sampled(&refs, clip, sampling)
    }

    /// Refused in the reference layout: its outputs need the frames' source indices.
    fn preprocess_video_rgb(
        &self,
        frames: &[RgbFrameRef<'_>],
        clip: &VideoClipOptions,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        self.preprocess_video_rgb_sampled(frames, clip, None)
    }

    fn preprocess_video_rgb_sampled(
        &self,
        frames: &[RgbFrameRef<'_>],
        _clip: &VideoClipOptions,
        sampling: Option<&VideoSamplingInfo>,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        self.clip_within(frames, sampling, video_max_decoded_bytes())
    }

    fn calculate_num_tokens(&self, width: u32, height: u32) -> Result<usize, TransformError> {
        if self.geometry.dynamic.is_none() {
            let (columns, rows) = self.plan_tiles(width, height);
            return Ok(self.tile_count(columns, rows) * self.geometry.tile_tokens());
        }
        let (rows, cols) = self.plan_grid(width, height).ok_or_else(|| {
            TransformError::ShapeError(format!(
                "a {width}x{height} image is too thin for Nemotron-H Omni's patch grid"
            ))
        })?;
        Ok(rows * cols / self.geometry.shuffle().pow(2))
    }

    fn model_name(&self) -> &'static str {
        match self.layout {
            Layout::Packed => "nemotron_omni",
            Layout::Reference => "nemotron_vl",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_processor_config_overrides_the_model_config() {
        let overlay = |kind, processor_config: Value| {
            NemotronGeometry::from_model_config(&config(kind))
                .unwrap()
                .with_preprocessor_config(
                    &PreProcessorConfig::from_value(processor_config).unwrap(),
                )
        };
        let own = overlay("super", json!({})).unwrap();
        assert_eq!(own.video_frame_size, VideoFrameSize::Square);
        let sized = overlay(
            "super",
            json!({"video_target_num_patches": 1024, "video_maintain_aspect_ratio": true}),
        )
        .unwrap();
        assert_eq!(
            NemotronOmniProcessor::reference(sized).plan_video_size(1920, 1080),
            (384, 672)
        );
        let one_tile = overlay("v2", json!({"max_num_tiles": 1})).unwrap();
        assert_eq!(
            NemotronOmniProcessor::reference(one_tile).plan_tiles(1920, 1080),
            (1, 1)
        );
        let renamed = overlay(
            "omni",
            json!({"video_target_num_patches": 256, "max_num_tiles": null}),
        )
        .unwrap();
        assert_eq!(
            (renamed.video_frame_size, renamed.max_num_tiles),
            (
                VideoFrameSize::Patches {
                    patches: 256,
                    keep_aspect: true
                },
                12
            )
        );
        let squashed = overlay("omni", json!({"video_maintain_aspect_ratio": false})).unwrap();
        assert_eq!(
            squashed.video_frame_size,
            VideoFrameSize::Patches {
                patches: 1024,
                keep_aspect: false
            }
        );
        for (key, value) in [
            ("max_num_tiles", json!(0)),
            ("video_target_num_patches", json!("1024")),
            ("video_maintain_aspect_ratio", json!(1)),
        ] {
            assert_eq!(
                overlay("omni", json!({ key: value })),
                Err(NemotronConfigError::Invalid(key))
            );
        }
    }

    #[test]
    fn plans_the_reference_grids() {
        let processor = NemotronOmniProcessor::new();
        let tokens = |w, h| {
            let (rows, cols) = processor.plan_grid(w, h).unwrap();
            rows * cols / 4
        };
        assert_eq!(tokens(224, 224), 256);
        assert_eq!(tokens(640, 480), 300);
        assert_eq!(tokens(1280, 720), 920);
        assert_eq!(tokens(1920, 1080), 2040);
        assert_eq!(tokens(2048, 2048), 3306);
        assert_eq!(tokens(4000, 3000), 3300);
        // 528 px is 33 patches plus a half, which Python rounds to even: 34.
        assert_eq!(processor.plan_grid(528, 528), Some((34, 34)));
        assert_eq!(processor.plan_grid(300_000, 8), None);
        let error = processor
            .calculate_num_tokens(300_000, 8)
            .unwrap_err()
            .to_string();
        assert!(error.contains("too thin"), "{error}");
    }

    #[test]
    fn plans_the_reference_grids_under_a_token_budget() {
        let plan = |budget, sizes: &[(u32, u32)]| {
            NemotronOmniProcessor::new()
                .plan_grids(sizes, budget)
                .unwrap()
        };
        let pair = [(1920, 1080), (640, 480)];
        assert_eq!(plan(None, &pair), [(68, 120), (30, 40)]);
        assert_eq!(plan(Some(3004), &pair), [(68, 120), (30, 40)]);
        assert_eq!(plan(Some(1504), &[(1920, 1080)]), [(58, 102)]);
        // The tiler keeps 4 tokens back: 304 tokens leave 300 for a 30x40 grid, 303 do not.
        assert_eq!(plan(Some(304), &[(640, 480)]), [(30, 40)]);
        assert_eq!(plan(Some(303), &[(640, 480)]), [(30, 38)]);
        assert_eq!(
            plan(Some(3004), &[(1920, 1080), (1920, 1080)]),
            [(58, 102), (58, 102)]
        );
        assert_eq!(
            plan(Some(4004), &[(4000, 3000), (224, 224), (1280, 720)]),
            [(94, 124), (14, 14), (42, 76)]
        );
        assert_eq!(plan(Some(0), &[(640, 480)]), [(28, 36)]);
        assert_eq!(plan(Some(100), &pair), [(24, 42), (28, 36)]);
    }

    #[test]
    fn a_token_budget_shrinks_the_images_it_cannot_fit() {
        let owned = vec![DynamicImage::new_rgb8(640, 480); 2];
        let images: Vec<&DynamicImage> = owned.iter().collect();
        let preprocess = |images: &[&DynamicImage], token_budget| {
            NemotronOmniProcessor::new()
                .preprocess_with_context(images, &VisionPreprocessingContext { token_budget })
                .unwrap()
        };
        let grids = |out: &PreprocessedEncoderInputs| match out.model_specific.get("image_grid_hw")
        {
            Some(ModelSpecificValue::IntTensor { data, .. }) => data.clone(),
            other => panic!("image_grid_hw: {other:?}"),
        };

        let unbudgeted = preprocess(&images, None);
        assert_eq!(unbudgeted.feature_token_counts, [300, 300]);
        assert_eq!(grids(&unbudgeted), [30, 40, 30, 40]);

        let budgeted = preprocess(&images, Some(560));
        assert_eq!(budgeted.feature_token_counts, [266, 266]);
        assert_eq!(grids(&budgeted), [28, 38, 28, 38]);
        assert_eq!(budgeted.encoder_input.shape()[0], 2 * 28 * 38);

        let exhausted = preprocess(&images[..1], Some(0));
        assert_eq!(exhausted.feature_token_counts, [252]);
        assert_eq!(grids(&exhausted), [28, 36]);
    }

    #[test]
    fn a_patch_value_is_its_resized_pixel_normalized_at_its_place() {
        let (width, height, rows, cols) = (37_u32, 29_u32, 2_usize, 4_usize);
        let raw: Vec<u8> = (0..width * height * 3)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8)
            .collect();
        assert!(!NemotronOmniProcessor::keeps_grid(
            width, height, rows, cols
        ));
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&packed_patches(&raw, (width, height), (rows, cols))),
            bits(&resized_patches(&raw, (width, height), (rows, cols)))
        );
    }

    fn packed_patches(raw: &[u8], size: (u32, u32), (rows, cols): (usize, usize)) -> Vec<f32> {
        let weights = (!NemotronOmniProcessor::keeps_grid(size.0, size.1, rows, cols))
            .then(|| NemotronOmniProcessor::patch_weights(size.0, size.1, rows, cols).unwrap());
        let mut patches = Vec::new();
        NemotronOmniProcessor::grid_patches(raw, weights.as_ref(), size, cols, |_, values| {
            patches.extend_from_slice(values);
        })
        .unwrap();
        patches
    }

    fn resized_patches(
        raw: &[u8],
        (width, height): (u32, u32),
        (rows, cols): (usize, usize),
    ) -> Vec<f32> {
        let p = PATCH_SIZE;
        let resized =
            resize_bicubic_torch_aa_f32(raw, width, height, (cols * p) as u32, (rows * p) as u32)
                .unwrap();
        let mut expected = Vec::with_capacity(rows * cols * PATCH_VALUES);
        for i in 0..rows {
            for j in 0..cols {
                for c in 0..3 {
                    for dy in 0..p {
                        for dx in 0..p {
                            let value = resized[((i * p + dy) * cols * p + j * p + dx) * 3 + c];
                            expected
                                .push((value / 255.0 - CLIP_MEAN[c] as f32) / CLIP_STD[c] as f32);
                        }
                    }
                }
            }
        }
        expected
    }

    #[test]
    fn a_packed_image_on_its_grid_reads_as_its_resize_to_that_grid() {
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for (rows, cols) in [(1, 1), (1, 7), (5, 1), (2, 2), (3, 11), (12, 2), (4, 6)] {
            let p = PATCH_SIZE;
            let (width, height) = ((cols * p) as u32, (rows * p) as u32);
            let raw: Vec<u8> = (0..width * height * 3)
                .map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8)
                .collect();
            assert!(
                NemotronOmniProcessor::keeps_grid(width, height, rows, cols),
                "{width}x{height} on its own grid is kept"
            );
            assert_eq!(
                bits(&packed_patches(&raw, (width, height), (rows, cols))),
                bits(&resized_patches(&raw, (width, height), (rows, cols))),
                "{width}x{height}"
            );
        }
        let raw: Vec<u8> = (0..16 * 48 * 3).map(|i: u32| (i % 256) as u8).collect();
        assert_eq!(
            bits(&packed_patches(&raw, (16, 48), (3, 1))),
            bits(&resized_patches(&raw, (16, 48), (3, 1)))
        );
    }

    #[test]
    fn the_plan_keeps_an_image_only_at_its_grid_size() {
        let p = PATCH_SIZE as i64;
        for (rows, cols) in [(1_usize, 1_usize), (2, 2), (2, 6), (48, 64)] {
            for dw in -1..=1_i64 {
                for dh in -1..=1_i64 {
                    let width = (cols as i64 * p + dw) as u32;
                    let height = (rows as i64 * p + dh) as u32;
                    assert_eq!(
                        NemotronOmniProcessor::keeps_grid(width, height, rows, cols),
                        (dw, dh) == (0, 0),
                        "{width}x{height} to {rows}x{cols} patches"
                    );
                }
            }
        }
        for (width, height, rows, cols) in [(0, 0, 0, 0), (16, 0, 0, 1), (0, 16, 1, 0)] {
            assert!(
                !NemotronOmniProcessor::keeps_grid(width, height, rows, cols)
                    && NemotronOmniProcessor::patch_weights(width, height, rows, cols).is_err(),
                "{width}x{height} to {rows}x{cols} patches"
            );
        }
    }

    #[test]
    fn a_kept_image_of_the_wrong_length_is_refused() {
        assert!(NemotronOmniProcessor::keeps_grid(32, 16, 1, 2));
        for len in [32 * 16 * 3 - 1, 32 * 16 * 3 + 3, 0] {
            let result =
                NemotronOmniProcessor::grid_patches(&vec![7; len], None, (32, 16), 2, |_, _| ());
            let expected =
                format!("torch bicubic RGB source has {len} bytes, expected 1536 for 32x16");
            assert!(
                matches!(&result, Err(TransformError::ShapeError(text)) if *text == expected),
                "{len} bytes: {result:?}"
            );
        }
    }

    #[test]
    fn an_image_at_its_planned_grid_holds_its_resized_values_on_every_path() {
        let processor = NemotronOmniProcessor::new();
        let side = 512_u32;
        assert_eq!(processor.plan_grid(side, side), Some((32, 32)));
        assert!(NemotronOmniProcessor::keeps_grid(side, side, 32, 32));
        let raw: Vec<u8> = (0..side * side * 3)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8)
            .collect();
        let image = DynamicImage::from(image::RgbImage::from_raw(side, side, raw.clone()).unwrap());
        let expected = resized_patches(&raw, (side, side), (32, 32));
        let floats = processor.preprocess(&[&image]).unwrap();
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&floats.encoder_input.flat_f32()),
            bits(&expected),
            "float path"
        );
        for dtype in [EncoderDtype::BFloat16, EncoderDtype::Float32] {
            let wire = processor
                .preprocess_wire(&[&image], dtype)
                .expect("the packed layout writes this dtype in one pass")
                .unwrap();
            let mut words = vec![0_u8; expected.len() * dtype.element_size()];
            write_floats(&mut words, &expected, dtype);
            assert_eq!(
                wire.encoder_input.into_bytes_as(dtype).unwrap(),
                words,
                "{dtype}"
            );
        }
    }

    #[test]
    fn a_window_value_is_its_resized_pixel_normalized_at_its_place() {
        let processor = NemotronOmniProcessor::new();
        let (stride, height) = (41_usize, 9_usize);
        let resized: Vec<f32> = (0..(stride * height * 3) as u32)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 20) as f32 / 16.0)
            .collect();
        let (x0, y0, w, h) = (3, 2, 37, 5);
        let mut window = Vec::new();
        processor.push_window_of(&mut window, &resized, stride, (x0, y0, w, h));

        let geometry = &processor.geometry;
        let mut expected = Vec::with_capacity(3 * w * h);
        for c in 0..3 {
            let (mean, std) = (geometry.norm_mean[c] as f32, geometry.norm_std[c] as f32);
            for y in y0..y0 + h {
                for x in x0..x0 + w {
                    expected.push((resized[(y * stride + x) * 3 + c] / 255.0 - mean) / std);
                }
            }
        }
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&window), bits(&expected));
    }

    #[test]
    fn an_image_at_its_resized_size_is_read_from_its_bytes() {
        let processor = NemotronOmniProcessor::new();
        let (width, height) = (41_usize, 9_usize);
        let raw: Vec<u8> = (0..width * height * 3)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8)
            .collect();
        let resized =
            NemotronOmniProcessor::resized(&raw, (width, height), (width, height), None).unwrap();
        assert!(matches!(resized, Resized::Bytes(bytes) if std::ptr::eq(bytes, raw.as_slice())));

        let widened: Vec<f32> = raw.iter().copied().map(f32::from).collect();
        let (mut from_bytes, mut from_floats) = (Vec::new(), Vec::new());
        processor.push_window(&mut from_bytes, &resized, width, (3, 2, 37, 5));
        processor.push_window_of(&mut from_floats, &widened, width, (3, 2, 37, 5));
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&from_bytes), bits(&from_floats));
    }

    #[test]
    fn plans_the_reference_video_grids() {
        let grid = |w, h| {
            let (height, width) = NemotronOmniProcessor::new().plan_video_size(w, h);
            (height / PATCH_SIZE, width / PATCH_SIZE)
        };
        assert_eq!(grid(1920, 1080), (24, 42));
        assert_eq!(grid(1280, 720), (24, 42));
        assert_eq!(grid(640, 480), (28, 36));
        assert_eq!(grid(512, 512), (32, 32));
        // Square roots within 1e-9 of a half, which Python rounds to even.
        assert_eq!(grid(4096, 841), (14, 70));
        assert_eq!(grid(4096, 3969), (30, 32));
        assert_eq!(grid(16, 159), (102, 10));
        assert_eq!(processor("super").plan_video_size(1920, 1080), (512, 512));
        assert_eq!(processor("v2").plan_video_size(1920, 1080), (512, 512));
    }

    #[test]
    fn composites_transparency_onto_white_as_pil_does() {
        let image = DynamicImage::from(
            image::RgbaImage::from_raw(
                4,
                1,
                vec![0, 0, 0, 0, 200, 10, 99, 128, 37, 250, 1, 1, 9, 8, 7, 255],
            )
            .unwrap(),
        );
        let (_, _, rgb) = NemotronOmniProcessor::rgb_on_white(&image);
        assert_eq!(
            rgb.as_ref(),
            [255, 255, 255, 227, 132, 177, 254, 255, 254, 9, 8, 7]
        );
    }

    #[test]
    fn a_longer_container_composites_as_its_image() {
        let pixels = vec![0, 0, 0, 0, 200, 10, 99, 128, 37, 250, 1, 1, 9, 8, 7, 255];
        let mut container = pixels.clone();
        container.extend_from_slice(&[0xAB; 7]);
        let exact = DynamicImage::from(image::RgbaImage::from_raw(4, 1, pixels).unwrap());
        let longer = DynamicImage::from(image::RgbaImage::from_raw(4, 1, container).unwrap());
        assert_eq!(
            NemotronOmniProcessor::rgb_on_white(&longer),
            NemotronOmniProcessor::rgb_on_white(&exact)
        );
    }

    #[test]
    fn another_alpha_layout_composites_as_its_rgba8_image() {
        let gray = image::GrayAlphaImage::from_raw(2, 1, vec![200, 128, 9, 0]).unwrap();
        let rgba = image::RgbaImage::from_raw(2, 1, vec![200, 200, 200, 128, 9, 9, 9, 0]).unwrap();
        assert_eq!(
            NemotronOmniProcessor::rgb_on_white(&DynamicImage::from(gray)),
            NemotronOmniProcessor::rgb_on_white(&DynamicImage::from(rgba))
        );
    }

    #[test]
    fn keeps_video_frames_in_order() {
        let frames: Vec<Vec<u8>> = [10_u8, 120, 240]
            .iter()
            .map(|&v| vec![v; 32 * 32 * 3])
            .collect();
        let refs: Vec<_> = frames
            .iter()
            .map(|data| RgbFrameRef {
                width: 32,
                height: 32,
                data,
            })
            .collect();
        let out = NemotronOmniProcessor::new()
            .video_patches(&refs, usize::MAX)
            .unwrap();
        // Two tubelets (the third frame pairs with itself) of a 32x32 grid.
        assert_eq!(out.feature_token_counts, [2 * 32 * 32 / 4]);
        let values = out.encoder_input.as_f32();
        let rows_per_frame = values.shape()[0] / 3;
        let first_value = |frame: usize| values[[frame * rows_per_frame, 0]];
        assert!(first_value(0) < first_value(1) && first_value(1) < first_value(2));
    }

    fn distinct_frames() -> Vec<Vec<u8>> {
        distinct_frames_of(45, 37)
    }

    fn distinct_frames_of(width: u32, height: u32) -> Vec<Vec<u8>> {
        (0..3_u32)
            .map(|f| {
                (0..width * height * 3)
                    .map(|i| ((i + f * 7_919).wrapping_mul(2_654_435_761) >> 24) as u8)
                    .collect()
            })
            .collect()
    }

    fn frame_refs(frames: &[Vec<u8>]) -> Vec<RgbFrameRef<'_>> {
        frame_refs_of(frames, 45, 37)
    }

    fn frame_refs_of(frames: &[Vec<u8>], width: u32, height: u32) -> Vec<RgbFrameRef<'_>> {
        frames
            .iter()
            .map(|data| RgbFrameRef {
                width,
                height,
                data,
            })
            .collect()
    }

    #[test]
    fn a_clip_past_its_byte_bound_is_refused_in_both_layouts() {
        let frames = distinct_frames();
        let refs = frame_refs(&frames);
        let sampling = VideoSamplingInfo {
            source_fps: 30.0,
            frame_indices: vec![0, 1, 2],
        };
        for processor in [NemotronOmniProcessor::new(), processor("omni")] {
            let (out_h, out_w) = processor.plan_video_size(45, 37);
            let bound = refs.len() * out_h * out_w * 3 * size_of::<f32>();
            let clip = |max_bytes| processor.clip_within(&refs, Some(&sampling), max_bytes);
            assert!(clip(bound).is_ok(), "{:?}", processor.layout);
            let refused = clip(bound - 1).err();
            assert!(
                matches!(refused, Some(TransformError::ShapeError(_))),
                "{:?}: {refused:?}",
                processor.layout
            );
        }
    }

    #[test]
    fn a_packed_clip_frame_reads_as_the_frame_resized_alone() {
        let processor = NemotronOmniProcessor::new();
        for (width, height, expect_kept, expect_downscale) in [
            (45_u32, 37_u32, false, false),
            (701, 401, false, true),
            (576, 448, true, false),
        ] {
            let frames = distinct_frames_of(width, height);
            let refs = frame_refs_of(&frames, width, height);
            let plan = processor
                .validate_video_patches_clip(&refs, usize::MAX)
                .unwrap();
            assert_eq!(plan.kept, expect_kept, "{width}x{height} kept flag");
            let (out_h, out_w) = processor.plan_video_size(width, height);
            if expect_downscale {
                assert!(out_w < width as usize && out_h < height as usize);
                assert_eq!(
                    height as usize % 8,
                    1,
                    "1-row last band exercises stale lanes"
                );
            }
            let (rows, cols) = (out_h / PATCH_SIZE, out_w / PATCH_SIZE);
            let clip = processor.video_patches(&refs, usize::MAX).unwrap();
            let mut alone = Vec::new();
            for frame in &frames {
                let weights = (!expect_kept)
                    .then(|| NemotronOmniProcessor::patch_weights(width, height, rows, cols))
                    .transpose()
                    .unwrap();
                NemotronOmniProcessor::grid_patches(
                    frame,
                    weights.as_ref(),
                    (width, height),
                    cols,
                    |_, values| {
                        alone.extend_from_slice(values);
                    },
                )
                .unwrap();
            }
            let clip: Vec<u32> = clip
                .encoder_input
                .as_f32()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let alone: Vec<u32> = alone.iter().map(|v| v.to_bits()).collect();
            assert_eq!(clip, alone, "{width}x{height}");
        }
    }

    #[test]
    fn a_packed_clip_at_its_planned_size_holds_each_frame_resized() {
        let (width, height) = (576_u32, 448_u32);
        let processor = NemotronOmniProcessor::new();
        assert_eq!(processor.plan_video_size(width, height), (448, 576));
        assert!(NemotronOmniProcessor::keeps_grid(width, height, 28, 36));
        let frames = distinct_frames_of(width, height);
        let clip = processor
            .video_patches(&frame_refs_of(&frames, width, height), usize::MAX)
            .unwrap();
        let expected: Vec<u32> = frames
            .iter()
            .flat_map(|frame| resized_patches(frame, (width, height), (28, 36)))
            .map(f32::to_bits)
            .collect();
        let clip: Vec<u32> = clip
            .encoder_input
            .flat_f32()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(clip, expected);
    }

    #[test]
    fn a_kept_clip_frame_of_the_wrong_length_is_refused_as_the_resize_refuses_it() {
        let (width, height) = (576_u32, 448_u32);
        let mut frames = distinct_frames_of(width, height);
        let short = frames[1].len() - 3;
        frames[1].truncate(short);
        let refused = NemotronOmniProcessor::new()
            .video_patches(&frame_refs_of(&frames, width, height), usize::MAX)
            .err();
        let expected = format!(
            "torch bicubic RGB source has {} bytes, expected {} for 576x448",
            576 * 448 * 3 - 3,
            576 * 448 * 3
        );
        assert!(
            matches!(&refused, Some(TransformError::ShapeError(text)) if *text == expected),
            "{refused:?}"
        );
    }

    #[test]
    fn an_image_that_keeps_one_side_is_resized_on_every_path() {
        let processor = NemotronOmniProcessor::new();
        for (width, height) in [(1920_u32, 1080_u32), (1080, 1920)] {
            let (rows, cols) = processor.plan_grid(width, height).unwrap();
            assert!(
                (cols * PATCH_SIZE == width as usize) != (rows * PATCH_SIZE == height as usize),
                "{width}x{height} keeps one side"
            );
            assert!(!NemotronOmniProcessor::keeps_grid(
                width, height, rows, cols
            ));
            let raw: Vec<u8> = (0..width * height * 3)
                .map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8)
                .collect();
            let image =
                DynamicImage::from(image::RgbImage::from_raw(width, height, raw.clone()).unwrap());
            let expected = resized_patches(&raw, (width, height), (rows, cols));
            let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            let floats = processor.preprocess(&[&image]).unwrap();
            assert_eq!(
                bits(&floats.encoder_input.flat_f32()),
                bits(&expected),
                "{width}x{height} float path"
            );
            let dtype = EncoderDtype::BFloat16;
            let wire = processor
                .preprocess_wire(&[&image], dtype)
                .expect("the packed layout writes this dtype in one pass")
                .unwrap();
            let mut words = vec![0_u8; expected.len() * dtype.element_size()];
            write_floats(&mut words, &expected, dtype);
            assert_eq!(
                wire.encoder_input.into_bytes_as(dtype).unwrap(),
                words,
                "{width}x{height} wire"
            );
        }
    }

    #[test]
    fn a_reference_clip_frame_reads_as_the_frame_sent_alone() {
        let frames = distinct_frames();
        each_frame_reads_as_sent_alone(&processor("omni"), &frame_refs(&frames));
    }

    #[test]
    fn a_reference_clip_at_its_planned_size_reads_each_frame_alone() {
        let omni = processor("omni");
        let (out_h, out_w) = omni.plan_video_size(45, 37);
        let (width, height) = (u32::try_from(out_w).unwrap(), u32::try_from(out_h).unwrap());
        assert_eq!(
            omni.plan_video_size(width, height),
            (out_h, out_w),
            "a planned size plans to itself"
        );
        let frames = distinct_frames_of(width, height);
        each_frame_reads_as_sent_alone(&omni, &frame_refs_of(&frames, width, height));
    }

    fn each_frame_reads_as_sent_alone(omni: &NemotronOmniProcessor, refs: &[RgbFrameRef<'_>]) {
        let clip = VideoClipOptions::sampled_at(30.0);
        let sampling = VideoSamplingInfo {
            source_fps: 30.0,
            frame_indices: (0..refs.len()).collect(),
        };
        let one = VideoSamplingInfo {
            source_fps: 30.0,
            frame_indices: vec![0],
        };
        let bits = |out: PreprocessedEncoderInputs| -> Vec<u32> {
            out.encoder_input
                .as_f32()
                .iter()
                .map(|v| v.to_bits())
                .collect()
        };
        let all = bits(
            omni.preprocess_video_rgb_sampled(refs, &clip, Some(&sampling))
                .unwrap(),
        );
        let n = all.len() / refs.len();
        for (i, frame) in refs.iter().enumerate() {
            let frame = std::slice::from_ref(frame);
            let alone = bits(
                omni.preprocess_video_rgb_sampled(frame, &clip, Some(&one))
                    .unwrap(),
            );
            assert_eq!(all[i * n..(i + 1) * n], alone[..], "frame {i}");
        }
    }

    fn config(kind: &str) -> Value {
        let mut config = json!({
            "patch_size": 16, "downsample_ratio": 0.5, "force_image_size": 512,
            "use_thumbnail": true, "norm_mean": CLIP_MEAN, "norm_std": CLIP_STD,
            "vision_config": {"args": {}}
        });
        match kind {
            "v2" => {}
            "omni" => {
                config["vision_config"] = json!({
                    "args": {"min_num_patches": 1024, "max_num_patches": 13312},
                    "video_target_num_patches": 1024,
                    "video_temporal_patch_size": 2,
                    "video_maintain_aspect_ratio": true
                });
            }
            "super" => {
                config["use_thumbnail"] = json!(false);
                config["vision_config"] = json!({
                    "args": {"min_num_patches": 1024, "max_num_patches": 13312},
                    "video_temporal_patch_size": 2,
                    "video_target_num_patches": null
                });
            }
            other => panic!("{other}"),
        }
        config
    }

    fn processor(kind: &str) -> NemotronOmniProcessor {
        NemotronOmniProcessor::reference(
            NemotronGeometry::from_model_config(&config(kind)).unwrap(),
        )
    }

    fn ints(value: Option<&ModelSpecificValue>) -> Vec<i64> {
        match value {
            Some(ModelSpecificValue::IntTensor { data, .. } | ModelSpecificValue::IntVec(data)) => {
                data.clone()
            }
            Some(ModelSpecificValue::TupleVec(pairs)) => pairs
                .iter()
                .flat_map(|&(a, b)| [i64::from(a), i64::from(b)])
                .collect(),
            other => panic!("integers expected, got {other:?}"),
        }
    }

    #[test]
    fn reads_each_checkpoints_geometry() {
        let v2 = processor("v2").geometry;
        assert_eq!(v2.dynamic, None);
        assert_eq!(v2.video_frame_size, VideoFrameSize::Square);
        assert_eq!((v2.video_temporal_patch_size, v2.tile_tokens()), (1, 256));
        let omni = processor("omni").geometry;
        assert_eq!(omni.dynamic, Some((1024, 13312)));
        assert_eq!(
            omni.video_frame_size,
            VideoFrameSize::Patches {
                patches: 1024,
                keep_aspect: true
            }
        );
        assert_eq!(omni, NemotronOmniProcessor::new().geometry);
        let sup = processor("super").geometry;
        assert_eq!(
            (sup.video_frame_size, sup.video_temporal_patch_size),
            (VideoFrameSize::Square, 2)
        );

        let mut sized = config("omni");
        sized["vision_config"]["video_target_num_patches"] = Value::Null;
        sized["vision_config"]["video_target_img_size"] = json!(500);
        assert_eq!(
            NemotronGeometry::from_model_config(&sized)
                .unwrap()
                .video_frame_size,
            VideoFrameSize::Patches {
                patches: 32 * 32,
                keep_aspect: true
            }
        );
        sized["vision_config"]["video_target_num_patches"] = json!(1024);
        assert_eq!(
            NemotronGeometry::from_model_config(&sized),
            Err(NemotronConfigError::Invalid(
                "/vision_config/video_target_img_size"
            ))
        );
        let mut broken = config("v2");
        broken.as_object_mut().unwrap().remove("norm_std");
        assert_eq!(
            NemotronGeometry::from_model_config(&broken),
            Err(NemotronConfigError::Missing("/norm_std"))
        );
        broken["norm_std"] = json!([0.0, 1.0, 1.0]);
        assert_eq!(
            NemotronGeometry::from_model_config(&broken),
            Err(NemotronConfigError::Invalid("/norm_std"))
        );
        broken["norm_std"] = json!([1.0, -0.5, 1.0]);
        assert_eq!(
            NemotronGeometry::from_model_config(&broken),
            Err(NemotronConfigError::Invalid("/norm_std"))
        );
        let mut fractional = config("omni");
        fractional["vision_config"]["args"]["max_num_patches"] = json!(0.5);
        assert_eq!(
            NemotronGeometry::from_model_config(&fractional),
            Err(NemotronConfigError::Invalid(
                "/vision_config/args/max_num_patches"
            ))
        );
        // The engine's dynamic tiler takes no shuffle but 2x2, and a null
        // minimum still names dynamic resolution.
        let mut fourfold = config("omni");
        fourfold["downsample_ratio"] = json!(0.25);
        assert_eq!(
            NemotronGeometry::from_model_config(&fourfold),
            Err(NemotronConfigError::Invalid("/downsample_ratio"))
        );
        let mut tiled = config("v2");
        tiled["downsample_ratio"] = json!(0.25);
        assert_eq!(
            NemotronGeometry::from_model_config(&tiled).map(|g| g.shuffle()),
            Ok(4)
        );
        let mut unset = config("omni");
        unset["vision_config"]["args"]["min_num_patches"] = Value::Null;
        assert_eq!(
            NemotronGeometry::from_model_config(&unset),
            Err(NemotronConfigError::Missing(
                "/vision_config/args/min_num_patches"
            ))
        );
        // A frame side whose patch count does not fit is refused, not wrapped.
        let mut huge = config("v2");
        huge["vision_config"]["video_target_img_size"] = json!(1_u64 << 36);
        assert_eq!(
            NemotronGeometry::from_model_config(&huge),
            Err(NemotronConfigError::Invalid(
                "/vision_config/video_target_img_size"
            ))
        );
    }

    /// Reference dynamic images: one flat patch batch whatever their sizes,
    /// with each image's resized grid, token count and patch count.
    #[test]
    fn sizes_dynamic_images_into_one_flat_batch() {
        let processor = processor("omni");
        let images = [
            &DynamicImage::new_rgb8(640, 480),
            &DynamicImage::new_rgb8(1920, 1080),
        ];
        let context = |token_budget| VisionPreprocessingContext { token_budget };
        let out = processor
            .preprocess_with_context(&images, &context(None))
            .unwrap();
        assert_eq!(out.encoder_input.shape(), &[9360, 3 * 16 * 16]);
        assert_eq!(out.feature_token_counts, [300, 2040]);
        assert_eq!(
            ints(out.model_specific.get("imgs_sizes")),
            vec![480, 640, 1088, 1920]
        );
        assert_eq!(
            ints(out.model_specific.get("num_tokens_per_image")),
            vec![300, 2040]
        );
        assert_eq!(
            ints(out.model_specific.get("image_num_patches")),
            vec![1200, 8160]
        );
        let budgeted = processor
            .preprocess_with_context(&images[..1], &context(Some(303)))
            .unwrap();
        assert_eq!(budgeted.encoder_input.shape(), &[1140, 3 * 16 * 16]);
        let joined = processor
            .preprocess_with_context(&[images[0], images[0]], &context(None))
            .unwrap();
        assert_eq!(joined.encoder_input.shape(), &[2400, 3 * 16 * 16]);
    }

    #[test]
    fn plans_the_reference_tiles() {
        let processor = processor("v2");
        let tiles = |w, h| processor.plan_tiles(w, h);
        assert_eq!(tiles(1920, 1080), (4, 2));
        assert_eq!(tiles(640, 480), (4, 3));
        assert_eq!(tiles(512, 512), (1, 1));
        assert_eq!(tiles(300, 1200), (1, 4));
        assert_eq!(tiles(1024, 1024), (2, 2));
        assert_eq!(processor.calculate_num_tokens(1920, 1080).unwrap(), 9 * 256);
    }

    #[test]
    fn cuts_tiles_row_by_row_and_appends_the_thumbnail() {
        let processor = processor("v2");
        let mut image = image::RgbImage::new(1024, 512);
        for (x, _, px) in image.enumerate_pixels_mut() {
            *px = image::Rgb([if x < 512 { 0 } else { 255 }; 3]);
        }
        let image = DynamicImage::from(image);
        let out = processor
            .preprocess(&[&image, &DynamicImage::new_rgb8(512, 512)])
            .unwrap();
        assert_eq!(out.encoder_input.shape(), &[4, 3, 512, 512]);
        assert_eq!(out.feature_token_counts, [768, 256]);
        assert_eq!(
            ints(out.model_specific.get("image_num_patches")),
            vec![3, 1]
        );
        let values = out.encoder_input.as_f32();
        let normalized = |v: f32| (v / 255.0 - CLIP_MEAN[0] as f32) / CLIP_STD[0] as f32;
        let (black, white) = (normalized(0.0), normalized(255.0));
        assert_eq!((values[[0, 0, 0, 0]], values[[1, 0, 0, 0]]), (black, white));
        assert_eq!(values[[2, 0, 0, 0]], black);
        assert!((values[[2, 0, 0, 511]] - white).abs() < 1e-4);
    }

    #[test]
    fn sends_frames_with_their_times() {
        let frames: Vec<Vec<u8>> = [10_u8, 120, 240]
            .iter()
            .map(|&v| vec![v; 32 * 32 * 3])
            .collect();
        let refs: Vec<_> = frames
            .iter()
            .map(|data| RgbFrameRef {
                width: 32,
                height: 32,
                data,
            })
            .collect();
        // The frame duration is the source's, not the sampled rate's.
        let clip = VideoClipOptions::sampled_at(2.0);
        let sampling = VideoSamplingInfo {
            source_fps: 30.0,
            frame_indices: vec![0, 15, 29],
        };
        let omni = processor("omni")
            .preprocess_video_rgb_sampled(&refs, &clip, Some(&sampling))
            .unwrap();
        // A 32x32 frame is a 32x32-patch grid; two tubelets (the third frame
        // is padded by the engine) of 256 tokens.
        assert_eq!(omni.encoder_input.shape(), &[3, 3, 512, 512]);
        assert_eq!(omni.feature_token_counts, [2 * 256]);
        // The engine reads each tensor's leading axis as the clip.
        let tensor = |inputs: &PreprocessedEncoderInputs, key: &str| match inputs
            .model_specific
            .get(key)
        {
            Some(ModelSpecificValue::IntTensor { data, shape }) => (data.clone(), shape.clone()),
            other => panic!("{key}: {other:?}"),
        };
        let side_tensors = |inputs: &PreprocessedEncoderInputs| {
            ["video_num_patches", "frames_indices", "frame_duration_ms"]
                .map(|key| tensor(inputs, key))
        };
        assert_eq!(
            side_tensors(&omni),
            [
                (vec![3], vec![1]),
                (vec![0, 15, 29], vec![1, 3]),
                (vec![33], vec![1]),
            ]
        );
        let values = omni.encoder_input.as_f32();
        let first = |frame: usize| values[[frame, 0, 0, 0]];
        assert!(first(0) < first(1) && first(1) < first(2));
        // The same clip as image frames keeps its sampling.
        let images: Vec<_> = frames
            .iter()
            .map(|data| image::RgbImage::from_raw(32, 32, data.clone()).unwrap())
            .map(DynamicImage::from)
            .collect();
        let from_images = processor("omni")
            .preprocess_video_sampled(&images, &clip, Some(&sampling))
            .unwrap();
        assert_eq!(from_images.encoder_input.as_f32(), values);
        assert_eq!(from_images.feature_token_counts, omni.feature_token_counts);
        assert_eq!(side_tensors(&from_images), side_tensors(&omni));
        // One frame per tubelet on V2.
        assert_eq!(
            processor("v2")
                .preprocess_video_rgb_sampled(&refs, &clip, Some(&sampling))
                .unwrap()
                .feature_token_counts,
            [3 * 256]
        );
        assert!(processor("omni")
            .preprocess_video_rgb(&refs, &clip)
            .is_err());
        assert!(processor("omni").preprocess_video(&images, &clip).is_err());
        // A frame already at the target size still has its buffer checked.
        let short = vec![0u8; 512 * 512 * 3 - 1];
        let frame = [RgbFrameRef {
            width: 512,
            height: 512,
            data: &short,
        }];
        let one = VideoSamplingInfo {
            source_fps: 30.0,
            frame_indices: vec![0],
        };
        assert!(processor("omni")
            .preprocess_video_rgb_sampled(&frame, &clip, Some(&one))
            .is_err());
    }

    fn assert_the_one_pass_wire_is_the_written_tensor(batch: &[&DynamicImage], case: &str) {
        let processor = NemotronOmniProcessor::new();
        for dtype in [EncoderDtype::BFloat16, EncoderDtype::Float32] {
            let two_pass = processor.preprocess(batch).unwrap();
            assert!(
                matches!(two_pass.encoder_input, EncoderInput::F32(_)),
                "{case}"
            );
            let one_pass = processor
                .preprocess_wire(batch, dtype)
                .expect("the dtype is written in one pass")
                .unwrap();
            assert!(
                matches!(&one_pass.encoder_input, EncoderInput::Wire { dtype: own, .. } if *own == dtype),
                "{case} {dtype}: no wire of its dtype"
            );
            assert_eq!(
                one_pass.encoder_input.shape(),
                two_pass.encoder_input.shape(),
                "{case} {dtype}"
            );
            assert_eq!(
                one_pass.feature_token_counts, two_pass.feature_token_counts,
                "{case} {dtype}"
            );
            assert_eq!(one_pass.item_sizes, two_pass.item_sizes, "{case} {dtype}");
            assert_eq!(
                one_pass.model_specific.len(),
                two_pass.model_specific.len(),
                "{case} {dtype}"
            );
            for (key, value) in &two_pass.model_specific {
                assert_eq!(
                    format!("{:?}", one_pass.model_specific[key]),
                    format!("{value:?}"),
                    "{case} {dtype} {key}"
                );
            }
            let expected = two_pass.encoder_input.into_bytes_as(dtype).unwrap();
            assert!(!expected.is_empty(), "{case} {dtype}");
            let wire = one_pass.encoder_input.into_bytes_as(dtype).unwrap();
            assert!(
                wire == expected,
                "{case} {dtype}: the one-pass wire differs from the written tensor"
            );
        }
    }

    #[test]
    fn the_one_pass_wire_is_the_float_tensor_written_in_bfloat16_and_float32() {
        use crate::test_support::{lcg_bytes, lcg_rgb_image};
        let gray = DynamicImage::ImageLuma8(
            image::GrayImage::from_raw(99, 101, lcg_bytes(99 * 101, 7)).unwrap(),
        );
        let translucent = DynamicImage::ImageRgba8(
            image::RgbaImage::from_raw(121, 90, lcg_bytes(121 * 90 * 4, 8)).unwrap(),
        );
        let pixel = lcg_rgb_image(1, 1, 1);
        let small = lcg_rgb_image(7, 5, 2);
        let patch = lcg_rgb_image(16, 16, 3);
        let odd = lcg_rgb_image(333, 197, 4);
        let wide = lcg_rgb_image(1200, 60, 5);
        let tall = lcg_rgb_image(60, 1200, 6);
        let processor = NemotronOmniProcessor::new();
        for image in [&wide, &tall] {
            assert!(processor.plan_grid(image.width(), image.height()).is_some());
        }
        for (case, batch) in [
            ("1x1", vec![&pixel]),
            ("7x5", vec![&small]),
            ("16x16", vec![&patch]),
            ("333x197", vec![&odd]),
            ("1200x60", vec![&wide]),
            ("60x1200", vec![&tall]),
            ("gray 99x101", vec![&gray]),
            ("rgba 121x90", vec![&translucent]),
            ("a batch of three sizes", vec![&odd, &pixel, &wide]),
        ] {
            assert_the_one_pass_wire_is_the_written_tensor(&batch, case);
        }
    }

    #[test]
    fn the_one_pass_wire_serves_packed_images_in_bfloat16_and_float32_alone() {
        let packed = NemotronOmniProcessor::new();
        let thin = DynamicImage::ImageRgb8(image::RgbImage::new(1, 300_000));
        assert_eq!(packed.plan_grid(1, 300_000), None);
        assert!(matches!(
            packed.preprocess(&[]),
            Err(TransformError::EmptyBatch)
        ));
        for (case, batch) in [("empty", vec![]), ("1x300000", vec![&thin])] {
            let float = packed.preprocess(&batch).map(drop).unwrap_err();
            for dtype in [EncoderDtype::BFloat16, EncoderDtype::Float32] {
                let wire = packed
                    .preprocess_wire(&batch, dtype)
                    .expect("the dtype is written in one pass")
                    .map(drop)
                    .unwrap_err();
                assert_eq!(wire.to_string(), float.to_string(), "{case} {dtype}");
            }
        }
        let image = DynamicImage::ImageRgb8(image::RgbImage::new(64, 48));
        assert!(packed
            .preprocess_wire(&[&image], EncoderDtype::Uint8)
            .is_none());
        assert_eq!(
            packed
                .preprocess_wire(&[&image], EncoderDtype::Float16)
                .is_some(),
            f16c_kernel_runs()
        );
        for dtype in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float16,
            EncoderDtype::Float32,
        ] {
            for kind in ["v2", "omni"] {
                let reference = NemotronOmniProcessor::reference(
                    NemotronGeometry::from_model_config(&config(kind)).unwrap(),
                );
                assert!(
                    reference.preprocess_wire(&[&image], dtype).is_none(),
                    "{kind} {dtype}"
                );
                assert!(matches!(
                    reference.preprocess(&[&image]).unwrap().encoder_input,
                    EncoderInput::F32(_)
                ));
            }
        }
        let frames = distinct_frames();
        let clip = packed
            .preprocess_video_rgb(&frame_refs(&frames), &VideoClipOptions::sampled_at(30.0))
            .unwrap();
        assert!(matches!(clip.encoder_input, EncoderInput::F32(_)));
    }

    #[test]
    fn a_plan_whose_values_pass_usize_is_no_plan() {
        let plan = PackedPlan::of(vec![(32, 32), (2, 4)]).unwrap();
        assert_eq!((plan.patches, plan.values), (1032, 1032 * PATCH_VALUES));
        assert!(PackedPlan::of(vec![(usize::MAX, 2)]).is_none());
        assert!(PackedPlan::of(vec![(usize::MAX, 1), (1, 1)]).is_none());
        assert!(PackedPlan::of(vec![(usize::MAX / PATCH_VALUES + 1, 1)]).is_none());
        assert!(PackedPlan::of(vec![(usize::MAX / PATCH_VALUES, 1)]).is_some());
    }

    #[test]
    fn a_packed_plan_is_served_and_a_wire_past_usize_is_refused() {
        let small = PackedPlan::of(vec![(2, 2)]).unwrap();
        assert!(small.floats().unwrap().capacity() >= 4 * PATCH_VALUES);
        let past_usize = PackedPlan::of(vec![(usize::MAX / PATCH_VALUES, 1)]).unwrap();
        for dtype in [EncoderDtype::BFloat16, EncoderDtype::Float32] {
            assert_eq!(
                small.wire(dtype).unwrap().len(),
                4 * PATCH_VALUES * dtype.element_size()
            );
            let wire = past_usize.wire(dtype);
            assert!(
                matches!(&wire, Err(TransformError::ReserveRefused(message))
                    if message.ends_with(": its size overflows usize")),
                "{dtype}: {wire:?}"
            );
        }
    }

    #[test]
    fn a_kept_grid_bfloat16_wire_writes_every_byte_value_and_edge_grid() {
        let writer = kept_bf16_writer(CLIP_MEAN, CLIP_STD)
            .expect("CLIP normalization reproduces every reference bfloat16 word");
        let mut single = [0xAA_u8; 512];
        let ramp: [u8; 256] = std::array::from_fn(|i| i as u8);
        for channel in 0..3 {
            writer.write_run(&mut single, &ramp, channel);
            let mean = CLIP_MEAN[channel] as f32;
            let std = CLIP_STD[channel] as f32;
            for (value, word) in single.as_chunks::<2>().0.iter().enumerate() {
                let expected = f32_to_bf16_bits((value as f32 / 255.0 - mean) / std).to_le_bytes();
                assert_eq!(*word, expected, "channel {channel}, byte {value}");
            }
        }
        let run_bytes = PATCH_VALUES * EncoderDtype::BFloat16.element_size();
        for (rows, cols) in [(1, 1), (1, 7), (5, 1), (2, 2), (3, 11), (12, 2), (4, 6)] {
            let (width, height) = (cols * PATCH_SIZE, rows * PATCH_SIZE);
            let raw: Vec<u8> = (0..width * height * 3)
                .map(|i| ((i as u32).wrapping_mul(2_654_435_761) >> 24) as u8)
                .collect();
            let expected_floats =
                resized_patches(&raw, (width as u32, height as u32), (rows, cols));
            let mut expected = vec![0_u8; expected_floats.len() * 2];
            write_floats(&mut expected, &expected_floats, EncoderDtype::BFloat16);
            let mut actual = vec![0xAA_u8; expected.len()];
            let mut runs = actual.chunks_exact_mut(run_bytes);
            write_kept_half_patches(
                &raw,
                (width, height),
                cols,
                &mut runs,
                &writer,
                expected_floats.len(),
            )
            .unwrap();
            assert!(runs.next().is_none(), "{rows}x{cols}: every run consumed");
            assert!(actual == expected, "{rows}x{cols} kept-grid bytes");
        }
        let mut out = vec![0_u8; run_bytes];
        let mut runs = out.chunks_exact_mut(run_bytes);
        let err = write_kept_half_patches(
            &[0; 16 * 16 * 3 - 3],
            (16, 16),
            1,
            &mut runs,
            &writer,
            PATCH_VALUES,
        )
        .unwrap_err();
        assert!(
            matches!(&err, TransformError::ShapeError(msg)
                if msg == "torch bicubic RGB source has 765 bytes, expected 768 for 16x16"),
            "{err:?}"
        );
        let mut short_out = vec![0_u8; run_bytes];
        let mut short_runs = short_out.chunks_exact_mut(run_bytes);
        let err = write_kept_half_patches(
            &vec![7; 32 * 16 * 3],
            (32, 16),
            2,
            &mut short_runs,
            &writer,
            PATCH_VALUES,
        )
        .unwrap_err();
        assert!(
            matches!(&err, TransformError::ShapeError(msg)
                if msg.contains("more Nemotron-H Omni patch values")),
            "{err:?}"
        );
    }

    #[test]
    fn bfloat16_and_float32_wires_take_direct_kept_and_resized_roads() {
        use crate::{test_support::lcg_rgb_image, vision::rgb_runs::split_counts};

        let processor = NemotronOmniProcessor::new();
        let kept_512 = lcg_rgb_image(512, 512, 10);
        let kept_640 = lcg_rgb_image(640, 480, 11);
        let kept_tall = lcg_rgb_image(480, 640, 12);
        let off_w_lo = lcg_rgb_image(511, 512, 14);
        let off_h_lo = lcg_rgb_image(512, 511, 15);
        let off_w_hi = lcg_rgb_image(513, 512, 16);
        let off_h_hi = lcg_rgb_image(512, 513, 17);
        let resized_256 = lcg_rgb_image(256, 256, 18);
        let resized_small = lcg_rgb_image(16, 16, 19);

        static REUSE_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        buffer_pool::with_pool(&REUSE_POOL, || {
            let larger = processor
                .preprocess_wire(&[&kept_640], EncoderDtype::BFloat16)
                .unwrap()
                .unwrap()
                .encoder_input
                .into_bytes_as(EncoderDtype::BFloat16)
                .unwrap();
            let recycled_ptr = larger.as_ptr();
            let recycled_cap = larger.capacity();
            buffer_pool::recycle(larger);
            assert_eq!(
                REUSE_POOL.held(),
                recycled_cap,
                "pool holds the recycled 640x480 wire"
            );
            let reused = processor
                .preprocess_wire(&[&kept_512], EncoderDtype::BFloat16)
                .unwrap()
                .unwrap()
                .encoder_input
                .into_bytes_as(EncoderDtype::BFloat16)
                .unwrap();
            assert_eq!(
                REUSE_POOL.held(),
                0,
                "smaller 512x512 wire took the pooled buffer"
            );
            assert_eq!(
                reused.as_ptr(),
                recycled_ptr,
                "smaller 512x512 wire reused the recycled allocation"
            );
            let expected = processor
                .preprocess(&[&kept_512])
                .unwrap()
                .encoder_input
                .into_bytes_as(EncoderDtype::BFloat16)
                .unwrap();
            assert!(reused == expected, "reused 512x512 wire bytes");
        });

        #[cfg(target_arch = "x86_64")]
        let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let has_avx2 = false;

        let cases = [
            ("kept 512x512", vec![&kept_512], 32 * 32, 1, 32, 0),
            ("kept 640x480", vec![&kept_640], 30 * 40, 1, 30, 0),
            ("kept 480x640", vec![&kept_tall], 40 * 30, 1, 40, 0),
            ("resized 511x512", vec![&off_w_lo], 0, 0, 0, 1),
            ("resized 512x511", vec![&off_h_lo], 0, 0, 0, 1),
            ("resized 513x512", vec![&off_w_hi], 0, 0, 0, 1),
            ("resized 512x513", vec![&off_h_hi], 0, 0, 0, 1),
            ("resized 256x256", vec![&resized_256], 0, 0, 0, 1),
            ("resized 16x16", vec![&resized_small], 0, 0, 0, 1),
            (
                "mixed kept-resized-kept",
                vec![&kept_512, &resized_256, &kept_640],
                32 * 32 + 30 * 40,
                2,
                32 + 30,
                1,
            ),
            (
                "mixed resized-kept-resized",
                vec![&off_h_lo, &kept_512, &resized_small],
                32 * 32,
                1,
                32,
                2,
            ),
        ];
        for (
            label,
            batch,
            expected_kept_splits,
            expected_kept_imgs,
            expected_kept_strips,
            expected_resized_imgs,
        ) in &cases
        {
            for dtype in [EncoderDtype::BFloat16, EncoderDtype::Float32] {
                let before = split_counts();
                let before_bf16 = resized_bf16_entries();
                let before_f32 = resized_f32_entries();
                let before_kept_f32 = kept_f32_entries();
                let before_fused = kept_f32_fused_avx2_calls();
                let one_pass = processor
                    .preprocess_wire(batch, dtype)
                    .expect("packed layout serves bf16 and f32")
                    .unwrap();
                let after = split_counts();
                let after_bf16 = resized_bf16_entries();
                let after_f32 = resized_f32_entries();
                let after_kept_f32 = kept_f32_entries();
                let after_fused = kept_f32_fused_avx2_calls();
                let expected_bf16 = if dtype == EncoderDtype::BFloat16 && has_avx2 {
                    *expected_resized_imgs
                } else {
                    0
                };
                let expected_f32 = if dtype == EncoderDtype::Float32 && has_avx2 {
                    *expected_resized_imgs
                } else {
                    0
                };
                let expected_splits = if dtype == EncoderDtype::BFloat16 {
                    *expected_kept_splits
                } else {
                    0
                };
                let expected_kept_f32_imgs = if dtype == EncoderDtype::Float32 {
                    *expected_kept_imgs
                } else {
                    0
                };
                let expected_fused = if dtype == EncoderDtype::Float32 && kept_f32_avx2_runs() {
                    *expected_kept_strips
                } else {
                    0
                };
                assert_eq!(
                    after.whole - before.whole,
                    expected_splits,
                    "{label} {dtype}: whole-row split calls"
                );
                assert_eq!(
                    after_kept_f32 - before_kept_f32,
                    expected_kept_f32_imgs,
                    "{label} {dtype}: kept direct f32 calls"
                );
                assert_eq!(
                    after_fused - before_fused,
                    expected_fused,
                    "{label} {dtype}: fused kept f32 avx2 strip calls"
                );
                assert_eq!(
                    after_bf16 - before_bf16,
                    expected_bf16,
                    "{label} {dtype}: resized direct bf16 calls"
                );
                assert_eq!(
                    after_f32 - before_f32,
                    expected_f32,
                    "{label} {dtype}: resized direct f32 calls"
                );
                let two_pass = processor.preprocess(batch).unwrap();
                let expected = two_pass.encoder_input.into_bytes_as(dtype).unwrap();
                let actual = one_pass.encoder_input.into_bytes_as(dtype).unwrap();
                assert!(actual == expected, "{label} {dtype}: bytes");
            }
        }
    }

    #[test]
    fn kept_grid_bfloat16_wire_matches_float_path_across_formats_and_alpha() {
        use crate::test_support::lcg_bytes;

        let (w, h) = (512_u32, 512_u32);
        let n = (w * h) as usize;
        let b8 = lcg_bytes(n * 4, 21);
        let b16: Vec<u16> = lcg_bytes(n * 8, 22)
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&pair| u16::from_le_bytes(pair))
            .collect();
        let bf32: Vec<f32> = lcg_bytes(n * 4, 23)
            .iter()
            .map(|&v| f32::from(v) / 255.0)
            .collect();
        let mut rgba = b8[..n * 4].to_vec();
        for (i, px) in rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            px[3] = match i % 5 {
                0 => 0,
                1 => 1,
                2 => 128,
                3 => 254,
                _ => 255,
            };
        }
        let images: Vec<(&str, DynamicImage)> = vec![
            (
                "rgb8",
                DynamicImage::ImageRgb8(
                    image::RgbImage::from_raw(w, h, b8[..n * 3].to_vec()).unwrap(),
                ),
            ),
            (
                "rgba8",
                DynamicImage::ImageRgba8(image::RgbaImage::from_raw(w, h, rgba).unwrap()),
            ),
            (
                "luma8",
                DynamicImage::ImageLuma8(
                    image::GrayImage::from_raw(w, h, b8[..n].to_vec()).unwrap(),
                ),
            ),
            (
                "luma_a8",
                DynamicImage::ImageLumaA8(
                    image::GrayAlphaImage::from_raw(w, h, b8[..n * 2].to_vec()).unwrap(),
                ),
            ),
            (
                "rgb16",
                DynamicImage::ImageRgb16(
                    image::ImageBuffer::from_raw(w, h, b16[..n * 3].to_vec()).unwrap(),
                ),
            ),
            (
                "rgba16",
                DynamicImage::ImageRgba16(
                    image::ImageBuffer::from_raw(w, h, b16[..n * 4].to_vec()).unwrap(),
                ),
            ),
            (
                "luma16",
                DynamicImage::ImageLuma16(
                    image::ImageBuffer::from_raw(w, h, b16[..n].to_vec()).unwrap(),
                ),
            ),
            (
                "luma_a16",
                DynamicImage::ImageLumaA16(
                    image::ImageBuffer::from_raw(w, h, b16[..n * 2].to_vec()).unwrap(),
                ),
            ),
            (
                "rgb32f",
                DynamicImage::ImageRgb32F(
                    image::ImageBuffer::from_raw(w, h, bf32[..n * 3].to_vec()).unwrap(),
                ),
            ),
            (
                "rgba32f",
                DynamicImage::ImageRgba32F(
                    image::ImageBuffer::from_raw(w, h, bf32[..n * 4].to_vec()).unwrap(),
                ),
            ),
        ];
        for (label, image) in &images {
            assert_the_one_pass_wire_is_the_written_tensor(&[image], label);
        }
    }

    #[test]
    fn a_processor_with_another_normalization_gets_its_own_writer_or_falls_back() {
        use crate::{test_support::lcg_rgb_image, vision::rgb_runs::split_counts};

        let ramp: [u8; 256] = std::array::from_fn(|i| i as u8);
        let clip_writer = kept_bf16_writer(CLIP_MEAN, CLIP_STD).unwrap();
        let mut clip_words = [0_u8; 512];
        clip_writer.write_run(&mut clip_words, &ramp, 0);

        for (label, mean, std) in [
            ("half", [0.5; 3], [0.5; 3]),
            ("distinct", [0.1, 0.2, 0.3], [0.4, 0.5, 0.6]),
            // Channel 0 overflows `std * 255` in `f32`, so the packed form
            // disagrees and the scaled form serves it.
            (
                "scaled_fallback",
                [0.5, CLIP_MEAN[1], CLIP_MEAN[2]],
                [1e37, CLIP_STD[1], CLIP_STD[2]],
            ),
        ] {
            let writer = kept_bf16_writer(mean, std).expect(label);
            let mut written = [0_u8; 512];
            for channel in 0..3 {
                writer.write_run(&mut written, &ramp, channel);
                let m = mean[channel] as f32;
                let s = std[channel] as f32;
                for (value, word) in written.as_chunks::<2>().0.iter().enumerate() {
                    let expected = f32_to_bf16_bits((value as f32 / 255.0 - m) / s).to_le_bytes();
                    assert_eq!(*word, expected, "{label} channel {channel} byte {value}");
                }
            }
            writer.write_run(&mut written, &ramp, 0);
            assert_ne!(written, clip_words, "{label}: distinct from CLIP");
        }

        // Channel 0 overflows `std * 255` (packed fails); channel 1 hits a cancellation where `3 /
        // 255.0` and `3 * (1.0 / 255.0)` differ in `bfloat16` (scaled fails).
        let unmatchable_mean = [0.5, f64::from(3.0_f32 / 255.0), 0.5];
        let unmatchable_std = [1e37, 1e-7, 0.5];
        assert!(kept_bf16_writer(unmatchable_mean, unmatchable_std).is_none());

        let mut fallback = NemotronOmniProcessor::new();
        fallback.kept_bf16 = None;
        let image = lcg_rgb_image(512, 512, 30);
        let before = split_counts();
        let wire = fallback
            .preprocess_wire(&[&image], EncoderDtype::BFloat16)
            .unwrap()
            .unwrap();
        let after = split_counts();
        assert_eq!(after.whole - before.whole, 0, "fallback skips split_rows");
        let floats = fallback.preprocess(&[&image]).unwrap();
        let expected_bf16 = floats
            .encoder_input
            .into_bytes_as(EncoderDtype::BFloat16)
            .unwrap();
        assert!(
            wire.encoder_input
                .into_bytes_as(EncoderDtype::BFloat16)
                .unwrap()
                == expected_bf16
        );

        let reference_table: [[f32; 256]; 3] = std::array::from_fn(|channel| {
            std::array::from_fn(|value| {
                (value as f32 / 255.0 - CLIP_MEAN[channel] as f32) / CLIP_STD[channel] as f32
            })
        });
        let mut tables_only = NemotronOmniProcessor::new();
        tables_only.kept_bf16 = Some(Arc::new(
            WireWriter::of_table(&reference_table, EncoderDtype::BFloat16).unwrap(),
        ));
        let before = split_counts();
        let table_wire = tables_only
            .preprocess_wire(&[&image], EncoderDtype::BFloat16)
            .unwrap()
            .unwrap();
        let after = split_counts();
        assert_eq!(
            after.whole - before.whole,
            32 * 32,
            "table-only writer runs the direct kept-grid path"
        );
        assert!(
            table_wire
                .encoder_input
                .into_bytes_as(EncoderDtype::BFloat16)
                .unwrap()
                == expected_bf16,
            "table-only writer matches the float path"
        );

        let tiled = processor("v2");
        assert!(tiled.kept_bf16.is_none());
        for (w, h) in [(512, 512), (511, 512), (513, 512), (2048, 1536)] {
            let img = lcg_rgb_image(w, h, w + h);
            assert!(tiled
                .preprocess_wire(&[&img], EncoderDtype::BFloat16)
                .is_none());
            assert!(matches!(
                tiled.preprocess(&[&img]).unwrap().encoder_input,
                EncoderInput::F32(_)
            ));
        }
    }

    #[test]
    fn one_shared_processor_writes_kept_and_resized_wires_across_eight_threads() {
        use crate::test_support::lcg_rgb_image;

        let processor = Arc::new(NemotronOmniProcessor::new());
        let specs: [(u32, u32, EncoderDtype); 8] = [
            (512, 512, EncoderDtype::BFloat16),
            (640, 480, EncoderDtype::BFloat16),
            (480, 640, EncoderDtype::BFloat16),
            (512, 512, EncoderDtype::Float32),
            (256, 256, EncoderDtype::BFloat16),
            (511, 512, EncoderDtype::BFloat16),
            (640, 479, EncoderDtype::Float32),
            (512, 513, EncoderDtype::BFloat16),
        ];
        let images: Vec<_> = specs
            .iter()
            .enumerate()
            .map(|(i, &(w, h, _))| lcg_rgb_image(w, h, 100 + i as u32))
            .collect();
        let expected: Vec<Vec<u8>> = images
            .iter()
            .zip(&specs)
            .map(|(img, &(_, _, dtype))| {
                processor
                    .preprocess(&[img])
                    .unwrap()
                    .encoder_input
                    .into_bytes_as(dtype)
                    .unwrap()
            })
            .collect();

        std::thread::scope(|scope| {
            let handles: Vec<_> = images
                .iter()
                .zip(&specs)
                .zip(&expected)
                .enumerate()
                .map(|(i, ((img, &(_, _, dtype)), expected))| {
                    let shared = Arc::clone(&processor);
                    let cloned = (*processor).clone();
                    scope.spawn(move || {
                        let proc_ref: &NemotronOmniProcessor =
                            if i % 2 == 0 { &shared } else { &cloned };
                        for _ in 0..3 {
                            let actual = proc_ref
                                .preprocess_wire(&[img], dtype)
                                .unwrap()
                                .unwrap()
                                .encoder_input
                                .into_bytes_as(dtype)
                                .unwrap();
                            assert!(actual == *expected, "thread {i} {dtype}");
                        }
                    })
                })
                .collect();
            for h in handles {
                h.join().expect("worker thread");
            }
        });
    }

    #[test]
    fn resized_bf16_direct_wire_matches_float_path_across_edges_and_dirty_buffers() {
        use crate::test_support::{assert_same_bytes, lcg_rgb_image};

        #[cfg(target_arch = "x86_64")]
        {
            let patch_bytes = PATCH_VALUES * 2;
            let cols = 3usize;
            let out_w = cols * PATCH_SIZE;
            let mut strip: Vec<f32> = (0..PATCH_SIZE * out_w * 3)
                .map(|i| {
                    let base = ((i * 73 + 17) % 256) as f32;
                    if i % 5 == 0 {
                        base + 0.5
                    } else {
                        base + ((i % 7) as f32) * 0.125
                    }
                })
                .collect();
            let mean = CLIP_MEAN.map(|m| m as f32);
            let std = CLIP_STD.map(|s| s as f32);
            // Exact bfloat16 midpoints: even-LSB ties separate tie-to-even from half-up, odd-LSB
            // ties from dropping the lsb term.
            let midpoints: [(usize, f32, u32, u16); 6] = [
                (0, 19_530.0 / 4096.0, 0xbfdc_8000, 0xbfdc),
                (1, 72_002.0 / 4096.0, 0xbfbe_8000, 0xbfbe),
                (2, 11_180.0 / 4096.0, 0xbfb8_8000, 0xbfb8),
                (0, 21_722.0 / 4096.0, 0xbfdb_8000, 0xbfdc),
                (1, 99_721.0 / 4096.0, 0xbfb1_8000, 0xbfb2),
                (2, 103_444.0 / 4096.0, 0xbf8f_8000, 0xbf90),
            ];
            for (idx, &(c, x, want_bits, want_bf16)) in midpoints.iter().enumerate() {
                let norm = (x / 255.0 - mean[c]) / std[c];
                assert_eq!(norm.to_bits(), want_bits, "midpoint ch={c} x={x}");
                assert_eq!(norm.to_bits() & 0xffff, 0x8000, "exact tie ch={c} x={x}");
                assert_eq!(f32_to_bf16_bits(norm), want_bf16, "to-even ch={c} x={x}");
                let row = idx / 3;
                let lo_px = row * out_w + (idx % 3);
                let hi_px = row * out_w + 8 + (idx % 3);
                strip[lo_px * 3 + c] = x;
                strip[hi_px * 3 + c] = x;
            }
            let (pixels, _) = strip.as_chunks::<3>();
            let mut expected = Vec::with_capacity(cols * patch_bytes);
            for col in 0..cols {
                for c in 0..3 {
                    for dy in 0..PATCH_SIZE {
                        let row = &pixels[dy * out_w + col * PATCH_SIZE..][..PATCH_SIZE];
                        for v in normalized_block(row, c, mean[c], std[c]) {
                            expected.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
                        }
                    }
                }
            }

            let mut dirty_avx = vec![0xA5u8; cols * patch_bytes + 13];
            assert!(avx2::write_resized_bf16_strip(
                &strip,
                cols,
                &mut dirty_avx[..cols * patch_bytes].chunks_exact_mut(patch_bytes),
            ));
            assert_same_bytes(
                &dirty_avx[..cols * patch_bytes],
                &expected,
                "avx2 strip with midpoints",
            );
            assert!(dirty_avx[cols * patch_bytes..].iter().all(|&b| b == 0xA5));

            let mut dirty_scalar = vec![0xA5u8; cols * patch_bytes + 13];
            assert!(write_resized_bf16_strip_scalar(
                &strip,
                cols,
                &mut dirty_scalar[..cols * patch_bytes].chunks_exact_mut(patch_bytes),
            ));
            assert_same_bytes(
                &dirty_scalar[..cols * patch_bytes],
                &expected,
                "scalar strip with midpoints",
            );
            assert!(dirty_scalar[cols * patch_bytes..]
                .iter()
                .all(|&b| b == 0xA5));

            let mut short_runs = vec![0xA5u8; (cols - 1) * patch_bytes];
            assert!(!avx2::write_resized_bf16_strip(
                &strip,
                cols,
                &mut short_runs.chunks_exact_mut(patch_bytes),
            ));
            assert!(!write_resized_bf16_strip_scalar(
                &strip,
                cols,
                &mut short_runs.chunks_exact_mut(patch_bytes),
            ));
            assert!(!avx2::write_resized_bf16_strip(
                &strip[..strip.len() - 3],
                cols,
                &mut vec![0u8; cols * patch_bytes].chunks_exact_mut(patch_bytes),
            ));
            assert!(!write_resized_bf16_strip_scalar(
                &strip[..strip.len() - 3],
                cols,
                &mut vec![0u8; cols * patch_bytes].chunks_exact_mut(patch_bytes),
            ));
        }

        #[cfg(target_arch = "x86_64")]
        let expect_direct = std::arch::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let expect_direct = false;

        let proc = NemotronOmniProcessor::new();
        static RESIZED_DIRTY_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        for (w, h) in [
            (1u32, 1u32),
            (1, 17),
            (17, 1),
            (15, 15),
            (16, 16),
            (17, 17),
            (65, 15),
            (256, 256),
            (640, 479),
        ] {
            let img = lcg_rgb_image(w, h, w * 41 + h);
            let floats = proc.preprocess(&[&img]).unwrap().encoder_input;
            let want = floats.write_as(EncoderDtype::BFloat16);
            buffer_pool::with_pool(&RESIZED_DIRTY_POOL, || {
                let mut dirty = buffer_pool::take(want.len());
                dirty.fill(0xA5);
                let dirty_ptr = dirty.as_ptr();
                let dirty_cap = dirty.capacity();
                buffer_pool::recycle(dirty);
                assert_eq!(
                    RESIZED_DIRTY_POOL.held(),
                    dirty_cap,
                    "pool holds dirty {w}x{h}"
                );
                let before_entries = resized_bf16_entries();
                let got = proc
                    .preprocess_wire(&[&img], EncoderDtype::BFloat16)
                    .unwrap()
                    .unwrap()
                    .encoder_input
                    .into_bytes_as(EncoderDtype::BFloat16)
                    .unwrap();
                assert_eq!(
                    resized_bf16_entries() - before_entries,
                    usize::from(expect_direct),
                    "resized bf16 entry {w}x{h}"
                );
                assert_eq!(
                    RESIZED_DIRTY_POOL.held(),
                    0,
                    "resized bf16 wire took pooled buffer {w}x{h}"
                );
                assert_eq!(
                    got.as_ptr(),
                    dirty_ptr,
                    "resized bf16 wire reused dirty allocation {w}x{h}"
                );
                assert_same_bytes(&got, &want, &format!("dirty pool resized bf16 {w}x{h}"));
            });
            let before_f32 = resized_bf16_entries();
            assert_same_bytes(
                &proc
                    .preprocess_wire(&[&img], EncoderDtype::Float32)
                    .unwrap()
                    .unwrap()
                    .encoder_input
                    .into_bytes_as(EncoderDtype::Float32)
                    .unwrap(),
                &floats.write_as(EncoderDtype::Float32),
                &format!("resized f32 {w}x{h}"),
            );
            assert_eq!(
                resized_bf16_entries(),
                before_f32,
                "float32 stays off resized bf16 road {w}x{h}"
            );
            if f16c_kernel_runs() {
                assert_same_bytes(
                    &proc
                        .preprocess_wire(&[&img], EncoderDtype::Float16)
                        .unwrap()
                        .unwrap()
                        .encoder_input
                        .into_bytes_as(EncoderDtype::Float16)
                        .unwrap(),
                    &floats.write_as(EncoderDtype::Float16),
                    &format!("resized f16 {w}x{h}"),
                );
            } else {
                assert!(proc
                    .preprocess_wire(&[&img], EncoderDtype::Float16)
                    .is_none());
            }
            assert!(proc.preprocess_wire(&[&img], EncoderDtype::Uint8).is_none());
        }

        for (w, h) in [(0u32, 0u32), (0, 16), (16, 0)] {
            let empty = DynamicImage::new_rgb8(w, h);
            let want_err = proc.preprocess(&[&empty]).unwrap_err().to_string();
            for dtype in [EncoderDtype::BFloat16, EncoderDtype::Float32] {
                let got_err = proc
                    .preprocess_wire(&[&empty], dtype)
                    .unwrap()
                    .unwrap_err()
                    .to_string();
                assert_eq!(got_err, want_err, "zero {w}x{h} {dtype:?}");
            }
        }
    }

    #[test]
    fn direct_f32_wire_pins_kept_resized_downscale_mixed_and_scalar() {
        use crate::test_support::{assert_same_bytes, lcg_rgb_image};

        let proc = NemotronOmniProcessor::new();
        static F32_DIRTY_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        #[cfg(target_arch = "x86_64")]
        let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let has_avx2 = false;

        for (w, h) in [(512u32, 512u32), (640, 480), (1024, 256), (256, 1024)] {
            let img = lcg_rgb_image(w, h, w * 13 + h);
            let want = proc
                .preprocess(&[&img])
                .unwrap()
                .encoder_input
                .write_as(EncoderDtype::Float32);
            let (before_kept, before_fused, before_res, before_bf) = (
                kept_f32_entries(),
                kept_f32_fused_avx2_calls(),
                resized_f32_entries(),
                resized_bf16_entries(),
            );
            buffer_pool::with_pool(&F32_DIRTY_POOL, || {
                let mut dirty = buffer_pool::take(want.len());
                dirty.fill(0xA5);
                let dirty_ptr = dirty.as_ptr();
                buffer_pool::recycle(dirty);
                let got = proc
                    .preprocess_wire(&[&img], EncoderDtype::Float32)
                    .unwrap()
                    .unwrap()
                    .encoder_input
                    .into_bytes_as(EncoderDtype::Float32)
                    .unwrap();
                assert_eq!(got.as_ptr(), dirty_ptr, "kept f32 reused dirty {w}x{h}");
                assert_same_bytes(&got, &want, &format!("kept f32 {w}x{h}"));
            });
            assert_eq!(kept_f32_entries() - before_kept, 1, "kept road {w}x{h}");
            let expected_strips = if kept_f32_avx2_runs() {
                h as usize / PATCH_SIZE
            } else {
                0
            };
            assert_eq!(
                kept_f32_fused_avx2_calls() - before_fused,
                expected_strips,
                "kept f32 avx2 strip calls {w}x{h}"
            );
            assert_eq!(resized_f32_entries() - before_res, 0, "no resize {w}x{h}");
            assert_eq!(resized_bf16_entries() - before_bf, 0, "no bf16 {w}x{h}");
        }

        for (w, h, expect_downscale) in [
            (1u32, 1u32, false),
            (1, 320, false),
            (320, 1, false),
            (256, 256, false),
            (512, 500, false),
            (513, 511, false),
            (1000, 600, false),
            (2048, 2048, true),
            (1920, 1920, true),
            (5120, 1024, true),
        ] {
            if expect_downscale {
                let (rows, cols) = proc.plan_grids(&[(w, h)], None).unwrap()[0];
                let (pw, ph) = (cols * PATCH_SIZE, rows * PATCH_SIZE);
                assert!(
                    pw < w as usize && ph < h as usize,
                    "expected downscale on both sides for {w}x{h}, got {pw}x{ph}"
                );
            }
            let img = lcg_rgb_image(w, h, w * 31 + h);
            let want = proc
                .preprocess(&[&img])
                .unwrap()
                .encoder_input
                .write_as(EncoderDtype::Float32);
            let (before_kept, before_res, before_bf) = (
                kept_f32_entries(),
                resized_f32_entries(),
                resized_bf16_entries(),
            );
            buffer_pool::with_pool(&F32_DIRTY_POOL, || {
                let mut dirty = buffer_pool::take(want.len());
                dirty.fill(0xA5);
                let dirty_ptr = dirty.as_ptr();
                buffer_pool::recycle(dirty);
                let got = proc
                    .preprocess_wire(&[&img], EncoderDtype::Float32)
                    .unwrap()
                    .unwrap()
                    .encoder_input
                    .into_bytes_as(EncoderDtype::Float32)
                    .unwrap();
                assert_eq!(got.as_ptr(), dirty_ptr, "resized f32 reused dirty {w}x{h}");
                assert_same_bytes(&got, &want, &format!("resized f32 {w}x{h}"));
            });
            assert_eq!(kept_f32_entries() - before_kept, 0, "no kept {w}x{h}");
            assert_eq!(
                resized_f32_entries() - before_res,
                usize::from(has_avx2),
                "resized road {w}x{h}"
            );
            assert_eq!(resized_bf16_entries() - before_bf, 0, "no bf16 {w}x{h}");
        }

        let k0 = lcg_rgb_image(512, 512, 101);
        let r0 = lcg_rgb_image(256, 256, 202);
        let k1 = lcg_rgb_image(640, 480, 303);
        let batch = [&k0, &r0, &k1];
        let want_batch = proc
            .preprocess(&batch)
            .unwrap()
            .encoder_input
            .write_as(EncoderDtype::Float32);
        let (bk, br) = (kept_f32_entries(), resized_f32_entries());
        let got_batch = proc
            .preprocess_wire(&batch, EncoderDtype::Float32)
            .unwrap()
            .unwrap()
            .encoder_input
            .into_bytes_as(EncoderDtype::Float32)
            .unwrap();
        assert_eq!(kept_f32_entries() - bk, 2);
        assert_eq!(resized_f32_entries() - br, usize::from(has_avx2));
        assert_same_bytes(&got_batch, &want_batch, "mixed f32 batch");

        let all_strip: [u8; PATCH_SIZE * PATCH_SIZE * 3] =
            std::array::from_fn(|idx| ((idx / 3 + idx % 3 * 37) % 256) as u8);
        let mean_f = CLIP_MEAN.map(|m| m as f32);
        let std_f = CLIP_STD.map(|s| s as f32);
        let run_bytes = PATCH_VALUES * 4;
        let mut want_strip = vec![0xA5u8; run_bytes];
        strip_blocks(&all_strip, 1, &mut |place, block| {
            let slot = &mut want_strip[place * NORM_BLOCK * 4..(place + 1) * NORM_BLOCK * 4];
            for (dst, &val) in slot.as_chunks_mut::<4>().0.iter_mut().zip(block) {
                *dst = val.to_le_bytes();
            }
        });
        let mut got_scalar = vec![0x5Au8; run_bytes];
        assert!(write_kept_f32_strip_scalar(
            &all_strip,
            1,
            mean_f,
            std_f,
            &mut got_scalar.chunks_exact_mut(run_bytes),
        ));
        assert_same_bytes(&got_scalar, &want_strip, "kept f32 scalar strip all 256");
        let mut got_strip = vec![0x5Au8; run_bytes];
        assert!(write_kept_f32_strip(
            &all_strip,
            1,
            mean_f,
            std_f,
            &mut got_strip.chunks_exact_mut(run_bytes),
        ));
        assert_same_bytes(&got_strip, &want_strip, "kept f32 strip all 256");
        #[cfg(target_arch = "x86_64")]
        {
            let cols = 3usize;
            let run_bytes = PATCH_VALUES * EncoderDtype::Float32.element_size();
            let strip: Vec<f32> = (0..PATCH_SIZE * cols * PATCH_SIZE * 3)
                .map(|i| ((i * 37 + 11) % 256) as f32 + 0.125)
                .collect();
            let mut a = vec![0xA5u8; cols * run_bytes];
            let mut b = vec![0xA5u8; cols * run_bytes];
            assert!(write_resized_f32_strip_scalar(
                &strip,
                cols,
                &mut a.chunks_exact_mut(run_bytes),
            ));
            assert!(avx2::write_resized_f32_strip(
                &strip,
                cols,
                &mut b.chunks_exact_mut(run_bytes),
            ));
            assert_same_bytes(&b, &a, "resized f32 strip avx2 vs scalar");
            assert!(!avx2::write_resized_f32_strip(
                &strip[..12],
                cols,
                &mut b.chunks_exact_mut(run_bytes),
            ));
            let mut short_out = vec![0xA5u8; run_bytes];
            assert!(!avx2::write_resized_f32_strip(
                &strip,
                cols,
                &mut short_out.chunks_exact_mut(run_bytes),
            ));
        }
    }

    #[test]
    fn direct_f32_wire_writers_refuse_bad_source_length_and_short_runs() {
        let run_bytes = PATCH_VALUES * EncoderDtype::Float32.element_size();
        let mut out = vec![0_u8; run_bytes];
        let mut runs = out.chunks_exact_mut(run_bytes);
        let err =
            write_kept_f32_patches(&[0; 16 * 16 * 3 - 3], (16, 16), 1, &mut runs, PATCH_VALUES)
                .unwrap_err();
        assert!(
            matches!(&err, TransformError::ShapeError(msg)
                if msg == "torch bicubic RGB source has 765 bytes, expected 768 for 16x16"),
            "{err:?}"
        );
        let mut short_out = vec![0_u8; run_bytes];
        let mut short_runs = short_out.chunks_exact_mut(run_bytes);
        let err = write_kept_f32_patches(
            &vec![7; 32 * 16 * 3],
            (32, 16),
            2,
            &mut short_runs,
            2 * PATCH_VALUES,
        )
        .unwrap_err();
        assert!(
            matches!(&err, TransformError::ShapeError(msg)
                if msg == &format!("more Nemotron-H Omni patch values than the {} planned", 2 * PATCH_VALUES)),
            "{err:?}"
        );
        for (bad_w, bad_h, bad_cols) in [(0usize, 16usize, 0usize), (17, 16, 1), (16, 17, 1)] {
            let mut out = vec![0xA5_u8; run_bytes];
            let err = write_kept_f32_patches(
                &vec![7; bad_w * bad_h * 3],
                (bad_w, bad_h),
                bad_cols,
                &mut out.chunks_exact_mut(run_bytes),
                PATCH_VALUES,
            )
            .unwrap_err();
            assert!(
                matches!(&err, TransformError::ShapeError(msg)
                    if msg == &format!("kept Nemotron-H Omni grid {bad_w}x{bad_h} disagrees with {bad_cols} patch columns")),
                "bad grid {bad_w}x{bad_h} cols={bad_cols}: {err:?}"
            );
            assert!(
                out.iter().all(|&b| b == 0xA5),
                "bad grid {bad_w}x{bad_h} must leave buffer untouched"
            );
        }
        #[cfg(target_arch = "x86_64")]
        {
            let weights = TorchAaBicubicWeights::new(20, 20, 32, 16).unwrap();
            let mut out = vec![0_u8; run_bytes];
            let err = write_resized_f32_patches(
                &vec![7; 20 * 20 * 3],
                &weights,
                2,
                &mut out.chunks_exact_mut(run_bytes),
                2 * PATCH_VALUES,
            )
            .unwrap_err();
            assert!(
                matches!(&err, TransformError::ShapeError(msg)
                    if msg == &format!("more Nemotron-H Omni patch values than the {} planned", 2 * PATCH_VALUES)),
                "{err:?}"
            );
        }
    }

    #[test]
    fn kept_f32_fused_strip_matches_scalar_at_every_byte_channel_and_lane() {
        use crate::test_support::assert_same_bytes;
        let mean = CLIP_MEAN.map(|m| m as f32);
        let std = CLIP_STD.map(|s| s as f32);
        let run_bytes = PATCH_VALUES * 4;
        let expect_avx2 = kept_f32_avx2_runs();

        // 16 rotations form a Latin square so each byte 0..=255 visits all 16 SIMD lanes per channel.
        let cols = 16usize;
        let width = cols * PATCH_SIZE;
        let mut strip = vec![0_u8; PATCH_SIZE * width * 3];
        for rot in 0..PATCH_SIZE {
            for dy in 0..PATCH_SIZE {
                for lane in 0..PATCH_SIZE {
                    let base = ((dy * PATCH_SIZE + ((lane + rot) % PATCH_SIZE)) & 0xff) as u8;
                    let off = (dy * width + rot * PATCH_SIZE + lane) * 3;
                    strip[off] = base;
                    strip[off + 1] = base.wrapping_add(85);
                    strip[off + 2] = base.wrapping_add(171);
                }
            }
        }
        let mut want = vec![0xA5_u8; cols * run_bytes];
        assert!(write_kept_f32_strip_scalar(
            &strip,
            cols,
            mean,
            std,
            &mut want.chunks_exact_mut(run_bytes),
        ));
        let mut got = vec![0x5A_u8; cols * run_bytes];
        let before = kept_f32_fused_avx2_calls();
        assert!(write_kept_f32_strip(
            &strip,
            cols,
            mean,
            std,
            &mut got.chunks_exact_mut(run_bytes),
        ));
        assert_eq!(
            kept_f32_fused_avx2_calls() - before,
            usize::from(expect_avx2)
        );
        assert_same_bytes(&got, &want, "kept f32 256x3x16 lanes");

        for rot in 0..cols {
            let patch = &got[rot * run_bytes..(rot + 1) * run_bytes];
            for c in 0..3 {
                let plane = &patch[c * KEPT_F32_PLANE_BYTES..(c + 1) * KEPT_F32_PLANE_BYTES];
                for dy in 0..PATCH_SIZE {
                    for lane in 0..PATCH_SIZE {
                        let px_off = (dy * width + rot * PATCH_SIZE + lane) * 3 + c;
                        let expected =
                            ((f32::from(strip[px_off]) / 255.0 - mean[c]) / std[c]).to_le_bytes();
                        let out_off = (dy * PATCH_SIZE + lane) * 4;
                        assert_eq!(
                            &plane[out_off..out_off + 4],
                            &expected,
                            "slot rot={rot} c={c} dy={dy} lane={lane}"
                        );
                    }
                }
            }
        }

        // Failures detected before patch 0 starts leave output untouched; a later missing run
        // may leave earlier patches written (the sole caller drops `wire` on error).
        let one_patch_bytes = PATCH_SIZE * PATCH_SIZE * 3;
        let wrap_cols = (1usize << (usize::BITS - 8)) / 3 + 1;
        let wrapped_strip_len = wrap_cols.wrapping_mul(one_patch_bytes);
        assert!(
            kept_f32_strip_stride(&strip[..wrapped_strip_len], wrap_cols).is_none(),
            "wrapping strip product must be rejected even when input matches wrapped length"
        );
        type StripFn =
            fn(&[u8], usize, [f32; 3], [f32; 3], &mut std::slice::ChunksExactMut<'_, u8>) -> bool;
        let writers: [(&str, StripFn); 2] = [
            ("scalar", write_kept_f32_strip_scalar),
            ("dispatched", write_kept_f32_strip),
        ];
        let mut two_col_strip = vec![0_u8; 2 * one_patch_bytes];
        for dy in 0..PATCH_SIZE {
            let src_row = &strip[dy * width * 3..][..2 * PATCH_SIZE * 3];
            two_col_strip[dy * 2 * PATCH_SIZE * 3..][..2 * PATCH_SIZE * 3].copy_from_slice(src_row);
        }
        for (name, writer) in writers {
            for (case, input, bad_cols, out_len, chunk_sz) in [
                (
                    "short_strip",
                    &strip[..one_patch_bytes - 3],
                    1usize,
                    run_bytes,
                    run_bytes,
                ),
                (
                    "overwide_strip",
                    &strip[..one_patch_bytes + 3],
                    1,
                    run_bytes,
                    run_bytes,
                ),
                ("zero_cols", &strip[..0], 0, run_bytes, run_bytes),
                (
                    "wrap_cols",
                    &strip[..wrapped_strip_len],
                    wrap_cols,
                    run_bytes,
                    run_bytes,
                ),
                ("exhausted_runs", &strip[..one_patch_bytes], 1, 0, run_bytes),
                ("sub_patch_chunk", &strip[..one_patch_bytes], 1, 1024, 1024),
                (
                    "overlong_patch_chunk",
                    &strip[..one_patch_bytes],
                    1,
                    4096,
                    4096,
                ),
            ] {
                let mut out = vec![0xA5_u8; out_len];
                assert!(
                    !writer(
                        input,
                        bad_cols,
                        mean,
                        std,
                        &mut out.chunks_exact_mut(chunk_sz)
                    ),
                    "{name} {case} must refuse"
                );
                assert!(
                    out.iter().all(|&b| b == 0xA5),
                    "{name} {case} must leave output untouched"
                );
            }
            let mut one_run = vec![0xA5_u8; run_bytes];
            assert!(
                !writer(
                    &two_col_strip,
                    2,
                    mean,
                    std,
                    &mut one_run.chunks_exact_mut(run_bytes),
                ),
                "{name} exhausted second patch must refuse"
            );
            assert_same_bytes(
                &one_run,
                &want[..run_bytes],
                &format!("{name} exhausted second patch wrote patch 0"),
            );
        }
    }

    #[test]
    fn kept_f32_fused_road_skips_other_dtypes_and_reference_layout() {
        use crate::test_support::lcg_rgb_image;
        let proc = NemotronOmniProcessor::new();
        let kept_img = lcg_rgb_image(512, 512, 991);
        for dtype in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float16,
            EncoderDtype::Uint8,
        ] {
            let (be, ba) = (kept_f32_entries(), kept_f32_fused_avx2_calls());
            let res = proc.preprocess_wire(&[&kept_img], dtype);
            match dtype {
                EncoderDtype::BFloat16 => {
                    res.expect("packed layout serves bfloat16").unwrap();
                }
                EncoderDtype::Uint8 => assert!(res.is_none(), "uint8 must decline"),
                _ => {
                    let _ = res;
                }
            }
            assert_eq!(kept_f32_entries() - be, 0, "{dtype:?} entries");
            assert_eq!(kept_f32_fused_avx2_calls() - ba, 0, "{dtype:?} avx2 calls");
        }

        let reference_proc = NemotronOmniProcessor::reference(NemotronGeometry {
            patch_size: 16,
            downsample_ratio: 0.5,
            image_size: 512,
            use_thumbnail: false,
            norm_mean: CLIP_MEAN,
            norm_std: CLIP_STD,
            dynamic: None,
            video_frame_size: VideoFrameSize::Square,
            video_temporal_patch_size: 1,
            max_num_tiles: 4,
        });
        let (be, ba) = (kept_f32_entries(), kept_f32_fused_avx2_calls());
        assert!(reference_proc
            .preprocess_wire(&[&kept_img], EncoderDtype::Float32)
            .is_none());
        assert_eq!(kept_f32_entries() - be, 0);
        assert_eq!(kept_f32_fused_avx2_calls() - ba, 0);
    }

    #[cfg(all(
        target_arch = "x86_64",
        not(all(target_feature = "avx2", target_feature = "f16c"))
    ))]
    #[test]
    fn direct_f16_wire_writers_refuse_bad_source_length_and_short_runs() {
        if !f16c_kernel_runs() {
            return;
        }
        let formula = kept_f16_formula(CLIP_MEAN, CLIP_STD)
            .expect("CLIP norm must reproduce F16Formula on AVX2+F16C host");
        let run_bytes = PATCH_VALUES * EncoderDtype::Float16.element_size();
        let mut out = vec![0_u8; run_bytes];
        let mut runs = out.chunks_exact_mut(run_bytes);
        let err = write_kept_half_patches(
            &[0; 16 * 16 * 3 - 3],
            (16, 16),
            1,
            &mut runs,
            &formula,
            PATCH_VALUES,
        )
        .unwrap_err();
        assert!(
            matches!(&err, TransformError::ShapeError(msg)
                if msg == "torch bicubic RGB source has 765 bytes, expected 768 for 16x16"),
            "{err:?}"
        );
        let mut short_out = vec![0_u8; run_bytes];
        let mut short_runs = short_out.chunks_exact_mut(run_bytes);
        let err = write_kept_half_patches(
            &vec![7; 32 * 16 * 3],
            (32, 16),
            2,
            &mut short_runs,
            &formula,
            2 * PATCH_VALUES,
        )
        .unwrap_err();
        assert!(
            matches!(&err, TransformError::ShapeError(msg)
                if msg == &format!("more Nemotron-H Omni patch values than the {} planned", 2 * PATCH_VALUES)),
            "{err:?}"
        );
        let weights = TorchAaBicubicWeights::new(20, 20, 32, 16).unwrap();
        let mut out = vec![0_u8; run_bytes];
        let err = write_resized_f16_patches(
            &vec![7; 20 * 20 * 3],
            &weights,
            2,
            &mut out.chunks_exact_mut(run_bytes),
            2 * PATCH_VALUES,
        )
        .unwrap_err();
        assert!(
            matches!(&err, TransformError::ShapeError(msg)
                if msg == &format!("more Nemotron-H Omni patch values than the {} planned", 2 * PATCH_VALUES)),
            "{err:?}"
        );
    }

    fn video_pattern_rgb(width: usize, height: usize, seed: u8) -> Vec<u8> {
        let mut out = Vec::with_capacity(width * height * 3);
        for y in 0..height {
            for x in 0..width {
                out.push(((x * 7 + y * 3 + seed as usize * 17) & 0xff) as u8);
                out.push(((x * 5 + y * 11 + seed as usize * 29) & 0xff) as u8);
                out.push(((x * 13 + y * 2 + seed as usize * 41) & 0xff) as u8);
            }
        }
        out
    }

    #[test]
    fn validate_video_patches_clip_rejects_hostile_and_mismatched_clips() {
        let processor = NemotronOmniProcessor::new();
        let tiny = [1u8, 2, 3];
        let good = video_pattern_rgb(64, 48, 1);
        let other = video_pattern_rgb(48, 32, 2);

        assert!(matches!(
            processor.validate_video_patches_clip(&[], usize::MAX),
            Err(TransformError::EmptyBatch)
        ));
        assert!(matches!(
            processor.validate_video_patches_clip(
                &[RgbFrameRef {
                    width: 0,
                    height: 10,
                    data: &[]
                }],
                usize::MAX,
            ),
            Err(TransformError::ShapeError(msg)) if msg.contains("has no pixels")
        ));
        for (w, h) in [
            (1_000_000u32, 1_000_000u32),
            (u32::MAX, u32::MAX),
            (1 << 31, 1),
        ] {
            let err = processor
                .validate_video_patches_clip(
                    &[RgbFrameRef {
                        width: w,
                        height: h,
                        data: &tiny,
                    }],
                    video_max_decoded_bytes(),
                )
                .unwrap_err();
            assert!(
                matches!(err, TransformError::ShapeError(_)),
                "{w}x{h}: {err:?}"
            );
        }
        let mixed = [
            RgbFrameRef {
                width: 64,
                height: 48,
                data: &good,
            },
            RgbFrameRef {
                width: 48,
                height: 32,
                data: &other,
            },
        ];
        assert!(matches!(
            processor.validate_video_patches_clip(&mixed, usize::MAX),
            Err(TransformError::ShapeError(msg)) if msg.contains("must share one size")
        ));
        let short = [
            RgbFrameRef {
                width: 64,
                height: 48,
                data: &good,
            },
            RgbFrameRef {
                width: 64,
                height: 48,
                data: &good[..good.len() - 3],
            },
        ];
        assert!(matches!(
            processor.validate_video_patches_clip(&short, usize::MAX),
            Err(TransformError::ShapeError(msg)) if msg.contains("torch bicubic RGB source has")
        ));
        assert!(matches!(
            processor.validate_video_patches_clip(&short[..1], 16),
            Err(TransformError::ShapeError(msg)) if msg.contains("SMG_VIDEO_MAX_DECODED_BYTES")
        ));
        assert!(matches!(
            clip_len(usize::MAX / 2, 1, usize::MAX),
            Err(TransformError::ShapeError(msg)) if msg.contains("SMG_VIDEO_MAX_DECODED_BYTES")
        ));
        let ok = processor
            .validate_video_patches_clip(&short[..1], usize::MAX)
            .unwrap();
        assert_eq!((ok.width, ok.height, ok.kept), (64, 48, false));
    }

    #[test]
    fn resized_video_strip_avx2_and_scalar_match_reference_on_reused_scratch() {
        let mut scratch = TorchAaScratch::default();
        for (w, h, cols, rows) in [
            (320usize, 180usize, 8usize, 4usize),
            (113, 71, 6, 4),
            (17, 19, 1, 1),
            (33, 29, 3, 2),
            (113, 71, 7, 5),
        ] {
            let out_w = cols * PATCH_SIZE;
            let out_h = rows * PATCH_SIZE;
            let weights =
                TorchAaBicubicWeights::new(w as u32, h as u32, out_w as u32, out_h as u32).unwrap();
            for seed in 1u8..=3 {
                let raw = video_pattern_rgb(w, h, seed);
                let mut ref_out = Vec::new();
                NemotronOmniProcessor::patches(&raw, &weights, cols, |_, vals| {
                    ref_out.extend_from_slice(vals);
                })
                .unwrap();

                let frame_len = rows * cols * PATCH_VALUES;
                let mut got_scalar = Vec::with_capacity(frame_len);
                let (scalar_cap, scalar_ptr) = (got_scalar.capacity(), got_scalar.as_ptr());
                let mut got_fast = Vec::with_capacity(frame_len);
                let (fast_cap, fast_ptr) = (got_fast.capacity(), got_fast.as_ptr());
                weights
                    .resize_strips_with_scratch(&raw, PATCH_SIZE, &mut scratch, |strip| {
                        assert!(write_resized_f32_strip_floats_scalar(
                            strip,
                            cols,
                            &mut got_scalar
                        ));
                        #[cfg(target_arch = "x86_64")]
                        assert!(avx2::write_resized_f32_strip_floats(
                            strip,
                            cols,
                            &mut got_fast
                        ));
                        #[cfg(not(target_arch = "x86_64"))]
                        assert!(write_resized_f32_strip_floats_scalar(
                            strip,
                            cols,
                            &mut got_fast
                        ));
                    })
                    .unwrap();
                assert_eq!(
                    got_scalar.capacity(),
                    scalar_cap,
                    "{w}x{h} seed={seed} scalar capacity grew"
                );
                assert_eq!(
                    got_scalar.as_ptr(),
                    scalar_ptr,
                    "{w}x{h} seed={seed} scalar buffer moved"
                );
                assert_eq!(
                    got_fast.capacity(),
                    fast_cap,
                    "{w}x{h} seed={seed} fast capacity grew"
                );
                assert_eq!(
                    got_fast.as_ptr(),
                    fast_ptr,
                    "{w}x{h} seed={seed} fast buffer moved"
                );
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&got_scalar), bits(&ref_out), "{w}x{h} seed={seed}");
                assert_eq!(bits(&got_fast), bits(&ref_out), "{w}x{h} seed={seed}");
                assert!(got_fast.iter().all(|v| v.is_finite()));
            }
        }
        let mut out = Vec::new();
        assert!(!write_resized_f32_strip_floats_scalar(
            &[0.0; 12], 2, &mut out
        ));
        #[cfg(target_arch = "x86_64")]
        assert!(!avx2::write_resized_f32_strip_floats(
            &[0.0; 12], 2, &mut out
        ));
    }

    #[test]
    fn resized_video_strip_f32_floats_matches_scalar_into_dirty_buffers_at_odd_sizes() {
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let mean = CLIP_MEAN.map(|m| m as f32);
        let scale = CLIP_STD.map(|s| s as f32);
        for cols in [0usize, 1, 2, 3, 5, 7, 13, 17, 33] {
            let out_w = cols * PATCH_SIZE;
            let strip_len = cols * PATCH_SIZE * PATCH_SIZE * 3;
            let strip: Vec<f32> = (0..strip_len)
                .map(|i| (((i * 131 + 17) % 256) as f32) + ((i % 7) as f32) * 0.125)
                .collect();
            let prefix = [
                f32::from_bits(0x3f2a_1234),
                f32::from_bits(0xbf7c_5678),
                42.5,
            ];
            let target_len = prefix.len() + cols * PATCH_VALUES;

            let mut want = prefix.to_vec();
            for j in 0..cols {
                for c in 0..3 {
                    for dy in 0..PATCH_SIZE {
                        for dx in 0..PATCH_SIZE {
                            let px = (dy * out_w + j * PATCH_SIZE + dx) * 3 + c;
                            want.push((strip[px] / 255.0 - mean[c]) / scale[c]);
                        }
                    }
                }
            }

            let mut scalar = vec![f32::from_bits(0x7fc0_1234); target_len + 19];
            scalar[..prefix.len()].copy_from_slice(&prefix);
            scalar.truncate(prefix.len());
            assert!(write_resized_f32_strip_floats_scalar(
                &strip,
                cols,
                &mut scalar
            ));
            assert_eq!(bits(&scalar), bits(&want), "cols={cols} scalar vs ref");

            #[cfg(target_arch = "x86_64")]
            {
                let mut got = vec![f32::from_bits(0x7fc0_abcd); target_len + 19];
                got[..prefix.len()].copy_from_slice(&prefix);
                got.truncate(prefix.len());
                let cap_before = got.capacity();
                assert!(avx2::write_resized_f32_strip_floats(&strip, cols, &mut got));
                assert_eq!(got.capacity(), cap_before, "cols={cols} must not grow");
                assert_eq!(got.len(), target_len, "cols={cols} output length");
                assert_eq!(bits(&got), bits(&want), "cols={cols} dirty-buffer parity");
            }

            if cols > 0 {
                let mut short_scalar = prefix.to_vec();
                assert!(!write_resized_f32_strip_floats_scalar(
                    &strip[..strip_len - 1],
                    cols,
                    &mut short_scalar
                ));
                assert_eq!(
                    bits(&short_scalar),
                    bits(&prefix),
                    "cols={cols} scalar short strip leaves prefix untouched"
                );
                #[cfg(target_arch = "x86_64")]
                {
                    let mut short_out = prefix.to_vec();
                    assert!(!avx2::write_resized_f32_strip_floats(
                        &strip[..strip_len - 1],
                        cols,
                        &mut short_out
                    ));
                    assert_eq!(
                        bits(&short_out),
                        bits(&prefix),
                        "cols={cols} short strip leaves prefix untouched"
                    );
                }
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    thread_local! {
        static RESIZED_F32_STRIP_APPENDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    pub(super) fn record_f32_strip_append() {
        RESIZED_F32_STRIP_APPENDS.set(RESIZED_F32_STRIP_APPENDS.get() + 1);
    }

    #[test]
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    fn resized_video_strip_f32_floats_avx2_appends_once_per_patch() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let one_patch = vec![128.0_f32; PATCH_SIZE * PATCH_SIZE * 3];

        let mut fresh = Vec::new();
        let calls0 = RESIZED_F32_STRIP_APPENDS.get();
        assert!(avx2::write_resized_f32_strip_floats(
            &one_patch, 1, &mut fresh
        ));
        assert_eq!(
            RESIZED_F32_STRIP_APPENDS.get() - calls0,
            1,
            "fresh Vec must append once per patch"
        );
        assert_eq!(fresh.len(), PATCH_VALUES);
        assert_eq!(
            fresh.capacity(),
            PATCH_VALUES,
            "fresh Vec must allocate exact PATCH_VALUES in one append"
        );

        for cols in [0usize, 1, 2, 5, 13] {
            let strip = vec![128.0_f32; cols * PATCH_SIZE * PATCH_SIZE * 3];
            let mut out = Vec::with_capacity(cols * PATCH_VALUES);
            let cap_before = out.capacity();
            let calls0 = RESIZED_F32_STRIP_APPENDS.get();
            assert!(avx2::write_resized_f32_strip_floats(&strip, cols, &mut out));
            assert_eq!(
                RESIZED_F32_STRIP_APPENDS.get() - calls0,
                cols,
                "cols={cols}: expected one extend_from_slice per patch"
            );
            assert_eq!(out.len(), cols * PATCH_VALUES, "cols={cols} output len");
            assert_eq!(out.capacity(), cap_before, "cols={cols} must not grow");
        }
        let mut out = Vec::new();
        let calls0 = RESIZED_F32_STRIP_APPENDS.get();
        assert!(!avx2::write_resized_f32_strip_floats(
            &[0.0; 12], 2, &mut out
        ));
        assert_eq!(RESIZED_F32_STRIP_APPENDS.get() - calls0, 0);
        assert!(out.is_empty());
        assert_eq!(out.capacity(), 0);
    }

    #[test]
    fn packed_video_multi_frame_matches_single_frame_on_resized_and_kept_clips() {
        let processor = NemotronOmniProcessor::new();
        let clip = VideoClipOptions::sampled_at(1.0);
        for (w, h) in [(320usize, 180usize), (113, 71), (701, 401), (576, 448)] {
            let raw: Vec<Vec<u8>> = (1u8..=4).map(|s| video_pattern_rgb(w, h, s)).collect();
            let frames: Vec<RgbFrameRef<'_>> = raw
                .iter()
                .map(|d| RgbFrameRef {
                    width: w as u32,
                    height: h as u32,
                    data: d,
                })
                .collect();
            for dtype in [EncoderDtype::Float32, EncoderDtype::BFloat16] {
                let got = processor
                    .preprocess_video_rgb(&frames, &clip)
                    .unwrap()
                    .encoder_input
                    .into_bytes_as(dtype)
                    .unwrap();
                let mut want = Vec::with_capacity(got.len());
                for frame in &frames {
                    let one = processor
                        .preprocess_video_rgb(std::slice::from_ref(frame), &clip)
                        .unwrap()
                        .encoder_input
                        .into_bytes_as(dtype)
                        .unwrap();
                    want.extend_from_slice(&one);
                }
                assert_eq!(got, want, "{w}x{h} dtype={dtype}");
            }
        }
    }

    #[test]
    fn wrapping_declared_frame_sizes_are_refused_in_both_layouts() {
        let packed = NemotronOmniProcessor::new();
        let ref_proc = NemotronOmniProcessor::reference(packed.geometry.clone());
        let clip = VideoClipOptions::sampled_at(1.0);
        let sampling_2 = VideoSamplingInfo {
            frame_indices: vec![0, 1],
            source_fps: 1.0,
        };
        let b509 = vec![0u8; 509];
        let b175k = vec![0u8; 175_436];
        let cases: [(&str, u32, u32, &[u8]); 3] = [
            ("usize_wrap_509", 3_070_130_189, 2_002_818_875, &b509),
            ("u32_wrap_0", 65_536, 65_536, &[]),
            ("u32_wrap_175436", 37_838, 37_838, &b175k),
        ];
        for (name, w, h, data) in cases {
            let frames = [
                RgbFrameRef {
                    width: w,
                    height: h,
                    data,
                },
                RgbFrameRef {
                    width: w,
                    height: h,
                    data,
                },
            ];
            for res in [
                packed.preprocess_video_rgb(&frames, &clip),
                packed.preprocess_video_rgb_sampled(&frames, &clip, Some(&sampling_2)),
                ref_proc.preprocess_video_rgb_sampled(&frames, &clip, Some(&sampling_2)),
            ] {
                assert!(
                    matches!(res, Err(TransformError::ShapeError(_))),
                    "{name}: expected ShapeError, got {res:?}"
                );
            }
        }
    }

    /// Pins `float16` one-pass kept/resized roads, verdict caching, non-reproducing decline,
    /// pool-backed `0xA5` dirty buffers, NaN canonicalization, and refusals.
    #[test]
    fn float16_one_pass_wire_pins_kept_resized_declines_and_dirty_buffers() {
        use crate::test_support::{assert_same_bytes, lcg_rgb_image};
        static F16_DIRTY_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();

        let evals_before = F16_VERDICT_EVALS.get();
        let proc = NemotronOmniProcessor::new();
        let kept_img = lcg_rgb_image(512, 512, 17);
        let resized_img = lcg_rgb_image(256, 256, 29);
        for dt in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float32,
            EncoderDtype::Uint8,
        ] {
            let _ = proc.preprocess_wire(&[&kept_img], dt);
        }
        assert_eq!(
            F16_VERDICT_EVALS.get(),
            evals_before,
            "constructor and non-f16 wires must not evaluate kept_f16_formula"
        );

        assert!(kept_f16_formula([18.0 / 255.0; 3], [0.118; 3]).is_none());
        assert!(kept_f16_formula(CLIP_MEAN, [0.0; 3]).is_none());

        let ref_proc = NemotronOmniProcessor::reference(
            NemotronGeometry::from_model_config(&config("omni")).unwrap(),
        );
        let (k0, r0) = (KEPT_F16_ENTRIES.get(), RESIZED_F16_ENTRIES.get());
        assert!(ref_proc
            .preprocess_wire(&[&kept_img], EncoderDtype::Float16)
            .is_none());
        let budget_ctx = VisionPreprocessingContext {
            token_budget: Some(300),
        };
        let _ = proc
            .preprocess_with_context(&[&kept_img], &budget_ctx)
            .unwrap();
        assert_eq!(
            (KEPT_F16_ENTRIES.get(), RESIZED_F16_ENTRIES.get()),
            (k0, r0)
        );

        let want_kept = proc
            .preprocess(&[&kept_img])
            .unwrap()
            .encoder_input
            .write_as(EncoderDtype::Float16);
        let want_resized = proc
            .preprocess(&[&resized_img])
            .unwrap()
            .encoder_input
            .write_as(EncoderDtype::Float16);
        let want_mixed = proc
            .preprocess(&[&kept_img, &resized_img])
            .unwrap()
            .encoder_input
            .write_as(EncoderDtype::Float16);

        if f16c_kernel_runs() {
            assert!(
                kept_f16_formula(CLIP_MEAN, CLIP_STD).is_some(),
                "CLIP norm must reproduce F16Formula on AVX2+F16C host"
            );

            let (kb, rb) = (KEPT_F16_ENTRIES.get(), RESIZED_F16_ENTRIES.get());
            buffer_pool::with_pool(&F16_DIRTY_POOL, || {
                let mut dirty = buffer_pool::take(want_kept.len());
                dirty.fill(0xA5);
                let dirty_ptr = dirty.as_ptr();
                let dirty_cap = dirty.capacity();
                buffer_pool::recycle(dirty);
                assert_eq!(F16_DIRTY_POOL.held(), dirty_cap);
                let got_kept = proc
                    .preprocess_wire(&[&kept_img], EncoderDtype::Float16)
                    .expect("kept f16 one-pass")
                    .unwrap()
                    .encoder_input
                    .into_bytes_as(EncoderDtype::Float16)
                    .unwrap();
                assert_eq!(F16_DIRTY_POOL.held(), 0);
                assert_eq!(got_kept.as_ptr(), dirty_ptr);
                assert_same_bytes(&got_kept, &want_kept, "kept 512x512 f16");
            });
            assert_eq!(KEPT_F16_ENTRIES.get() - kb, 1);
            assert_eq!(RESIZED_F16_ENTRIES.get(), rb);

            let evals_after_first = F16_VERDICT_EVALS.get();
            buffer_pool::with_pool(&F16_DIRTY_POOL, || {
                let mut dirty = buffer_pool::take(want_resized.len());
                dirty.fill(0xA5);
                let dirty_ptr = dirty.as_ptr();
                let dirty_cap = dirty.capacity();
                buffer_pool::recycle(dirty);
                assert_eq!(F16_DIRTY_POOL.held(), dirty_cap);
                let got_resized = proc
                    .preprocess_wire(&[&resized_img], EncoderDtype::Float16)
                    .expect("resized f16 one-pass")
                    .unwrap()
                    .encoder_input
                    .into_bytes_as(EncoderDtype::Float16)
                    .unwrap();
                assert_eq!(F16_DIRTY_POOL.held(), 0);
                assert_eq!(got_resized.as_ptr(), dirty_ptr);
                assert_same_bytes(&got_resized, &want_resized, "resized 256x256 f16");
            });
            assert_eq!(F16_VERDICT_EVALS.get(), evals_after_first);
            assert_eq!(RESIZED_F16_ENTRIES.get() - rb, 1);

            buffer_pool::with_pool(&F16_DIRTY_POOL, || {
                let mut dirty = buffer_pool::take(want_mixed.len());
                dirty.fill(0xA5);
                let dirty_ptr = dirty.as_ptr();
                let dirty_cap = dirty.capacity();
                buffer_pool::recycle(dirty);
                assert_eq!(F16_DIRTY_POOL.held(), dirty_cap);
                let got_mixed = proc
                    .preprocess_wire(&[&kept_img, &resized_img], EncoderDtype::Float16)
                    .expect("mixed f16 one-pass")
                    .unwrap()
                    .encoder_input
                    .into_bytes_as(EncoderDtype::Float16)
                    .unwrap();
                assert_eq!(F16_DIRTY_POOL.held(), 0);
                assert_eq!(got_mixed.as_ptr(), dirty_ptr);
                assert_same_bytes(&got_mixed, &want_mixed, "mixed kept+resized f16");
            });

            let thin = DynamicImage::ImageRgb8(image::RgbImage::new(1, 300_000));
            let zero = DynamicImage::new_rgb8(0, 16);
            for (name, batch) in [
                ("empty", vec![]),
                ("1x300000", vec![&thin]),
                ("0x16", vec![&zero]),
            ] {
                let want_err = proc.preprocess(&batch).unwrap_err().to_string();
                let got_err = proc
                    .preprocess_wire(&batch, EncoderDtype::Float16)
                    .expect("f16 wire refusal")
                    .unwrap_err()
                    .to_string();
                assert_eq!(got_err, want_err, "refusal {name}");
            }

            #[cfg(all(
                target_arch = "x86_64",
                not(all(target_feature = "avx2", target_feature = "f16c"))
            ))]
            {
                let cols = 2usize;
                let mut strip = vec![128.0_f32; PATCH_SIZE * cols * PATCH_SIZE * 3];
                strip[0] = f32::from_bits(0x7fc0_1234);
                strip[1] = f32::from_bits(0xffc0_5678);
                strip[2] = f32::INFINITY;
                strip[3] = f32::NEG_INFINITY;
                let run_bytes = PATCH_VALUES * 2;
                let mut dst_vec = vec![0xA5_u8; cols * run_bytes];
                let mut dst_sc = vec![0xA5_u8; cols * run_bytes];
                {
                    let mut rv = dst_vec.chunks_exact_mut(run_bytes);
                    assert!(avx2::write_resized_f16_strip(&strip, cols, &mut rv));
                }
                {
                    let mut rs = dst_sc.chunks_exact_mut(run_bytes);
                    assert!(write_resized_f16_strip_scalar(&strip, cols, &mut rs));
                }
                assert_same_bytes(&dst_vec, &dst_sc, "resized f16 strip NaN/Inf/dirty");
            }
        } else {
            assert!(proc
                .preprocess_wire(&[&kept_img], EncoderDtype::Float16)
                .is_none());
        }
    }

    /// Pins `kept_f16_formula`'s 768-word reference check where `F16Formula::for_norm` accepts.
    #[test]
    fn float16_formula_reference_table_check_rejects_unmatched_norm() {
        // `F16Formula::for_norm` accepts `packed` (divisor = 1.0 exact) yet `packed` and `scaled`
        // both differ from `(v / 255.0 - mean) / std` in `f16` at `v = 7` (0x3c00 vs 0x3bff).
        let edge_mean = (6.0 + 0.5 / 2048.0) / 255.0;
        let edge_std = 1.0 / 255.0;
        if f16c_kernel_runs() {
            let packed = PixelNorm {
                scale: 1.0,
                offset: [(edge_mean as f32) * 255.0; 3],
                divisor: [(edge_std as f32) * 255.0; 3],
                channel_block: PATCH_SIZE * PATCH_SIZE,
            };
            assert!(
                F16Formula::for_norm(&packed).is_some(),
                "edge norm must pass F16Formula::for_norm so only the reference check rejects it"
            );
        }
        assert!(
            kept_f16_formula([edge_mean; 3], [edge_std; 3]).is_none(),
            "768-word reference check must decline norm where packed/scaled differ from reference"
        );
    }
}
