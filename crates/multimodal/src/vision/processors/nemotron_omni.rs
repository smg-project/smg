//! Nemotron VL / Omni (C-RADIO) image and video preprocessing.
//!
//! Port of the serving engine's dynamic-resolution Nemotron-Omni image path
//! (`DynamicResolutionImageTiler`). Each image keeps its aspect ratio and is
//! resized to an even grid of 16-pixel patches with between `min_num_patches`
//! and `max_num_patches` patches, using torch's antialiased bicubic on the
//! image as floats; it is then normalized with the CLIP mean and std. A
//! transparent image is first composited onto white, as the engine's image loader
//! does; the decoder also reports a truecolor PNG's tRNS colour key as alpha,
//! which the engine leaves opaque. The engine receives `(patches, 3 * p * p)` rows (each patch flattened channel,
//! row, column; patches row-major) and `image_grid_hw`, and its 2x2 pixel
//! shuffle makes `h * w / 4` tokens of an image.
//!
//! A video clip's frames all keep the clip's aspect ratio on an even grid of
//! about 1024 patches, are resized and normalized the same way, and are sent
//! as `(frames * h * w, 3 * p * p)` rows with `video_grid_thw` `(frames, h, w)`;
//! the engine pairs frames into tubelets of `h * w / 4` tokens each.
//!
//! The engine's tiler scales a request's images down to share `4 *
//! (max_model_len - text_prompt_length - 4)` patches. This port plans the same
//! grids when the caller passes `max_model_len - text_prompt_length` as the
//! call's [`token_budget`](VisionPreprocessingContext::token_budget); which
//! text length to subtract is the caller's choice. Without a budget, each
//! image gets the per-image maximum. A budget too small for every image's
//! minimum still gives each its minimum, as the engine does, and the
//! request's length check refuses the prompt.
//!
//! That is [`NemotronOmniProcessor::new`]: Nemotron 3 Nano Omni in the packed
//! layout. The engine's processor (`NanoNemotronVLProcessor`) serves the
//! family's other checkpoints the same way from their model config, read
//! here as [`NemotronGeometry`] together with what the processor config names
//! in its place
//! ([`with_preprocessor_config`](NemotronGeometry::with_preprocessor_config));
//! the patch size, patch counts, shuffle factor and normalization then come
//! from the checkpoint, and
//!
//! - a config without `min_num_patches` tiles its images, as InternVL's
//!   `dynamic_preprocess` does: the image is resized to the tile grid whose
//!   aspect is closest to its own (at most 12 tiles of `force_image_size`
//!   pixels), cut into tiles row by row, and followed by a thumbnail of the
//!   whole image when `use_thumbnail` and there is more than one tile, `S * S
//!   / p^2 * r^2` tokens per tile;
//! - video frames are resized to about `video_target_num_patches` patches (or
//!   `ceil(video_target_img_size / p)^2`), keeping the clip's aspect when
//!   `video_maintain_aspect_ratio`, else to `force_image_size` squares, in
//!   tubelets of `video_temporal_patch_size`.
//!
//! [`NemotronOmniProcessor::reference`] serves any of these geometries in the
//! engine's own tensors: `pixel_values_flat` as dynamic-resolution
//! `(patches, 3 * p * p)` rows or tiled `(tiles, 3, S, S)` pixels with
//! `image_num_patches`, dynamic-resolution images additionally carrying
//! `imgs_sizes` and `num_tokens_per_image`, and `pixel_values_flat_video` as
//! `(frames, 3, H, W)` with `video_num_patches`, the sampled `frames_indices`
//! and `frame_duration_ms`.

use std::borrow::Cow;

use image::DynamicImage;
use ndarray::{ArrayD, IxDyn};
use serde_json::{json, Value};

use crate::{
    buffer_pool,
    encoder_inputs::{EncoderInput, ModelSpecificValue, PixelNorm},
    media::video_max_decoded_bytes,
    types::{RgbFrameRef, VideoSamplingInfo},
    vision::{
        preprocessor_config::PreProcessorConfig,
        processor::{
            PreprocessedEncoderInputs, VideoClipOptions, VisionPreProcessor,
            VisionPreprocessingContext,
        },
        scratch,
        transforms::{
            resize_bicubic_torch_aa_f32, resize_bicubic_torch_aa_rgb, rgb_bytes, ClipBicubic,
            TorchAaBicubicWeights, TransformError,
        },
    },
};

/// Nemotron 3 Nano Omni's geometry, the one the packed layout serves:
/// [`NemotronOmniProcessor::new`] plans with it, and
/// [`mismatched_config_field`](NemotronOmniProcessor::mismatched_config_field)
/// holds a checkpoint to it.
const PATCH_SIZE: usize = 16;
/// The checkpoint's `vision_config.args.{min,max}_num_patches`.
const MIN_NUM_PATCHES: usize = 1024;
const MAX_NUM_PATCHES: usize = 13312;
/// The checkpoint's `vision_config.video_target_num_patches`.
const VIDEO_TARGET_PATCHES: usize = 1024;
/// Frames per tubelet (`vision_config.video_temporal_patch_size`).
pub(crate) const VIDEO_TEMPORAL_PATCH_SIZE: usize = 2;
/// The 2x2 pixel shuffle needs an even patch grid.
const GRID_DIVISOR: usize = 2;
/// Tokens the engine keeps back from a request's image budget
/// (`max_num_tokens_available`).
const BUDGET_RESERVED_TOKENS: usize = 4;
/// Rounds the engine's `compute_params` takes to fit a request's images in
/// their budget before it gives up.
const MAX_BUDGET_ROUNDS: usize = 10;

/// Embeddings of a `rows x cols` patch grid after the 2x2 pixel shuffle.
pub(crate) fn grid_tokens(rows: usize, cols: usize) -> usize {
    rows * cols / (GRID_DIVISOR * GRID_DIVISOR)
}
const CLIP_MEAN: [f64; 3] = [0.48145466, 0.4578275, 0.40821073];
const CLIP_STD: [f64; 3] = [0.26862954, 0.26130258, 0.27577711];
/// The engine's tile cap (`DEFAULT_NUM_TILES`).
const DEFAULT_MAX_NUM_TILES: usize = 12;
/// A dynamic-resolution image's reference tensors beside its pixels, one
/// entry per image.
pub(crate) const DYNAMIC_IMAGE_SIDE_TENSORS: [&str; 3] =
    ["imgs_sizes", "num_tokens_per_image", "image_num_patches"];

/// Whether a checkpoint config value equals the one this port implements,
/// comparing numbers by value (`16` and `16.0` are the same).
fn same_config_value(actual: &Value, expected: &Value) -> bool {
    match (actual, expected) {
        (Value::Number(a), Value::Number(b)) => a.as_f64() == b.as_f64(),
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same_config_value(a, b))
        }
        _ => actual == expected,
    }
}

/// A geometry field a config lacks, or holds with a value the engine would
/// refuse; each names the field, as a JSON pointer into the model config or
/// as a key of the processor config.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NemotronConfigError {
    /// The field is absent or null.
    Missing(&'static str),
    /// The field holds a value the engine's processor refuses.
    Invalid(&'static str),
}

/// How video frames are sized.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoFrameSize {
    /// `force_image_size` squares, whatever the clip's aspect.
    Square,
    /// About `patches` patches: the clip's aspect on an even grid when
    /// `keep_aspect`, else the largest even square within.
    Patches { patches: usize, keep_aspect: bool },
}

/// The checkpoint fields the engine's processor reads.
#[derive(Debug, Clone, PartialEq)]
pub struct NemotronGeometry {
    pub patch_size: usize,
    pub downsample_ratio: f64,
    /// `force_image_size`: the tile, thumbnail and square video frame side.
    pub image_size: usize,
    pub use_thumbnail: bool,
    pub norm_mean: [f64; 3],
    pub norm_std: [f64; 3],
    /// `vision_config.args.{min,max}_num_patches` for dynamic resolution;
    /// `None` tiles. A non-positive maximum is no maximum.
    pub dynamic: Option<(usize, usize)>,
    pub video_frame_size: VideoFrameSize,
    pub video_temporal_patch_size: usize,
    /// The most tiles of one image (`max_num_tiles`), its thumbnail apart.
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
        let dynamic = match field("/vision_config/args/min_num_patches") {
            None => None,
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
            (None, Some(size)) => Some(size.div_ceil(patch_size).pow(2)),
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

    /// The geometry with the values the checkpoint's processor config
    /// (`preprocessor_config.json`) names in place of the model config's: the
    /// video frame size (`video_target_num_patches`,
    /// `video_maintain_aspect_ratio`) and the tile cap (`max_num_tiles`). A
    /// `null` names nothing. Nemotron 3.5 Super VL sizes its video frames only
    /// there, so its frames follow the checkpoint's own processor rather than
    /// the square frames the engine's processor reads from the model config.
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

    /// The pixel-shuffle factor per side, `round(1 / downsample_ratio)`; the
    /// patch grids are kept multiples of it.
    pub fn shuffle(&self) -> usize {
        (1.0 / self.downsample_ratio).round() as usize
    }

    /// Tokens of one `force_image_size` tile or square frame
    /// (`num_image_token`).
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

    /// Tubelets of a clip of `frames` frames; a short last tubelet is padded
    /// by the engine.
    pub fn tubelets(&self, frames: usize) -> usize {
        frames.div_ceil(self.video_temporal_patch_size.max(1))
    }
}

/// The engine's tile grid candidates `(columns, rows)` for up to `max_tiles`
/// tiles, by area (`get_internvl_target_ratios`).
fn target_ratios(max_tiles: usize) -> Vec<(usize, usize)> {
    let mut ratios: Vec<_> = (1..=max_tiles)
        .flat_map(|columns| (1..=max_tiles / columns).map(move |rows| (columns, rows)))
        .collect();
    ratios.sort_by_key(|(columns, rows)| columns * rows);
    ratios
}

/// The tensors the pixels leave in (see the module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Layout {
    Packed,
    Reference,
}

type FloatNormalization = ([f32; 3], [f32; 3]);

/// An image at the size a resize asks for, interleaved RGB on the byte
/// scale: its bytes themselves where the size does not change.
enum Resized<'a> {
    Bytes(&'a [u8]),
    Floats(Vec<f32>),
}

impl Resized<'_> {
    /// The float storage, for the next resize to reuse.
    fn into_floats(self) -> Vec<f32> {
        match self {
            Self::Bytes(_) => Vec::new(),
            Self::Floats(floats) => floats,
        }
    }
}

/// C-RADIO image and video preprocessor for the Nemotron VL / Omni family.
#[derive(Debug, Clone)]
pub struct NemotronOmniProcessor {
    normalization: Option<FloatNormalization>,
    geometry: NemotronGeometry,
    layout: Layout,
}

impl Default for NemotronOmniProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl NemotronOmniProcessor {
    /// The Packed processor of Nemotron 3 Nano Omni. Its write path is tuned
    /// for that checkpoint's 16-pixel patch, so the geometry is not a
    /// parameter.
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
        Self {
            layout: Layout::Packed,
            ..Self::reference(geometry)
        }
    }

    /// The Reference processor of a checkpoint's geometry.
    pub fn reference(geometry: NemotronGeometry) -> Self {
        Self {
            normalization: Some(Self::normalization(&geometry)),
            geometry,
            layout: Layout::Reference,
        }
    }

    fn normalization(geometry: &NemotronGeometry) -> FloatNormalization {
        (
            geometry.norm_mean.map(|value| value as f32),
            geometry.norm_std.map(|value| value as f32),
        )
    }

    pub(crate) fn with_pixel_config(mut self, config: &PreProcessorConfig) -> Self {
        self.normalization = (config.do_rescale.unwrap_or(true)
            || config.do_normalize.unwrap_or(true))
        .then(|| Self::normalization(&self.geometry));
        self
    }

    /// The checkpoint config field, as a JSON pointer, whose value differs from
    /// the geometry this port implements, if any.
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

    /// The `(rows, cols)` patch grid an image is resized to, as the engine's
    /// `process_media` plans it at the per-image maximum; `None` for a strip so
    /// thin it rounds to no patches, which the engine fails on too, or for a
    /// tiling geometry.
    pub(crate) fn plan_grid(&self, width: u32, height: u32) -> Option<(usize, usize)> {
        let (_, max) = self.geometry.dynamic?;
        self.plan_grid_within(width, height, max)
    }

    /// [`plan_grid`](Self::plan_grid) within `budget` patches, the engine's
    /// `num_tokens_available` for the image. The minimum is enforced only
    /// above it: an image whose budget is the minimum keeps the grid the
    /// budget scales it to, however small.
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

    /// The grids of one call's images, as the engine's `compute_params` plans
    /// them: without a token budget, each at the per-image maximum; with one,
    /// sharing `shuffle^2 * (token_budget - 4)` patches, each image's share
    /// shrunk in proportion to its patches until the grids fit. A budget
    /// below every image's minimum is raised to it.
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

    /// The `(columns, rows)` tile grid of an image (`find_closest_aspect_ratio`):
    /// the candidate whose aspect is closest to the image's, a later equally
    /// close one when the image covers more than half its tiles.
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

    /// Tiles of an image, its thumbnail included.
    fn tile_count(&self, columns: usize, rows: usize) -> usize {
        let tiles = columns * rows;
        tiles + usize::from(self.geometry.use_thumbnail && tiles != 1)
    }

    /// The `(height, width)` in pixels a clip's frames are resized to
    /// (`get_video_target_size_and_feature_size`, with the engine's
    /// `_compute_aspect_preserving_size`, else `force_image_size`).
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
        // An RGBA8 input is read where it stands; another layout with alpha
        // is converted first.
        let rgba = image
            .as_rgba8()
            .map_or_else(|| Cow::Owned(image.to_rgba8()), Cow::Borrowed);
        let (width, height) = (rgba.width() as usize, rgba.height() as usize);
        // The container may be longer than its pixels.
        let (pixels, _) = rgba.as_raw()[..4 * width * height].as_chunks::<4>();
        // Whole pixels are collected and the vector is flattened: one exact
        // allocation, and no capacity check per byte in the loop.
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

    /// The weights that resize a `width x height` image to `rows x cols`
    /// patches.
    fn patch_weights(
        width: u32,
        height: u32,
        rows: usize,
        cols: usize,
    ) -> Result<TorchAaBicubicWeights, TransformError> {
        let p = PATCH_SIZE;
        TorchAaBicubicWeights::new(width, height, (cols * p) as u32, (rows * p) as u32)
    }

    /// Resize, normalize and patchify one RGB image on `weights`, built by
    /// [`Self::patch_weights`] for its size and its `cols` columns of
    /// patches: appends its `rows * cols * 3 * p * p` values to `out`.
    fn patches(
        raw: &[u8],
        weights: &TorchAaBicubicWeights,
        cols: usize,
        out: &mut Vec<f32>,
        (mean, scale): FloatNormalization,
    ) -> Result<(), TransformError> {
        let p = PATCH_SIZE;
        let out_w = cols * p;
        // The resize hands over one row of patches at a time, so the resized
        // image never stands whole in memory. The closure is inlined into the
        // resize so that its divisions compile to the instruction set of the
        // kernel that calls it.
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
                            // One channel of a patch row is gathered into a fixed array,
                            // then normalized there with that channel's mean and scale:
                            // the resized image is read once, and the sixteen divisions
                            // run as one vector block. Normalizing inside the gather
                            // divides one value at a time and is slower.
                            let mut values = [0.0_f32; PATCH_SIZE];
                            for (value, pixel) in values.iter_mut().zip(row) {
                                *value = pixel[c];
                            }
                            // f32 op order matches the reference: x / 255, - mean, / std.
                            for value in &mut values {
                                *value = (*value / 255.0 - mean) / scale;
                            }
                            out.extend_from_slice(&values);
                        }
                    }
                }
            },
        )?;
        Ok(())
    }

    fn append_packed_patches(
        pixels: &mut Pixels,
        raw: &[u8],
        (width, height): (u32, u32),
        (rows, cols): (usize, usize),
        weights: Option<&ClipWeights>,
    ) -> Result<(), TransformError> {
        let patch = PATCH_SIZE;
        match pixels {
            Pixels::Float(out, normalization) => match weights {
                Some(ClipWeights::Float(weights)) => {
                    Self::patches(raw, weights, cols, out, *normalization)
                }
                _ => {
                    let weights = Self::patch_weights(width, height, rows, cols)?;
                    Self::patches(raw, &weights, cols, out, *normalization)
                }
            },
            Pixels::Raw(_) => pixels.append_windows(
                raw,
                (width as usize, height as usize),
                (cols * patch, rows * patch),
                weights,
                windows(rows, cols, patch),
            ),
        }
    }

    /// Packed: one clip's frames as patches plus its `video_grid_thw`, the
    /// patches held to `max_bytes`.
    fn video_patches(
        &self,
        frames: &[RgbFrameRef<'_>],
        max_bytes: usize,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        let first = frames.first().ok_or(TransformError::EmptyBatch)?;
        let (out_h, out_w) = self.plan_video_size(first.width, first.height);
        let (rows, cols) = (out_h / PATCH_SIZE, out_w / PATCH_SIZE);
        let patch_len = 3 * PATCH_SIZE * PATCH_SIZE;
        let mut pixels = Pixels::clip_storage(
            self.normalization,
            frames.len(),
            rows * cols * patch_len,
            max_bytes,
        )?;
        // The frames share one size, so one set of kernels resizes them all.
        let weights = match self.normalization {
            Some(_) => Some(ClipWeights::Float(Self::patch_weights(
                first.width,
                first.height,
                rows,
                cols,
            )?)),
            None => ClipBicubic::torch_aa(
                frames.len(),
                (first.width, first.height),
                ((cols * PATCH_SIZE) as u32, (rows * PATCH_SIZE) as u32),
            )
            .map(ClipWeights::Raw),
        };
        for frame in frames {
            if (frame.width, frame.height) != (first.width, first.height) {
                return Err(TransformError::ShapeError(format!(
                    "Nemotron-H Omni video frames must share one size, got {}x{} and {}x{}",
                    first.width, first.height, frame.width, frame.height
                )));
            }
            Self::append_packed_patches(
                &mut pixels,
                frame.data,
                (frame.width, frame.height),
                (rows, cols),
                weights.as_ref(),
            )?;
        }
        let tubelets = frames.len().div_ceil(VIDEO_TEMPORAL_PATCH_SIZE);
        let encoder_input = pixels.into_encoder(
            &[frames.len() * rows * cols, patch_len],
            PATCH_SIZE * PATCH_SIZE,
        )?;
        Ok(PreprocessedEncoderInputs::new(
            encoder_input,
            vec![tubelets * grid_tokens(rows, cols)],
            vec![(first.width, first.height)],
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

    /// `raw` (`width x height` RGB) resized to `out_w x out_h` as the engine's
    /// `_bicubic_resize_and_normalize` resizes it: interleaved floats on the
    /// byte scale, the bytes themselves when the size does not change.
    /// `weights`, where given, are the weights of that resize.
    #[cfg(test)]
    fn resized<'a>(
        raw: &'a [u8],
        (width, height): (usize, usize),
        (out_w, out_h): (usize, usize),
        weights: Option<&TorchAaBicubicWeights>,
    ) -> Result<Resized<'a>, TransformError> {
        Self::resized_into(raw, (width, height), (out_w, out_h), weights, Vec::new())
    }

    /// [`Self::resized`] into the storage of `buf`: its values are dropped and
    /// its capacity kept. The fallback with no weights allocates its own
    /// output and drops `buf`, as does a size that does not change.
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

    /// Reference: one batch of a call's tiled images.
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
        let mut pixels = Pixels::with_capacity(self.normalization, total_tiles * 3 * side * side)?;
        let mut tiles_per_image = Vec::with_capacity(images.len());
        let mut feature_token_counts = Vec::with_capacity(images.len());
        let mut item_sizes = Vec::with_capacity(images.len());
        for (image, &(columns, rows)) in images.iter().zip(&plans) {
            let (width, height, raw) = Self::rgb_on_white(image);
            let (out_w, out_h) = (columns * side, rows * side);
            pixels.append_windows(
                &raw,
                (width, height),
                (out_w, out_h),
                None,
                windows(rows, columns, side),
            )?;
            let tiles = self.tile_count(columns, rows);
            if tiles > columns * rows {
                pixels.append_windows(
                    &raw,
                    (width, height),
                    (side, side),
                    None,
                    windows(1, 1, side),
                )?;
            }
            tiles_per_image.push(tiles as i64);
            feature_token_counts.push(tiles * self.geometry.tile_tokens());
            item_sizes.push((image.width(), image.height()));
        }
        Ok(PreprocessedEncoderInputs::new(
            pixels.into_encoder(&[total_tiles, 3, side, side], side * side)?,
            feature_token_counts,
            item_sizes,
        )
        .with_extra(
            "image_num_patches",
            ModelSpecificValue::int_1d(tiles_per_image),
        ))
    }

    /// Reference: one patch-flat batch of a call's dynamic-resolution images,
    /// sized together under the call's budget.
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
        let mut pixels = Pixels::with_capacity(self.normalization, total_patches * 3 * p * p)?;
        let mut feature_token_counts = Vec::with_capacity(images.len());
        let mut item_sizes = Vec::with_capacity(images.len());
        let mut resized_sizes = Vec::with_capacity(images.len());
        let mut tokens_per_image = Vec::with_capacity(images.len());
        let mut patches_per_image = Vec::with_capacity(images.len());
        for (image, &(rows, cols)) in images.iter().zip(&planned) {
            let (width, height, raw) = Self::rgb_on_white(image);
            let (out_w, out_h) = (cols * p, rows * p);
            pixels.append_windows(
                &raw,
                (width, height),
                (out_w, out_h),
                None,
                windows(rows, cols, p),
            )?;
            let tokens = rows * cols / (shuffle * shuffle);
            feature_token_counts.push(tokens);
            item_sizes.push((image.width(), image.height()));
            resized_sizes.push((out_h as u32, out_w as u32));
            tokens_per_image.push(tokens as i64);
            patches_per_image.push((rows * cols) as i64);
        }
        let encoder_input = pixels.into_encoder(&[total_patches, 3 * p * p], p * p)?;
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

    /// One clip in this processor's layout, its storage held to `max_bytes`.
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

    /// Reference: one clip's frames, resized to the clip's frame size, with
    /// the frames' source indices and duration, the frames held to
    /// `max_bytes`.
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
        let mut pixels = Pixels::clip_storage(
            self.normalization,
            frames.len(),
            3 * out_w * out_h,
            max_bytes,
        )?;
        // The frames share one size, so one set of kernels resizes them all.
        let (w, h) = (first.width, first.height);
        let weights = if (w as usize, h as usize) == (out_w, out_h) {
            None
        } else {
            match self.normalization {
                Some(_) => Some(ClipWeights::Float(TorchAaBicubicWeights::new(
                    w,
                    h,
                    out_w as u32,
                    out_h as u32,
                )?)),
                None => ClipBicubic::torch_aa(frames.len(), (w, h), (out_w as u32, out_h as u32))
                    .map(ClipWeights::Raw),
            }
        };
        // One frame buffer for the clip: each frame is resized into the
        // storage of the frame before it.
        let mut buf = Vec::new();
        for frame in frames {
            if (frame.width, frame.height) != (first.width, first.height) {
                return Err(TransformError::ShapeError(format!(
                    "Nemotron video frames must share one size, got {}x{} and {}x{}",
                    first.width, first.height, frame.width, frame.height
                )));
            }
            let size = (frame.width as usize, frame.height as usize);
            buf = pixels.append_windows_into(
                frame.data,
                size,
                (out_w, out_h),
                weights.as_ref(),
                buf,
                [(0, 0, out_w, out_h)],
            )?;
        }
        let p = self.geometry.patch_size;
        let tokens =
            self.geometry.tubelets(frames.len()) * self.geometry.frame_tokens(out_h / p, out_w / p);
        let indices: Vec<i64> = sampling.frame_indices.iter().map(|&i| i as i64).collect();
        Ok(PreprocessedEncoderInputs::new(
            pixels.into_encoder(&[frames.len(), 3, out_h, out_w], out_h * out_w)?,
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
}

/// Precomputed clip-level resize kernels shared across frames of one size.
enum ClipWeights {
    Float(TorchAaBicubicWeights),
    Raw(ClipBicubic),
}

/// A preprocessing batch uses one resize precision and one output dtype.
enum Pixels {
    Float(Vec<f32>, FloatNormalization),
    Raw(Vec<u8>),
}

impl Pixels {
    fn with_capacity(
        normalization: Option<FloatNormalization>,
        capacity: usize,
    ) -> Result<Self, TransformError> {
        match normalization {
            Some(normalization) => Ok(Self::Float(scratch::take_f32_cap(capacity), normalization)),
            None => {
                let buf = buffer_pool::take_empty(capacity).map_err(|error| {
                    TransformError::ReserveRefused(format!(
                        "cannot reserve Nemotron-H Omni pixels of {capacity} bytes: {error}"
                    ))
                })?;
                Ok(Self::Raw(buf))
            }
        }
    }

    /// The storage of a clip's `frames` of `frame_len` elements each: a shape
    /// error where it passes `max_bytes`, the reserve error where it cannot be
    /// reserved.
    fn clip_storage(
        normalization: Option<FloatNormalization>,
        frames: usize,
        frame_len: usize,
        max_bytes: usize,
    ) -> Result<Self, TransformError> {
        let (elem_size, unit) = if normalization.is_some() {
            (size_of::<f32>(), "floats")
        } else {
            (size_of::<u8>(), "bytes")
        };
        let len = frames
            .checked_mul(frame_len)
            .filter(|len| len.saturating_mul(elem_size) <= max_bytes)
            .ok_or_else(|| {
                TransformError::ShapeError(format!(
                    "a Nemotron-H Omni clip of {frames} frames of {frame_len} {unit} is past \
                     {max_bytes} bytes (SMG_VIDEO_MAX_DECODED_BYTES)"
                ))
            })?;
        match normalization {
            Some(normalization) => {
                let buf = scratch::try_take_f32_cap(len).map_err(|error| {
                    TransformError::ReserveRefused(format!(
                        "cannot reserve a Nemotron-H Omni clip of {len} floats: {error}"
                    ))
                })?;
                Ok(Self::Float(buf, normalization))
            }
            None => {
                let buf = buffer_pool::take_empty(len).map_err(|error| {
                    TransformError::ReserveRefused(format!(
                        "cannot reserve a Nemotron-H Omni clip of {len} bytes: {error}"
                    ))
                })?;
                Ok(Self::Raw(buf))
            }
        }
    }

    fn append_windows(
        &mut self,
        raw: &[u8],
        size: (usize, usize),
        target: (usize, usize),
        weights: Option<&ClipWeights>,
        windows: impl IntoIterator<Item = (usize, usize, usize, usize)>,
    ) -> Result<(), TransformError> {
        self.append_windows_into(raw, size, target, weights, Vec::new(), windows)?;
        Ok(())
    }

    fn append_windows_into(
        &mut self,
        raw: &[u8],
        size: (usize, usize),
        target: (usize, usize),
        weights: Option<&ClipWeights>,
        buf: Vec<f32>,
        windows: impl IntoIterator<Item = (usize, usize, usize, usize)>,
    ) -> Result<Vec<f32>, TransformError> {
        let (out_w, out_h) = target;
        match self {
            Self::Raw(out) => {
                if size == target
                    && size.0 > 0
                    && size.1 > 0
                    && size.0.checked_mul(size.1).and_then(|n| n.checked_mul(3)) == Some(raw.len())
                {
                    for window in windows {
                        push_raw_window(out, raw, out_w, window);
                    }
                } else {
                    let shared = match weights {
                        Some(ClipWeights::Raw(shared)) => {
                            shared.resize(size.0 as u32, size.1 as u32, raw)
                        }
                        _ => None,
                    };
                    let resized = match shared {
                        Some(bytes) => bytes,
                        None => resize_bicubic_torch_aa_rgb(
                            raw,
                            size.0 as u32,
                            size.1 as u32,
                            out_w as u32,
                            out_h as u32,
                        )?
                        .into_raw(),
                    };
                    for window in windows {
                        push_raw_window(out, &resized, out_w, window);
                    }
                }
                Ok(buf)
            }
            Self::Float(out, normalization) => {
                let float_weights = match weights {
                    Some(ClipWeights::Float(weights)) => Some(weights),
                    _ => None,
                };
                let resized =
                    NemotronOmniProcessor::resized_into(raw, size, target, float_weights, buf)?;
                for window in windows {
                    push_float_window(out, &resized, out_w, window, *normalization);
                }
                Ok(resized.into_floats())
            }
        }
    }

    fn into_encoder(
        self,
        shape: &[usize],
        channel_block: usize,
    ) -> Result<EncoderInput, TransformError> {
        let error = |err| TransformError::ShapeError(format!("{shape:?}: {err}"));
        match self {
            Self::Raw(values) => ArrayD::from_shape_vec(IxDyn(shape), values)
                .map(|pixels| EncoderInput::bytes(pixels, PixelNorm::identity(channel_block)))
                .map_err(error),
            Self::Float(values, _) => ArrayD::from_shape_vec(IxDyn(shape), values)
                .map(EncoderInput::from)
                .map_err(error),
        }
    }
}

fn windows(
    rows: usize,
    cols: usize,
    side: usize,
) -> impl Iterator<Item = (usize, usize, usize, usize)> {
    (0..rows).flat_map(move |row| (0..cols).map(move |col| (col * side, row * side, side, side)))
}

/// Append a window from interleaved RGB pixels in channel-major order,
/// normalized as `(x / 255 - mean) / std`.
fn push_float_window(
    out: &mut Vec<f32>,
    resized: &Resized<'_>,
    stride: usize,
    window: (usize, usize, usize, usize),
    normalization: FloatNormalization,
) {
    match resized {
        Resized::Bytes(bytes) => push_float_window_of(out, bytes, stride, window, normalization),
        Resized::Floats(floats) => push_float_window_of(out, floats, stride, window, normalization),
    }
}

/// [`push_float_window`] over pixels of one sample type: a byte widens to
/// `f32` exactly, so the bytes of an image and their floats append the
/// same values.
fn push_float_window_of<T: Copy + Into<f32>>(
    out: &mut Vec<f32>,
    resized: &[T],
    stride: usize,
    (x0, y0, w, h): (usize, usize, usize, usize),
    (mean, std): FloatNormalization,
) {
    const BLOCK: usize = 16;
    let (pixels, _) = resized.as_chunks::<3>();
    for c in 0..3 {
        let (mean, std) = (mean[c], std[c]);
        // f32 op order matches the reference: x / 255, - mean, / std.
        let normalize = |value: f32| (value / 255.0 - mean) / std;
        for y in y0..y0 + h {
            let row = &pixels[y * stride + x0..][..w];
            // As in `NemotronOmniProcessor::patches`: one channel of a block of
            // pixels is gathered into a fixed array, then normalized there, so
            // that the divisions of the block run as one vector block.
            let (blocks, rest) = row.as_chunks::<BLOCK>();
            for block in blocks {
                let mut values = [0.0_f32; BLOCK];
                for (value, pixel) in values.iter_mut().zip(block) {
                    *value = pixel[c].into();
                }
                for value in &mut values {
                    *value = normalize(*value);
                }
                out.extend_from_slice(&values);
            }
            out.extend(rest.iter().map(|pixel| normalize(pixel[c].into())));
        }
    }
}

/// Append a window from interleaved RGB bytes in channel-major order.
fn push_raw_window(
    out: &mut Vec<u8>,
    resized: &[u8],
    stride: usize,
    (x0, y0, w, h): (usize, usize, usize, usize),
) {
    let (pixels, _) = resized.as_chunks::<3>();
    for c in 0..3 {
        for y in y0..y0 + h {
            let row = &pixels[y * stride + x0..][..w];
            out.extend(row.iter().map(|pixel| pixel[c]));
        }
    }
}

impl VisionPreProcessor for NemotronOmniProcessor {
    fn emits_pixel_bytes(&self) -> bool {
        self.normalization.is_none()
    }

    /// The packed layout only, and only without a token budget, which the
    /// call's images share.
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

    /// One batch: packed and tiled images always join, and reference
    /// dynamic-resolution images join as flat patches whatever their sizes.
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
        let sizes: Vec<_> = images
            .iter()
            .map(|image| (image.width(), image.height()))
            .collect();
        let planned = self.plan_grids(&sizes, context.token_budget)?;
        let patch_len = 3 * PATCH_SIZE * PATCH_SIZE;
        let total_patches = planned
            .iter()
            .map(|(rows, cols)| rows * cols)
            .sum::<usize>();
        let mut pixels = Pixels::with_capacity(self.normalization, total_patches * patch_len)?;
        let mut feature_token_counts = Vec::with_capacity(images.len());
        let mut item_sizes = Vec::with_capacity(images.len());
        let mut grids = Vec::with_capacity(images.len() * 2);
        let mut patches_per_image = Vec::with_capacity(images.len());
        for (image, &(rows, cols)) in images.iter().zip(&planned) {
            let (width, height, raw) = Self::rgb_on_white(image);
            Self::append_packed_patches(
                &mut pixels,
                &raw,
                (width as u32, height as u32),
                (rows, cols),
                None,
            )?;
            feature_token_counts.push(grid_tokens(rows, cols));
            item_sizes.push((image.width(), image.height()));
            grids.extend([rows as i64, cols as i64]);
            patches_per_image.push((rows * cols) as i64);
        }
        let encoder_input =
            pixels.into_encoder(&[total_patches, patch_len], PATCH_SIZE * PATCH_SIZE)?;
        Ok(
            PreprocessedEncoderInputs::new(encoder_input, feature_token_counts, item_sizes)
                .with_extra(
                    "image_grid_hw",
                    ModelSpecificValue::IntTensor {
                        data: grids,
                        shape: vec![images.len(), 2],
                    },
                )
                .with_extra(
                    "patches_per_image",
                    ModelSpecificValue::int_1d(patches_per_image),
                ),
        )
    }

    fn preprocess_video(
        &self,
        frames: &[DynamicImage],
        clip: &VideoClipOptions,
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
        self.preprocess_video_rgb(&refs, clip)
    }

    /// Refused in the reference layout: its outputs need the frames' source
    /// indices
    /// ([`preprocess_video_rgb_sampled`](Self::preprocess_video_rgb_sampled)).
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

    /// The processor config names what the model config leaves out: Nemotron
    /// 3.5 Super VL's video frame size, and the tile cap.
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
        // A value the processor config does not name, or names `null`, stays
        // the model config's.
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

    /// Token counts the engine's tiler gives these sizes at the per-image maximum.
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
        // Rounds to a zero-height grid; the engine divides by its area and fails.
        assert_eq!(processor.plan_grid(300_000, 8), None);
        // The count refuses what the grid planner refuses, as the
        // preprocessing does.
        let error = processor
            .calculate_num_tokens(300_000, 8)
            .unwrap_err()
            .to_string();
        assert!(error.contains("too thin"), "{error}");
    }

    /// Grids the engine's `compute_params` gives these images when
    /// `max_model_len - prompt_len` is the token budget.
    #[test]
    fn plans_the_reference_grids_under_a_token_budget() {
        let plan = |budget, sizes: &[(u32, u32)]| {
            NemotronOmniProcessor::new()
                .plan_grids(sizes, budget)
                .unwrap()
        };
        let pair = [(1920, 1080), (640, 480)];
        // Without a budget, or with one the images fit, each image gets the
        // per-image maximum.
        assert_eq!(plan(None, &pair), [(68, 120), (30, 40)]);
        assert_eq!(plan(Some(3004), &pair), [(68, 120), (30, 40)]);
        // One image scaled down to fit.
        assert_eq!(plan(Some(1504), &[(1920, 1080)]), [(58, 102)]);
        // The tiler keeps 4 tokens back: 304 tokens leave 300 for a 30x40 grid,
        // 303 do not.
        assert_eq!(plan(Some(304), &[(640, 480)]), [(30, 40)]);
        assert_eq!(plan(Some(303), &[(640, 480)]), [(30, 38)]);
        // Images over a shared budget shrink in proportion to their patches.
        assert_eq!(
            plan(Some(3004), &[(1920, 1080), (1920, 1080)]),
            [(58, 102), (58, 102)]
        );
        // A small image whose share falls to the minimum keeps its own grid,
        // below the minimum, rather than being raised to it.
        assert_eq!(
            plan(Some(4004), &[(4000, 3000), (224, 224), (1280, 720)]),
            [(94, 124), (14, 14), (42, 76)]
        );
        // A budget below the minimum: each image still gets the minimum share.
        assert_eq!(plan(Some(0), &[(640, 480)]), [(28, 36)]);
        assert_eq!(plan(Some(100), &pair), [(24, 42), (28, 36)]);
    }

    /// The budget reaches the engine's inputs: fewer patches and tokens per
    /// image, and a budget below the minimum is served at the minimum rather
    /// than refused.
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

    /// Every value of a patch is its resized pixel's, normalized in the
    /// reference's `f32` operation order, at its place: patches row-major,
    /// then channel, row, column.
    #[test]
    fn a_patch_value_is_its_resized_pixel_normalized_at_its_place() {
        let (width, height, rows, cols) = (37_u32, 29_u32, 2_usize, 4_usize);
        let raw: Vec<u8> = (0..width * height * 3)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8)
            .collect();
        let mut patches = Vec::new();
        let geometry = NemotronOmniProcessor::new().geometry;
        let weights = NemotronOmniProcessor::patch_weights(width, height, rows, cols).unwrap();
        NemotronOmniProcessor::patches(
            &raw,
            &weights,
            cols,
            &mut patches,
            NemotronOmniProcessor::normalization(&geometry),
        )
        .unwrap();

        let p = PATCH_SIZE;
        let resized =
            resize_bicubic_torch_aa_f32(&raw, width, height, (cols * p) as u32, (rows * p) as u32)
                .unwrap();
        let mut expected = Vec::with_capacity(patches.len());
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
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&patches), bits(&expected));
    }

    /// A window value is its resized pixel normalized in the reference's
    /// `f32` operation order, channel-major, also where the window is not a
    /// whole number of blocks wide.
    #[test]
    fn a_window_value_is_its_resized_pixel_normalized_at_its_place() {
        let processor = NemotronOmniProcessor::new();
        let (stride, height) = (41_usize, 9_usize);
        let resized: Vec<f32> = (0..(stride * height * 3) as u32)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 20) as f32 / 16.0)
            .collect();
        let (x0, y0, w, h) = (3, 2, 37, 5);
        let mut window = Vec::new();
        push_float_window_of(
            &mut window,
            &resized,
            stride,
            (x0, y0, w, h),
            NemotronOmniProcessor::normalization(&processor.geometry),
        );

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

    /// An image already at the size it is resized to is read from its bytes:
    /// no float copy of it is made, and its windows hold the values of its
    /// bytes widened to `f32`, bit for bit.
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
        let normalization = NemotronOmniProcessor::normalization(&processor.geometry);
        push_float_window(
            &mut from_bytes,
            &resized,
            width,
            (3, 2, 37, 5),
            normalization,
        );
        push_float_window_of(
            &mut from_floats,
            &widened,
            width,
            (3, 2, 37, 5),
            normalization,
        );
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&from_bytes), bits(&from_floats));
    }

    /// Frame grids the engine's `_compute_aspect_preserving_size` gives these sizes.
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
        // An odd row count rounds up to an even grid within the target.
        assert_eq!(grid(16, 159), (102, 10));
        // Without a patch target, `force_image_size` squares.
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
        // PIL: Image.new("RGB", size, white).paste(image, mask=alpha).
        assert_eq!(
            rgb.as_ref(),
            [255, 255, 255, 227, 132, 177, 254, 255, 254, 9, 8, 7]
        );
    }

    /// An RGBA8 image in a container longer than its pixels composites as
    /// the exact image does.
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

    /// An input of another layout with alpha is converted to RGBA8 first and
    /// composites as that image does.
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

    /// Three distinct 45x37 frames of one clip.
    fn distinct_frames() -> Vec<Vec<u8>> {
        distinct_frames_of(45, 37)
    }

    /// Three distinct frames of one clip, each `width` x `height`.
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

    /// In either layout, a clip whose storage passes the bytes it may hold is
    /// a shape error; the same clip at that bound is processed.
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

    /// The frames of a clip are resized on one set of weights: each frame
    /// reads as that frame resized on weights of its own.
    #[test]
    fn a_packed_clip_frame_reads_as_the_frame_resized_alone() {
        let frames = distinct_frames();
        let processor = NemotronOmniProcessor::new();
        let clip = processor
            .video_patches(&frame_refs(&frames), usize::MAX)
            .unwrap();
        let (out_h, out_w) = processor.plan_video_size(45, 37);
        let (rows, cols) = (out_h / PATCH_SIZE, out_w / PATCH_SIZE);
        let mut alone = Vec::new();
        let normalization = NemotronOmniProcessor::normalization(&processor.geometry);
        for frame in &frames {
            let weights = NemotronOmniProcessor::patch_weights(45, 37, rows, cols).unwrap();
            NemotronOmniProcessor::patches(frame, &weights, cols, &mut alone, normalization)
                .unwrap();
        }
        let clip: Vec<u32> = clip
            .encoder_input
            .as_f32()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let alone: Vec<u32> = alone.iter().map(|v| v.to_bits()).collect();
        assert_eq!(clip, alone);
    }

    /// Reference: each frame of a clip reads as that frame sent alone.
    #[test]
    fn a_reference_clip_frame_reads_as_the_frame_sent_alone() {
        let frames = distinct_frames();
        each_frame_reads_as_sent_alone(&processor("omni"), &frame_refs(&frames));
    }

    /// Reference: the frames of a clip that already stand at their planned
    /// size skip the resize, and each still reads as that frame sent alone.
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

    /// Each frame of `refs` sent as one clip reads, bit for bit, as that frame
    /// sent alone.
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

    /// The fields of the three checkpoints' configs the processor reads.
    fn config(kind: &str) -> Value {
        let mut config = json!({
            "patch_size": 16, "downsample_ratio": 0.5, "force_image_size": 512,
            "use_thumbnail": true, "norm_mean": CLIP_MEAN, "norm_std": CLIP_STD,
            "vision_config": {"args": {}}
        });
        match kind {
            // Nemotron Nano 12B v2 VL: tiles, square frames one at a time.
            "v2" => {}
            // Nemotron 3 Nano Omni: dynamic resolution, 1024-patch frames.
            "omni" => {
                config["vision_config"] = json!({
                    "args": {"min_num_patches": 1024, "max_num_patches": 13312},
                    "video_target_num_patches": 1024,
                    "video_temporal_patch_size": 2,
                    "video_maintain_aspect_ratio": true
                });
            }
            // NemotronH_Super_Omni_Reasoning_V3: dynamic resolution, square frames in pairs.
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

    /// The Reference processor of a checkpoint.
    fn processor(kind: &str) -> NemotronOmniProcessor {
        NemotronOmniProcessor::reference(
            NemotronGeometry::from_model_config(&config(kind)).unwrap(),
        )
    }

    /// The integers of a model-specific value, as tensor data or a list.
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
        // The Packed processor plans with the geometry its checkpoint's config reads as.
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
        // A std the writer cannot divide by, and a maximum that is no whole
        // patch count, are refused when the config is read.
        broken["norm_std"] = json!([0.0, 1.0, 1.0]);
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
        // Two images of one size also join into one flat batch.
        let joined = processor
            .preprocess_with_context(&[images[0], images[0]], &context(None))
            .unwrap();
        assert_eq!(joined.encoder_input.shape(), &[2400, 3 * 16 * 16]);
    }

    /// Tile grids of `find_closest_aspect_ratio` at the default 12 tiles.
    #[test]
    fn plans_the_reference_tiles() {
        let processor = processor("v2");
        let tiles = |w, h| processor.plan_tiles(w, h);
        assert_eq!(tiles(1920, 1080), (4, 2));
        assert_eq!(tiles(640, 480), (4, 3));
        assert_eq!(tiles(512, 512), (1, 1));
        assert_eq!(tiles(300, 1200), (1, 4));
        // Equally close to 1:1 at every size: the larger grid once the image
        // covers more than half of it.
        assert_eq!(tiles(1024, 1024), (2, 2));
        assert_eq!(processor.calculate_num_tokens(1920, 1080).unwrap(), 9 * 256);
    }

    /// Tiles row by row, then the thumbnail, as `(tiles, 3, 512, 512)`.
    #[test]
    fn cuts_tiles_row_by_row_and_appends_the_thumbnail() {
        let processor = processor("v2");
        // 1024x512 is a 2x1 grid: left half dark, right half bright.
        let mut image = image::RgbImage::new(1024, 512);
        for (x, _, px) in image.enumerate_pixels_mut() {
            *px = image::Rgb([if x < 512 { 0 } else { 255 }; 3]);
        }
        let image = DynamicImage::from(image);
        let out = processor
            .preprocess(&[&image, &DynamicImage::new_rgb8(512, 512)])
            .unwrap();
        // 2 tiles and a thumbnail, then a single tile without one.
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
        // The thumbnail squeezes both halves into one tile.
        assert_eq!(values[[2, 0, 0, 0]], black);
        assert!((values[[2, 0, 0, 511]] - white).abs() < 1e-4);
    }

    #[test]
    fn packed_and_reference_processors_output_raw_images_and_sampled_frames() {
        let image = DynamicImage::ImageRgb8(image::RgbImage::from_fn(4, 4, |x, y| {
            image::Rgb([if (x + y) % 2 == 0 { 90 } else { 250 }, 87, 241])
        }));
        let image_bytes = image.as_rgb8().unwrap().as_raw();
        let frames = [RgbFrameRef {
            width: image.width(),
            height: image.height(),
            data: image_bytes,
        }];
        let sampling = VideoSamplingInfo {
            source_fps: 20.0,
            frame_indices: vec![7],
        };
        let clip = VideoClipOptions::sampled_at(20.0);
        let config = PreProcessorConfig {
            do_rescale: Some(false),
            do_normalize: Some(false),
            ..PreProcessorConfig::default()
        };
        for baseline in [
            NemotronOmniProcessor::new(),
            processor("omni"),
            processor("v2"),
        ] {
            let raw = baseline.clone().with_pixel_config(&config);
            assert!(raw.emits_pixel_bytes());
            for (value, reference) in [
                (raw.preprocess(&[&image]), baseline.preprocess(&[&image])),
                (
                    raw.preprocess_video_rgb_sampled(&frames, &clip, Some(&sampling)),
                    baseline.preprocess_video_rgb_sampled(&frames, &clip, Some(&sampling)),
                ),
            ] {
                let (value, reference) = (value.unwrap(), reference.unwrap());
                assert_eq!(value.feature_token_counts, reference.feature_token_counts);
                assert_eq!(value.item_sizes, reference.item_sizes);
                assert_eq!(value.encoder_input.shape(), reference.encoder_input.shape());
                if value.model_specific.contains_key("frames_indices") {
                    assert_eq!(ints(value.model_specific.get("frames_indices")), [7]);
                }
                let EncoderInput::U8 { patches, norm } = value.encoder_input else {
                    panic!("expected raw Nemotron pixels");
                };
                assert_eq!(norm, PixelNorm::identity(norm.channel_block));
                let pixels = patches.as_slice().unwrap();
                // PyTorch antialiased bicubic, 4x4 -> 512x512. Resizing
                // the red checkerboard in float and rounding gives 45 here.
                assert_eq!(
                    [
                        pixels[0],
                        pixels[norm.channel_block],
                        pixels[2 * norm.channel_block]
                    ],
                    [47, 87, 241]
                );
            }
        }
    }

    /// Reference: a clip's frames in order, with their source indices,
    /// duration and tubelet tokens.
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
        let clip = VideoClipOptions::sampled_at(30.0);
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
        assert_eq!(
            ints(omni.model_specific.get("frames_indices")),
            vec![0, 15, 29]
        );
        assert_eq!(ints(omni.model_specific.get("frame_duration_ms")), vec![33]);
        let values = omni.encoder_input.as_f32();
        let first = |frame: usize| values[[frame, 0, 0, 0]];
        assert!(first(0) < first(1) && first(1) < first(2));
        // One frame per tubelet on V2.
        assert_eq!(
            processor("v2")
                .preprocess_video_rgb_sampled(&refs, &clip, Some(&sampling))
                .unwrap()
                .feature_token_counts,
            [3 * 256]
        );
        // No frame rate, no timestamps.
        assert!(processor("omni")
            .preprocess_video_rgb(&refs, &clip)
            .is_err());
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

    /// Multi-frame raw video (reusing clip-level `ClipBicubic::torch_aa`
    /// kernels across frames) produces bit-identical bytes to processing each
    /// frame individually in both Packed and Reference layouts.
    #[test]
    fn raw_video_clip_kernel_reuse_matches_single_frame_bit_exact() {
        let frames_data = distinct_frames_of(48, 32);
        let refs = frame_refs_of(&frames_data, 48, 32);
        let clip = VideoClipOptions::sampled_at(20.0);
        let config = PreProcessorConfig {
            do_rescale: Some(false),
            do_normalize: Some(false),
            ..PreProcessorConfig::default()
        };
        let multi_sampling = VideoSamplingInfo {
            source_fps: 20.0,
            frame_indices: (0..refs.len()).map(|i| i * 5).collect(),
        };
        for (label, base) in [
            ("packed", NemotronOmniProcessor::new()),
            ("omni", processor("omni")),
            ("v2", processor("v2")),
        ] {
            let raw = base.with_pixel_config(&config);
            let batch = raw
                .preprocess_video_rgb_sampled(&refs, &clip, Some(&multi_sampling))
                .unwrap();
            let EncoderInput::U8 { patches, .. } = batch.encoder_input else {
                panic!("{label}: expected U8 patches");
            };
            let batch_bytes = patches.as_slice().unwrap();
            let mut single_bytes = Vec::with_capacity(batch_bytes.len());
            for (idx, frame) in refs.iter().enumerate() {
                let single_sampling = VideoSamplingInfo {
                    source_fps: 20.0,
                    frame_indices: vec![idx * 5],
                };
                let one = raw
                    .preprocess_video_rgb_sampled(
                        std::slice::from_ref(frame),
                        &clip,
                        Some(&single_sampling),
                    )
                    .unwrap();
                let EncoderInput::U8 { patches, .. } = one.encoder_input else {
                    panic!("{label}: expected U8 patches for single frame");
                };
                single_bytes.extend_from_slice(patches.as_slice().unwrap());
            }
            assert_eq!(batch_bytes, single_bytes.as_slice(), "{label}");
        }
    }
}
