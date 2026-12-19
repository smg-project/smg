//! GLM-5.3-Flash image and video preprocessing.

use std::borrow::Cow;

use image::{imageops::FilterType, DynamicImage, GenericImageView};
use ndarray::Array2;

use super::qwen_vl_base::pixel_norm;
use crate::{
    buffer_pool,
    encoder_inputs::{EncoderDtype, EncoderInput, ModelSpecificValue, PixelNorm},
    pixel_convert::{F16Formula, F16FormulaVerdict, StripWriter, WireWriter},
    types::{Modality, RgbFrameRef},
    vision::{
        execution,
        preprocessor_config::PreProcessorConfig,
        processor::{
            reserve_video_buffer, PreprocessedEncoderInputs, VideoBuffer, VideoClipOptions,
            VisionPreProcessor,
        },
        rgb_runs::{self, RgbSplitter},
        transforms::{
            buffer_over_decoder_limit, pil_to_filter, resize_bicubic_torch_aa_rgb,
            resize_rgb_bytes, rgb_bytes, round_half_to_even, ClipBicubic, TransformError,
            TENSOR_PIXEL_BYTES,
        },
    },
};

const PATCH_SIZE: usize = 14;
const MERGE_SIZE: usize = 2;
const TEMPORAL_PATCH_SIZE: usize = 2;
const MIN_IMAGE_TOKENS: usize = 16;
const MAX_IMAGE_TOKENS: usize = 8000;
/// The checkpoint's own video budget, in tokens.
const MAX_VIDEO_TOKENS: usize = 240_000;

#[derive(Clone, Copy)]
struct Params {
    patch: usize,
    merge: usize,
    temporal: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
    mean: [f64; 3],
    std: [f64; 3],
    /// Whether the config resamples by the bicubic filter (as [`Pixels`]
    /// reads it): only then is a picture past 200:1 served.
    bicubic: bool,
}

#[derive(Debug, Clone, Copy)]
struct Geometry {
    target: (usize, usize),
    content: (usize, usize),
}

/// What [`encode`] appended: the normalization a float destination applies
/// to the bytes, and their grid.
struct Patches {
    norm: PixelNorm,
    grid: (usize, usize, usize),
    count: usize,
    tokens: usize,
}

trait RgbSource {
    fn dimensions(&self) -> (u32, u32);
    fn is_valid_rgb(&self) -> bool {
        true
    }
    fn rgb(&self) -> Result<Cow<'_, [u8]>, TransformError>;
}

impl RgbSource for DynamicImage {
    fn dimensions(&self) -> (u32, u32) {
        GenericImageView::dimensions(self)
    }

    fn rgb(&self) -> Result<Cow<'_, [u8]>, TransformError> {
        let (_, _, data) = rgb_bytes(self);
        Ok(data)
    }
}

impl RgbSource for RgbFrameRef<'_> {
    fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    fn is_valid_rgb(&self) -> bool {
        checked_rgb_len(self.width as usize, self.height as usize) == Some(self.data.len())
    }

    fn rgb(&self) -> Result<Cow<'_, [u8]>, TransformError> {
        validate_rgb(self.width as usize, self.height as usize, self.data.len())?;
        Ok(Cow::Borrowed(self.data))
    }
}

/// A `usize` extra key under [`PreProcessorConfig::extra_usize`]'s rule (absent -> `default`,
/// a present-yet-unusable value a config error, since a silent default would change the
/// alignment factor and the token geometry).
fn extra_usize(
    config: &PreProcessorConfig,
    key: &str,
    default: usize,
) -> Result<usize, TransformError> {
    config
        .extra_usize(key)
        .map(|value| value.unwrap_or(default))
        .map_err(|value| {
            shape(format!(
                "GLM preprocessor key {key} must be a non-negative integer, got {value}"
            ))
        })
}

impl Params {
    fn from_config(config: &PreProcessorConfig, video: bool) -> Result<Self, TransformError> {
        let patch = config.get_patch_size(PATCH_SIZE);
        let merge = config.merge_size.unwrap_or(MERGE_SIZE);
        let temporal = config.temporal_patch_size.unwrap_or(TEMPORAL_PATCH_SIZE);
        let expand = extra_usize(config, "patch_expand_factor", 1)?;
        if [patch, merge, temporal, expand].contains(&0) {
            return Err(shape(
                "GLM patch, merge, temporal, and expand factors must be positive",
            ));
        }
        // The patch row, checked here so that `features` cannot wrap.
        product(&[3, temporal, patch, patch], "GLM features")?;
        let factor = product(&[patch, merge, expand], "GLM alignment factor")?;
        let pixels_per_token = product(&[factor, factor, temporal], "GLM pixels per token")?;
        let budget = |pixels: Option<usize>, key: &str, fallback| {
            pixels.map_or_else(
                || {
                    product(
                        &[extra_usize(config, key, fallback)?, pixels_per_token],
                        "GLM pixel budget",
                    )
                },
                Ok,
            )
        };
        // Video budgets read video-named token keys first, then the video
        // processor config's `max_image_tokens`. An image config used as a
        // fallback keeps the checkpoint video default: its image-scale
        // `max_image_tokens` must not silently become a clip's volume cap.
        let (min_key, max_key, max_fallback) = if video {
            (
                "min_video_tokens",
                "max_video_tokens",
                video_token_budget(config)?,
            )
        } else {
            ("min_image_tokens", "max_image_tokens", MAX_IMAGE_TOKENS)
        };
        let min_pixels = budget(config.min_pixels, min_key, MIN_IMAGE_TOKENS)?;
        let max_pixels = budget(config.max_pixels, max_key, max_fallback)?;
        if min_pixels == 0 || min_pixels > max_pixels {
            return Err(shape("GLM pixel budget must be positive with min <= max"));
        }
        // Where normalization is on, a mean or std of other than three
        // channels is refused before any channel of it is read, rather than
        // read as the default. Where it is off nothing reads them, and they
        // are read as before: the first three values, or the default.
        let normalize = config.do_normalize.unwrap_or(true);
        // A mean or std the top level lacks is read from `media_proc_cfg`
        // when the file is parsed, and one there that the parser's conversion
        // cannot read is dropped as if absent; where normalization is on, it
        // is refused instead of read as the default. A nested value that
        // reads is no refusal, also beside a typed field left empty by a
        // config read without the nested object applied (a worker's
        // `mm_processor_kwargs` overlay of `null`); the values used are those
        // of the typed fields, as before.
        if normalize {
            let nested = config.extra.get("media_proc_cfg");
            for (key, typed) in [
                ("image_mean", &config.image_mean),
                ("image_std", &config.image_std),
            ] {
                let unreadable = nested
                    .and_then(|nested| nested.get(key))
                    .filter(|value| !value.is_null())
                    // The conversion `apply_nested_media_cfg` reads it with.
                    .is_some_and(|value| {
                        serde_json::from_value::<Vec<f64>>(value.clone()).is_err()
                    });
                if typed.is_none() && unreadable {
                    return Err(shape(format!(
                        "GLM media_proc_cfg.{key} cannot be read as a list of numbers"
                    )));
                }
            }
        }
        let triple = |values: &Option<Vec<f64>>, key: &str, default| match values {
            None => Ok(default),
            Some(values) if !normalize => Ok(values
                .get(..3)
                .map_or(default, |first| [first[0], first[1], first[2]])),
            Some(values) => <[f64; 3]>::try_from(values.as_slice()).map_err(|_| {
                shape(format!(
                    "GLM {key} must give three channels, got {}",
                    values.len()
                ))
            }),
        };
        Ok(Self {
            patch,
            merge,
            temporal,
            factor,
            min_pixels,
            max_pixels,
            mean: triple(
                &config.image_mean,
                "image_mean",
                PreProcessorConfig::CLIP_MEAN,
            )?,
            std: triple(&config.image_std, "image_std", PreProcessorConfig::CLIP_STD)?,
            bicubic: pil_to_filter(config.resampling.or(Some(3))) == FilterType::CatmullRom,
        })
    }

    /// The geometry the encode works on for `frames` frames of `height` x
    /// `width`: the budget search's target when `do_resize` is on, the source
    /// itself otherwise, refused as the encode refuses it (a zero side, a
    /// canvas off the factor). The count and the encode take their canvas
    /// from here, so they agree in both modes.
    fn input_geometry(
        self,
        do_resize: bool,
        frames: usize,
        is_video: bool,
        height: usize,
        width: usize,
    ) -> Result<Geometry, TransformError> {
        let geometry = if do_resize {
            self.geometry(frames, height, width)?
        } else {
            if height == 0 || width == 0 {
                return Err(shape("GLM dimensions must be positive"));
            }
            Geometry {
                target: (height, width),
                content: (height, width),
            }
        };
        let (target_h, target_w) = geometry.target;
        if !target_h.is_multiple_of(self.factor) || !target_w.is_multiple_of(self.factor) {
            return Err(shape("GLM canvas is not aligned to the configured factor"));
        }
        // The canvas is held to the allocation limit of the image decoder by
        // the largest buffer it becomes, the float patch tensor: an image is
        // laid over the whole temporal patch, a video frame once. A pixel
        // budget that plans past it is refused here, before any buffer is
        // built.
        let layers = if is_video { 1 } else { self.temporal as u64 };
        if let Some((bytes, limit)) = buffer_over_decoder_limit(
            target_w as u64,
            target_h as u64,
            TENSOR_PIXEL_BYTES.saturating_mul(layers),
        ) {
            return Err(shape(format!(
                "GLM canvas {target_h}x{target_w} lays a float tensor of {bytes} bytes, above the {limit} bytes the image decoder admits for one decoded image"
            )));
        }
        Ok(geometry)
    }

    /// The elements of one patch row of the encoder input: three channels,
    /// each a temporal patch of `patch` x `patch`, a product checked when
    /// the config is read.
    fn features(self) -> usize {
        3 * self.temporal * self.patch * self.patch
    }

    /// The patch grid of the canvas of `geometry`: its rows and columns of
    /// patches.
    fn patch_grid(self, geometry: Geometry) -> (usize, usize) {
        (
            geometry.target.0 / self.patch,
            geometry.target.1 / self.patch,
        )
    }

    /// The tokens of `patches` patches: one for each merged block.
    fn tokens(self, patches: usize) -> usize {
        patches / (self.merge * self.merge)
    }

    fn geometry(
        self,
        frames: usize,
        height: usize,
        width: usize,
    ) -> Result<Geometry, TransformError> {
        if frames == 0 || height == 0 || width == 0 {
            return Err(shape("GLM dimensions must be positive"));
        }
        let align =
            |value: usize| product(&[value.div_ceil(self.factor), self.factor], "GLM alignment");
        let aligned_frames = (round_half_to_even(frames as f64 / self.temporal as f64) as usize
            * self.temporal)
            .max(self.temporal);
        let volume = |n: usize, h: usize, w: usize| {
            (n as u128)
                .saturating_mul(h as u128)
                .saturating_mul(w as u128)
        };
        let mut target = (align(height)?, align(width)?);
        let mut target_volume = volume(aligned_frames, target.0, target.1);

        if target_volume < self.min_pixels as u128 {
            let scale =
                (self.min_pixels as f64 / (frames as f64 * height as f64 * width as f64)).sqrt();
            target = (
                align(((height as f64 * scale).ceil() as usize).max(1))?,
                align(((width as f64 * scale).ceil() as usize).max(1))?,
            );
            target_volume = volume(aligned_frames, target.0, target.1);
        }

        if target_volume > self.max_pixels as u128 {
            if volume(aligned_frames, self.factor, self.factor) > self.max_pixels as u128 {
                return Err(shape("GLM max_pixels is smaller than one aligned patch"));
            }
            let (mut low, mut high, mut best) = (1usize, height, (self.factor, self.factor));
            while low <= high {
                let candidate_h = low + (high - low) / 2;
                let candidate_w =
                    ((width as u128 * candidate_h as u128) / height as u128).max(1) as usize;
                let candidate = (align(candidate_h)?, align(candidate_w)?);
                if volume(aligned_frames, candidate.0, candidate.1) <= self.max_pixels as u128 {
                    best = candidate;
                    low = candidate_h + 1;
                } else {
                    high = candidate_h - 1;
                }
            }
            target = best;
        }

        let mut scale = (target.0 as f64 / height as f64).min(target.1 as f64 / width as f64);
        if volume(frames, height, width) >= self.min_pixels as u128 {
            scale = scale.min(1.0);
        }
        let geometry = Geometry {
            target,
            content: (
                ((height as f64 * scale).floor() as usize).clamp(1, target.0),
                ((width as f64 * scale).floor() as usize).clamp(1, target.1),
            ),
        };
        // The reference resize holds no aspect check and serves a picture past
        // 200:1 at the grid above. Past 200:1 it is served under the bicubic
        // filter alone, with its resize held to the allocation limit the
        // loader reserves every decoded image against
        // (`image::Limits::default()`, the decoder's).
        let (long, short) = (height.max(width) as f64, height.min(width) as f64);
        if long / short > 200.0
            && (!self.bicubic
                || image::Limits::default()
                    .max_alloc
                    .is_some_and(|limit| resize_bytes((height, width), geometry.content) > limit))
        {
            return Err(shape(format!(
                "GLM aspect ratio must be below 200:1, got {height}x{width}"
            )));
        }
        Ok(geometry)
    }
}

/// The support of the bicubic filter, in source samples on each side of an
/// output sample before a downscale widens it.
const BICUBIC_SUPPORT: f64 = 2.0;

/// An upper bound of the bytes the bicubic resize of [`prepare`] holds for
/// one frame resized from `source` to `content` (each height x width), from
/// the sizes alone: the taps of both axes (a float weight and its fixed point
/// forms, 16 bytes each), eight rows of the width pass at four floats a pixel,
/// the width-pass rows the height pass reads, one pass's bytes and the output.
fn resize_bytes(source: (usize, usize), content: (usize, usize)) -> u64 {
    let window = |input: usize, output: usize| {
        let scale = (input as f64 / output as f64).max(1.0);
        ((2.0 * BICUBIC_SUPPORT * scale).ceil() as u64)
            .saturating_add(1)
            .min(input as u64)
    };
    let (window_h, window_w) = (window(source.0, content.0), window(source.1, content.1));
    let [in_h, in_w, out_h, out_w] =
        [source.0, source.1, content.0, content.1].map(|side| side as u64);
    let taps = out_w
        .saturating_mul(window_w.saturating_add(4))
        .saturating_add(out_h.saturating_mul(window_h.saturating_add(4)));
    let rows = out_w
        .saturating_mul(window_h.saturating_add(16))
        .saturating_mul(12);
    let pass = out_w.saturating_mul(in_h).max(in_w.saturating_mul(out_h));
    taps.saturating_mul(16)
        .saturating_add(in_w.saturating_add(out_w).saturating_mul(128))
        .saturating_add(rows)
        .saturating_add(
            pass.saturating_add(out_w.saturating_mul(out_h))
                .saturating_mul(3),
        )
}

/// A video processor config's `max_image_tokens`, or the checkpoint video
/// default when the key is absent or an image config is used as a fallback.
fn video_token_budget(config: &PreProcessorConfig) -> Result<usize, TransformError> {
    if !config.extra.contains_key("video_processor_type") {
        return Ok(MAX_VIDEO_TOKENS);
    }
    if !config.extra.contains_key("max_image_tokens") {
        return Ok(MAX_VIDEO_TOKENS);
    }
    extra_usize(config, "max_image_tokens", MAX_VIDEO_TOKENS)
}

/// The reference's fused rescale and normalize for these settings
/// (`(byte - mean / rescale) / (std / rescale)`, the rounding transformers'
/// processor and an engine that normalizes on device share), refused where
/// a setting is not finite, a std is zero, or a byte would map to a
/// non-finite value.
fn glm_pixel_norm(
    config: &PreProcessorConfig,
    params: Params,
) -> Result<PixelNorm, TransformError> {
    let do_rescale = config.do_rescale.unwrap_or(true);
    let do_normalize = config.do_normalize.unwrap_or(true);
    let rescale = if do_rescale {
        config.get_rescale_factor()
    } else {
        1.0
    };
    if !rescale.is_finite()
        || (do_rescale && rescale == 0.0)
        || (do_normalize
            && (params.mean.iter().any(|value| !value.is_finite())
                || params
                    .std
                    .iter()
                    .any(|value| !value.is_finite() || *value == 0.0)))
    {
        return Err(shape("invalid GLM pixel rescale or normalization values"));
    }
    let channel_block = product(
        &[params.temporal, params.patch, params.patch],
        "GLM channel block",
    )?;
    let norm = pixel_norm(config, params.mean, params.std, channel_block);
    // A std finite as `f64` can pass `f32` as the divisor: divided by
    // infinity, every value of its channel would be zero.
    let divisors = !do_normalize
        || norm
            .divisor
            .iter()
            .all(|divisor| divisor.is_finite() && *divisor != 0.0);
    (divisors
        && norm
            .table_f32()
            .iter()
            .flatten()
            .all(|value| value.is_finite()))
    .then_some(norm)
    .ok_or_else(|| shape("GLM pixel transform overflow"))
}

/// The pixel pipeline a config sets: whether frames are resized, the filter
/// they are resized with, and the normalization of [`glm_pixel_norm`].
#[derive(Clone)]
struct Pixels {
    do_resize: bool,
    filter: FilterType,
    norm: PixelNorm,
}

impl Pixels {
    fn from_config(config: &PreProcessorConfig, params: Params) -> Result<Self, TransformError> {
        Ok(Self {
            do_resize: config.do_resize.unwrap_or(true),
            filter: pil_to_filter(config.resampling.or(Some(3))),
            norm: glm_pixel_norm(config, params)?,
        })
    }
}

/// Whether `frames` may share one clip resize kernel: at least two frames,
/// every frame matching the first's dimensions and valid RGB byte length.
fn can_share_clip_kernels<F: RgbSource>(frames: &[F]) -> bool {
    let Some(first) = frames.first() else {
        return false;
    };
    if frames.len() <= 1 {
        return false;
    }
    let size = first.dimensions();
    frames
        .iter()
        .all(|frame| frame.dimensions() == size && frame.is_valid_rgb())
}

/// Shared bicubic kernels checked against both source and target sizes.
struct ClipResize {
    kernels: ClipBicubic,
    target: (usize, usize),
}

impl ClipResize {
    fn new(
        frames: usize,
        source: (u32, u32),
        target: (usize, usize),
        do_resize: bool,
        filter: FilterType,
    ) -> Option<Self> {
        if !do_resize
            || filter != FilterType::CatmullRom
            || (source.0 as usize, source.1 as usize) == target
        {
            return None;
        }
        let target_u32 = (u32::try_from(target.0).ok()?, u32::try_from(target.1).ok()?);
        let kernels = ClipBicubic::torch_aa(frames, source, target_u32)?;
        Some(Self { kernels, target })
    }

    fn resize(
        &self,
        source_w: u32,
        source_h: u32,
        target: (usize, usize),
        raw: &[u8],
    ) -> Option<Vec<u8>> {
        if target != self.target {
            return None;
        }
        self.kernels.resize(source_w, source_h, raw)
    }
}

/// `raw`, a `source` (width, height) frame, resized to `content` (height,
/// width) by the one-off kernel of `filter`.
#[inline(always)]
fn resize_one_off(
    raw: &[u8],
    (source_w, source_h): (u32, u32),
    (content_h, content_w): (usize, usize),
    filter: FilterType,
) -> Result<Vec<u8>, TransformError> {
    let (out_w, out_h) = (content_w as u32, content_h as u32);
    let resized = if filter == FilterType::CatmullRom {
        resize_bicubic_torch_aa_rgb(raw, source_w, source_h, out_w, out_h)?
    } else {
        resize_rgb_bytes(raw, source_w, source_h, out_w, out_h, filter)?
    };
    Ok(resized.into_raw())
}

/// One frame's content as the reference lays it out before its zero padding:
/// the frame resized to the content size. The reference image and video
/// processors resize with the torchvision antialiased kernel on the bytes
/// (a bicubic `resample` takes that kernel's uint8 form, which parts from
/// Pillow's quantization by up to two levels at the scale extremes: tiny
/// upscales and 4K-8K downscales), so a bicubic resize takes the same kernel here.
fn prepare<'a, F: RgbSource>(
    frame: &'a F,
    geometry: Geometry,
    filter: FilterType,
    do_resize: bool,
) -> Result<Cow<'a, [u8]>, TransformError> {
    let (source_w, source_h) = frame.dimensions();
    let raw = frame.rgb()?;
    let (content_h, content_w) = geometry.content;
    if !do_resize || (source_w as usize, source_h as usize) == (content_w, content_h) {
        return Ok(raw);
    }
    resize_one_off(&raw, (source_w, source_h), geometry.content, filter).map(Cow::Owned)
}

/// [`prepare`] reusing `shared` bicubic kernels across frames of a clip, building
/// `shared` lazily only after `frame.rgb()` validates the first frame's bytes.
fn prepare_shared<'a, F: RgbSource>(
    frame: &'a F,
    geometry: Geometry,
    filter: FilterType,
    do_resize: bool,
    frames_len: usize,
    init_shared: &mut bool,
    shared: &mut Option<ClipResize>,
) -> Result<Cow<'a, [u8]>, TransformError> {
    let (source_w, source_h) = frame.dimensions();
    let raw = frame.rgb()?;
    let (content_h, content_w) = geometry.content;
    if !do_resize || (source_w as usize, source_h as usize) == (content_w, content_h) {
        return Ok(raw);
    }
    if *init_shared {
        *init_shared = false;
        *shared = ClipResize::new(
            frames_len,
            (source_w, source_h),
            (content_w, content_h),
            do_resize,
            filter,
        );
    }
    if let Some(bytes) = shared
        .as_ref()
        .and_then(|kernels| kernels.resize(source_w, source_h, (content_w, content_h), &raw))
    {
        return Ok(Cow::Owned(bytes));
    }
    resize_one_off(&raw, (source_w, source_h), geometry.content, filter).map(Cow::Owned)
}

/// Append resized RGB frames to `values` as merged patch rows with temporal padding; an
/// unallocated `values` takes a pooled buffer first, and errors leave a partial append. On the
/// video path with an empty `values`, replaces `values` with an unfilled `buffer_pool::try_take`
/// (dropping prior capacity), overwrites every byte before `Ok`, and clears `values` on `Err` so
/// no stale pooled bytes stay reachable.
fn encode<const IS_VIDEO: bool, F: RgbSource>(
    frames: &[F],
    budget_frames: usize,
    params: Params,
    pixels: &Pixels,
    values: &mut Vec<u8>,
) -> Result<Patches, TransformError> {
    let first = frames.first().ok_or(TransformError::EmptyBatch)?;
    let source_size = first.dimensions();
    if frames.iter().any(|frame| frame.dimensions() != source_size) {
        return Err(shape("GLM video frames must have identical dimensions"));
    }
    let do_resize = pixels.do_resize;
    let geometry = params.input_geometry(
        do_resize,
        budget_frames,
        IS_VIDEO,
        source_size.1 as usize,
        source_size.0 as usize,
    )?;
    let (content_h, content_w) = geometry.content;
    let (grid_h, grid_w) = params.patch_grid(geometry);
    let grid_t = frames.len().div_ceil(params.temporal);
    let count = product(&[grid_t, grid_h, grid_w], "GLM patch count")?;
    // Its own checked product rather than `params.features()`: reading the
    // helper here cost the `uint8` path about 67 thousand instructions an
    // image at 1920x1080.
    let features = product(
        &[3, params.temporal, params.patch, params.patch],
        "GLM features",
    )?;
    let expected = product(&[count, features], "GLM patch output size")?;
    if IS_VIDEO {
        reserve_video_buffer(VideoBuffer::OutputElements(expected))?;
        if do_resize && (content_w, content_h) != (source_size.0 as usize, source_size.1 as usize) {
            let resized_bytes = product(
                &[frames.len().min(params.temporal), content_h, content_w, 3],
                "GLM resized temporal group bytes",
            )?;
            reserve_video_buffer(VideoBuffer::ScratchBytes(resized_bytes))?;
        }
    }
    let refused =
        |error| TransformError::ReserveRefused(format!("cannot reserve GLM patch output: {error}"));
    let written = values.len();
    let unfilled = IS_VIDEO && written == 0;
    if unfilled {
        // Every sub-patch is written whole below (partial edge sub-patches
        // zeroed first), so a pooled take skips zero-filling the whole clip.
        *values = buffer_pool::try_take(expected).map_err(refused)?;
    } else {
        if values.capacity() == 0 {
            *values = buffer_pool::take_empty(expected).map_err(refused)?;
        }
        values.try_reserve_exact(expected).map_err(refused)?;
        // Write bounded row slices rather than growing the Vec for each pixel.
        values.resize(written + expected, 0);
    }
    let norm = pixels.norm;
    let filter = pixels.filter;
    let mut init_shared = IS_VIDEO && can_share_clip_kernels(frames);
    let mut shared: Option<ClipResize> = None;
    let merged_patch = params.merge * params.patch;
    let splitter = RgbSplitter::detect();
    let short_rows = IS_VIDEO && splits_short_rows(params.patch);
    let whole_rows = IS_VIDEO && params.patch >= rgb_runs::WHOLE_RUN;
    // One channel of a patch holds its plane once per frame of the temporal patch.
    let plane = params.patch * params.patch;
    let channel = params.temporal * plane;

    let mut remaining = &mut values[written..];
    for temporal_index in 0..grid_t {
        let start = temporal_index * params.temporal;
        let end = (start + params.temporal).min(frames.len());
        let prepared = match frames[start..end]
            .iter()
            .map(|frame| {
                if IS_VIDEO {
                    prepare_shared(
                        frame,
                        geometry,
                        filter,
                        do_resize,
                        frames.len(),
                        &mut init_shared,
                        &mut shared,
                    )
                } else {
                    prepare(frame, geometry, filter, do_resize)
                }
            })
            .collect::<Result<Vec<_>, _>>()
        {
            Ok(prepared) => prepared,
            Err(error) => {
                if unfilled {
                    values.clear();
                }
                return Err(error);
            }
        };
        if let Err(error) = TransformError::if_empty(&prepared) {
            if unfilled {
                values.clear();
            }
            return Err(error);
        }
        for patch_row in 0..grid_h / params.merge {
            for patch_col in 0..grid_w / params.merge {
                let (y0, x0) = (patch_row * merged_patch, patch_col * merged_patch);
                for merge_h in 0..params.merge {
                    for merge_w in 0..params.merge {
                        let (patch, rest) = remaining.split_at_mut(3 * channel);
                        remaining = rest;
                        let top = y0 + merge_h * params.patch;
                        let left = (x0 + merge_w * params.patch).min(content_w);
                        let run = (content_w - left).min(params.patch);
                        let rows = content_h.saturating_sub(top).min(params.patch);
                        let full = run == params.patch && rows == params.patch;
                        if unfilled && !full {
                            // Partial edge sub-patches clear canvas padding before splitting.
                            patch.fill(0);
                        }
                        let (red, rest) = patch.split_at_mut(channel);
                        let (green, blue) = rest.split_at_mut(channel);
                        // Two arms choose the splitter once per sub-patch,
                        // outside the frame loop.
                        if full && short_rows {
                            let first = (top * content_w + left) * 3;
                            for (temporal, raw) in prepared.iter().enumerate() {
                                let at = temporal * plane;
                                splitter.split_rows_short(
                                    &raw[first..],
                                    content_w,
                                    &mut red[at..at + plane],
                                    &mut green[at..at + plane],
                                    &mut blue[at..at + plane],
                                    params.patch,
                                );
                            }
                        } else if full && whole_rows {
                            let first = (top * content_w + left) * 3;
                            for (temporal, raw) in prepared.iter().enumerate() {
                                let at = temporal * plane;
                                splitter.split_rows(
                                    &raw[first..],
                                    content_w,
                                    &mut red[at..at + plane],
                                    &mut green[at..at + plane],
                                    &mut blue[at..at + plane],
                                    params.patch,
                                );
                            }
                        } else {
                            for (temporal, raw) in prepared.iter().enumerate() {
                                for patch_y in 0..rows {
                                    let row = ((top + patch_y) * content_w + left) * 3;
                                    let at = temporal * plane + patch_y * params.patch;
                                    splitter.split(
                                        &raw[row..row + run * 3],
                                        &mut red[at..at + run],
                                        &mut green[at..at + run],
                                        &mut blue[at..at + run],
                                    );
                                }
                            }
                        }
                        // A frame past the clip's end repeats the last one.
                        for temporal in prepared.len()..params.temporal {
                            for copies in [&mut *red, &mut *green, &mut *blue] {
                                copies.copy_within(
                                    (temporal - 1) * plane..temporal * plane,
                                    temporal * plane,
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    debug_assert!(remaining.is_empty());
    Ok(Patches {
        norm,
        grid: (grid_t, grid_h, grid_w),
        count,
        tokens: params.tokens(count),
    })
}

/// The bytes of a batch's wire: `elements` per image, `element_size` bytes
/// each, refused where the sum or the product overflows `usize`.
fn wire_len(elements: &[usize], element_size: usize) -> Result<usize, TransformError> {
    elements
        .iter()
        .try_fold(0usize, |total, &elements| total.checked_add(elements))
        .and_then(|total| total.checked_mul(element_size))
        .ok_or_else(|| shape("GLM image batch size overflow"))
}

/// One image's patches as [`encode`] lays out its bytes, written once
/// through `writer` into `band`: the canvas of `geometry` over `rgb`, the
/// image's bytes at the content size. A sub-patch's rows are split into its
/// three channel planes, zero where the canvas runs past the content; each
/// plane is converted in one run into its first temporal copy, which the
/// other copies repeat, so the canvas past the content takes the word of a
/// zero byte and nothing is converted twice. The merged blocks go to the
/// pool in bands by the rule the write of the bytes splits its patch rows
/// by ([`EncoderInput::into_bytes_as`]): the image's patches, at least 32 a
/// band.
fn write_image_wire(
    rgb: &[u8],
    geometry: Geometry,
    params: Params,
    writer: &WireWriter,
    band: &mut [u8],
) -> Result<(), TransformError> {
    let (grid_h, grid_w) = params.patch_grid(geometry);
    let tasks = execution::task_count(band.len(), grid_h * grid_w, 32);
    write_image_wire_in_bands(rgb, geometry, params, writer, band, tasks)
}

/// [`write_image_wire`] in `tasks` bands, every band through the one split
/// of whole sub-patches that [`splits_short_rows`] chooses here, once an
/// image, from the config's patch.
fn write_image_wire_in_bands(
    rgb: &[u8],
    geometry: Geometry,
    params: Params,
    writer: &WireWriter,
    band: &mut [u8],
    tasks: usize,
) -> Result<(), TransformError> {
    if writer.uses_bf16_affine_twin(params.patch, params.temporal, band.len()) {
        write_image_wire_in_bands_twin14(rgb, geometry, params, writer, band, tasks)
    } else if splits_short_rows(params.patch) {
        write_image_wire_in_bands_short_rows(rgb, geometry, params, writer, band, tasks)
    } else {
        write_image_wire_in_bands_of::<false, _>(rgb, geometry, params, writer, band, tasks)
    }
}

/// Out-of-line patch-14 temporal-2 bfloat16 band writer fusing both temporal
/// copies in one vector pass, leaving other patch sizes and dtypes on the
/// unchanged base paths.
#[inline(never)]
fn write_image_wire_in_bands_twin14(
    rgb: &[u8],
    geometry: Geometry,
    params: Params,
    writer: &WireWriter,
    band: &mut [u8],
    tasks: usize,
) -> Result<(), TransformError> {
    write_image_wire_in_bands_of::<true, _>(
        rgb,
        geometry,
        Params {
            patch: 14,
            temporal: 2,
            ..params
        },
        &TwinBf16(writer),
        band,
        tasks,
    )
}

/// [`write_image_wire_in_bands_of`] with the short split, never inlined:
/// [`write_image_wire_in_bands`] keeps only a call to it beside the band
/// writer that every other patch side runs. Dispatches 16-bit table-only
/// writers (`float16`, or `bfloat16` without a vector formula) once per image
/// into [`write_image_wire_in_bands_short_half_table`] so the table strip loop
/// does not share register pressure with the inlined vector `bfloat16` writer.
#[inline(never)]
fn write_image_wire_in_bands_short_rows(
    rgb: &[u8],
    geometry: Geometry,
    params: Params,
    writer: &WireWriter,
    band: &mut [u8],
    tasks: usize,
) -> Result<(), TransformError> {
    if let Some(tables) = half_table_only(writer) {
        return write_image_wire_in_bands_short_half_table(
            rgb, geometry, params, tables, band, tasks,
        );
    }
    write_image_wire_in_bands_of::<true, _>(rgb, geometry, params, writer, band, tasks)
}

#[cfg(test)]
thread_local! {
    static TOOK_SHORT_HALF_TABLE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Returns the three 16-bit channel lookup tables when `writer` converts
/// pixels purely through 16-bit tables (`float16`, or `bfloat16` without a
/// vector formula).
fn half_table_only(writer: &WireWriter) -> Option<&[[u16; 256]; 3]> {
    match writer {
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        WireWriter::Half {
            tables,
            formula: None,
        } => Some(tables),
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        WireWriter::Half { tables } => Some(tables),
        _ => None,
    }
}

/// Strip writer parameterizing [`write_image_wire_in_bands_of`] and
/// [`write_wire_blocks`] so the band split, scratch reserve, shape error, edge
/// strips, and temporal copies live in one frame while each writer
/// monomorphizes its own inner strip loop.
trait RunWriter: StripWriter {
    const TWIN_BF16: bool = false;
    /// Reached only when `Self::TWIN_BF16` is true (`write_wire_blocks`); `TwinBf16`, the sole such writer, overrides it.
    #[inline(always)]
    fn write_run_twin(&self, first: &mut [u8], copies: &mut [u8], src: &[u8], channel: usize) {
        self.write_run(first, src, channel);
        for copy in copies.chunks_exact_mut(first.len()) {
            copy.copy_from_slice(first);
        }
    }
}

impl RunWriter for WireWriter {}

impl RunWriter for F16Formula {}

/// Out-of-line `float16` formula band writer keeping `WireWriter`'s `bfloat16`
/// code untouched.
#[inline(never)]
fn write_image_wire_f16(
    rgb: &[u8],
    geometry: Geometry,
    params: Params,
    formula: F16Formula,
    band: &mut [u8],
) -> Result<(), TransformError> {
    let (grid_h, grid_w) = params.patch_grid(geometry);
    let tasks = execution::task_count(band.len(), grid_h * grid_w, 32);
    if splits_short_rows(params.patch) {
        write_image_wire_in_bands_of::<true, _>(rgb, geometry, params, &formula, band, tasks)
    } else {
        write_image_wire_in_bands_of::<false, _>(rgb, geometry, params, &formula, band, tasks)
    }
}

/// Patch-14 temporal-2 `bfloat16` affine twin writer: monomorphizing
/// [`write_image_wire_in_bands_of`] over this type fuses both temporal copies
/// without touching [`WireWriter`] or [`HalfTables`].
struct TwinBf16<'a>(&'a WireWriter);

impl StripWriter for TwinBf16<'_> {
    #[inline(always)]
    fn element_size(&self) -> usize {
        2
    }

    #[inline(always)]
    fn write_run(&self, dst: &mut [u8], src: &[u8], channel: usize) {
        self.0.write_run(dst, src, channel);
    }
}

impl RunWriter for TwinBf16<'_> {
    const TWIN_BF16: bool = true;

    #[inline(always)]
    fn write_run_twin(&self, first: &mut [u8], second: &mut [u8], src: &[u8], channel: usize) {
        self.0.write_run_twin(first, second, src, channel);
    }
}

/// 16-bit table-only strip writer (`float16`, or `bfloat16` without a vector
/// formula): monomorphizing [`write_image_wire_in_bands_of`] over this type
/// keeps the table strip loop free of `WireWriter`'s inlined vector `bfloat16`
/// live set.
struct HalfTables<'a>(&'a [[u16; 256]; 3]);

impl StripWriter for HalfTables<'_> {
    #[inline(always)]
    fn element_size(&self) -> usize {
        2
    }

    #[inline(always)]
    fn write_run(&self, dst: &mut [u8], src: &[u8], channel: usize) {
        debug_assert_eq!(dst.len(), src.len() * self.element_size());
        let table = &self.0[channel];
        for (d, &v) in dst.as_chunks_mut::<2>().0.iter_mut().zip(src) {
            *d = table[usize::from(v)].to_le_bytes();
        }
    }
}

impl RunWriter for HalfTables<'_> {}

/// Out-of-line short-row (`splits_short_rows`) band writer specialized for
/// 16-bit table-only wires (`float16` / non-formula `bfloat16`), keeping the
/// table strip loop's live set out of the vector `bfloat16` writer's closure.
#[inline(never)]
fn write_image_wire_in_bands_short_half_table(
    rgb: &[u8],
    geometry: Geometry,
    params: Params,
    tables: &[[u16; 256]; 3],
    band: &mut [u8],
    tasks: usize,
) -> Result<(), TransformError> {
    #[cfg(test)]
    TOOK_SHORT_HALF_TABLE.set(TOOK_SHORT_HALF_TABLE.get() + 1);
    write_image_wire_in_bands_of::<true, _>(rgb, geometry, params, &HalfTables(tables), band, tasks)
}

/// [`write_image_wire`] in `tasks` bands of whole merged blocks, one task
/// each. Each band's scratch (one sub-patch's three channel planes, sized by
/// the config's patch) is reserved here, fallibly and before any band is
/// dispatched, so a refused reserve is the crate's refusal rather than an
/// abort inside a task.
fn write_image_wire_in_bands_of<const SHORT_ROWS: bool, W: RunWriter>(
    rgb: &[u8],
    geometry: Geometry,
    params: Params,
    writer: &W,
    band: &mut [u8],
    tasks: usize,
) -> Result<(), TransformError> {
    let (grid_h, grid_w) = params.patch_grid(geometry);
    let (block_rows, block_cols) = (grid_h / params.merge, grid_w / params.merge);
    let blocks = product(&[block_rows, block_cols], "GLM merged block count")?;
    let block_bytes = product(
        &[
            params.merge,
            params.merge,
            params.features(),
            writer.element_size(),
        ],
        "GLM merged block bytes",
    )?;
    if product(&[blocks, block_bytes], "GLM image wire bytes")? != band.len() {
        return Err(shape(format!(
            "GLM image wire band holds {} bytes, {blocks} merged blocks of {block_bytes} needed",
            band.len()
        )));
    }
    // A sub-patch's planes: within the patch row checked at load.
    let scratch_len = 3 * params.patch * params.patch;
    let scratch = || {
        let mut planes = Vec::new();
        planes.try_reserve_exact(scratch_len).map_err(|error| {
            TransformError::ReserveRefused(format!("cannot reserve GLM patch planes: {error}"))
        })?;
        planes.resize(scratch_len, 0);
        Ok::<_, TransformError>(planes)
    };
    let write_blocks = |first_block: usize, band: &mut [u8], planes: &mut [u8]| {
        write_wire_blocks::<SHORT_ROWS, W>(
            rgb,
            geometry.content,
            params,
            writer,
            (block_cols, first_block),
            band,
            block_bytes,
            planes,
        );
    };
    if tasks <= 1 {
        write_blocks(0, band, &mut scratch()?);
        return Ok(());
    }
    let band_blocks = blocks.div_ceil(tasks).max(1);
    let mut scratches = (0..blocks.div_ceil(band_blocks))
        .map(|_| scratch())
        .collect::<Result<Vec<_>, _>>()?;
    execution::scope(|spawner| {
        let write_blocks = &write_blocks;
        let bands = band.chunks_mut(band_blocks * block_bytes);
        for (index, (band, planes)) in bands.zip(&mut scratches).enumerate() {
            spawner.spawn(move |_| write_blocks(index * band_blocks, band, planes));
        }
    });
    Ok(())
}

/// Whether a whole sub-patch of `patch` pixels a side goes to
/// [`RgbSplitter::split_rows_short`] (sides eight to fifteen, GLM's fourteen
/// among them) rather than [`RgbSplitter::split_rows`]. On x86-64 with AVX2
/// the short form takes one sixteen-pixel step a row at fourteen whenever 48
/// bytes remain from the row's start (and one or two eight-pixel steps
/// otherwise) in place, where `split_rows` enters the split of one run once a
/// row; on every other target (AArch64, x86-64 without AVX2) both are a split
/// call a row. The planes are the same bytes on every target.
pub(super) fn splits_short_rows(patch: usize) -> bool {
    (rgb_runs::SHORT_RUN..rgb_runs::WHOLE_RUN).contains(&patch)
}

/// [`write_image_wire`] over the merged blocks from `first_block` on, as
/// many as `band` holds (`block_bytes` each), `block_cols` blocks to a row
/// of the canvas, splitting each sub-patch into `planes` (three planes of
/// `patch` x `patch`, reserved by the caller); a whole sub-patch through
/// [`RgbSplitter::split_rows_short`] where `SHORT_ROWS`
/// ([`splits_short_rows`]), else [`RgbSplitter::split_rows`].
#[expect(
    clippy::too_many_arguments,
    reason = "one band of an image's wire: the bytes, their size, the layout, the writer, the band and its scratch"
)]
fn write_wire_blocks<const SHORT_ROWS: bool, W: RunWriter>(
    rgb: &[u8],
    (content_h, content_w): (usize, usize),
    params: Params,
    writer: &W,
    (block_cols, first_block): (usize, usize),
    band: &mut [u8],
    block_bytes: usize,
    planes: &mut [u8],
) {
    let patch = params.patch;
    let merged_patch = params.merge * patch;
    let plane = patch * patch;
    let plane_bytes = plane * writer.element_size();
    let channel_bytes = params.temporal * plane_bytes;
    let splitter = RgbSplitter::detect();
    // Of the length the planes take, so their splits below need no checks.
    let planes = &mut planes[..3 * plane];
    for (index, block) in band.chunks_exact_mut(block_bytes).enumerate() {
        let block_index = first_block + index;
        let y0 = block_index / block_cols * merged_patch;
        let x0 = block_index % block_cols * merged_patch;
        let sub_patches = block.chunks_exact_mut(3 * channel_bytes);
        for (sub_patch, cells) in sub_patches.enumerate() {
            let top = y0 + sub_patch / params.merge * patch;
            let left = (x0 + sub_patch % params.merge * patch).min(content_w);
            let run = (content_w - left).min(patch);
            let rows = content_h.saturating_sub(top).min(patch);
            let (red, rest) = planes.split_at_mut(plane);
            let (green, blue) = rest.split_at_mut(plane);
            if run == patch && rows == patch {
                // The patch's rows lie a content row apart; leaving the rest of
                // the frame in view on SHORT_ROWS lets the last row of a 14-pixel
                // patch take the 16-pixel step except at the bottom-right corner.
                let first = top * content_w + left;
                if SHORT_ROWS {
                    splitter.split_rows_short(
                        &rgb[first * 3..],
                        content_w,
                        red,
                        green,
                        blue,
                        patch,
                    );
                } else {
                    let end = first + (patch - 1) * content_w + patch;
                    let source = &rgb[first * 3..end * 3];
                    splitter.split_rows(source, content_w, red, green, blue, patch);
                }
            } else {
                // The canvas past the content is zero bytes.
                for plane in [&mut *red, &mut *green, &mut *blue] {
                    plane.fill(0);
                }
                for patch_y in 0..rows {
                    let row = ((top + patch_y) * content_w + left) * 3;
                    let at = patch_y * patch;
                    splitter.split(
                        &rgb[row..row + run * 3],
                        &mut red[at..at + run],
                        &mut green[at..at + run],
                        &mut blue[at..at + run],
                    );
                }
            }
            for (channel, (source, words)) in planes
                .chunks_exact(plane)
                .zip(cells.chunks_exact_mut(channel_bytes))
                .enumerate()
            {
                let (first, copies) = words.split_at_mut(plane_bytes);
                if W::TWIN_BF16 {
                    writer.write_run_twin(first, copies, source, channel);
                } else {
                    writer.write_run(first, source, channel);
                    for copy in copies.chunks_exact_mut(plane_bytes) {
                        copy.copy_from_slice(first);
                    }
                }
            }
        }
    }
}

fn preprocess_video_frames<F: RgbSource>(
    frames: &[F],
    params: Params,
    pixels: &Pixels,
    clip: &VideoClipOptions,
) -> Result<PreprocessedEncoderInputs, TransformError> {
    let original = frames
        .first()
        .ok_or(TransformError::EmptyBatch)?
        .dimensions();
    let mut values = Vec::new();
    let patches = encode::<true, _>(frames, frames.len(), params, pixels, &mut values)?;
    let fps = clip.sample_fps;
    if !fps.is_finite() || fps <= 0.0 {
        return Err(shape(format!("GLM video fps must be positive, got {fps}")));
    }
    let (grid_t, grid_h, grid_w) = patches.grid;
    let tensor = Array2::from_shape_vec((patches.count, params.features()), values)
        .map_err(|error| shape(format!("failed to build GLM video patches: {error}")))?;
    Ok(PreprocessedEncoderInputs::new(
        EncoderInput::bytes(tensor, patches.norm),
        vec![patches.tokens],
        vec![original],
    )
    .with_extra(
        "video_grid_thw",
        ModelSpecificValue::int_2d(vec![grid_t as i64, grid_h as i64, grid_w as i64], 1, 3),
    )
    .with_extra(
        "patches_per_video",
        ModelSpecificValue::int_1d(vec![patches.count as i64]),
    )
    .with_extra(
        "patches_per_image",
        ModelSpecificValue::int_1d(vec![patches.count as i64]),
    )
    .with_extra(
        "video_second_per_grid",
        ModelSpecificValue::Tensor {
            data: vec![(params.temporal as f64 / fps) as f32],
            shape: vec![1],
        },
    ))
}

/// The elements of one image's patches over the canvas of `geometry`: the
/// canvas's pixels, three channels each, laid over the whole temporal patch.
fn canvas_elements(params: Params, geometry: Geometry) -> Result<usize, TransformError> {
    product(
        &[geometry.target.0, geometry.target.1, 3, params.temporal],
        "GLM image tensor elements",
    )
}

/// A batch of images' outputs around their encoder input, the same for
/// both of its forms, in request order: every image's grid, patch count and
/// token count.
struct ImageOutputs {
    grids: Vec<[i64; 3]>,
    counts: Vec<i64>,
    tokens: Vec<usize>,
}

impl ImageOutputs {
    fn with_capacity(images: usize) -> Self {
        Self {
            grids: Vec::with_capacity(images),
            counts: Vec::with_capacity(images),
            tokens: Vec::with_capacity(images),
        }
    }

    fn push(
        &mut self,
        (grid_t, grid_h, grid_w): (usize, usize, usize),
        count: usize,
        tokens: usize,
    ) {
        self.grids
            .push([grid_t as i64, grid_h as i64, grid_w as i64]);
        self.counts.push(count as i64);
        self.tokens.push(tokens);
    }

    /// The outputs around `encoder_input`, with every image's size.
    fn into_inputs(
        self,
        images: &[&DynamicImage],
        encoder_input: EncoderInput,
    ) -> PreprocessedEncoderInputs {
        PreprocessedEncoderInputs::new(
            encoder_input,
            self.tokens,
            images
                .iter()
                .copied()
                .map(GenericImageView::dimensions)
                .collect(),
        )
        .with_extra(
            "image_grid_thw",
            ModelSpecificValue::int_2d(self.grids.into_flattened(), images.len(), 3),
        )
        .with_extra("patches_per_image", ModelSpecificValue::int_1d(self.counts))
    }
}

/// Expected byte length of an interleaved RGB frame, or `None` on overflow.
fn checked_rgb_len(width: usize, height: usize) -> Option<usize> {
    width.checked_mul(height)?.checked_mul(3)
}

fn rgb_len(width: usize, height: usize) -> Result<usize, TransformError> {
    checked_rgb_len(width, height).ok_or_else(|| overflow_error("GLM RGB byte length"))
}

fn product(values: &[usize], label: &str) -> Result<usize, TransformError> {
    values
        .iter()
        .try_fold(1usize, |total, value| total.checked_mul(*value))
        .ok_or_else(|| overflow_error(label))
}

fn overflow_error(label: &str) -> TransformError {
    shape(format!("{label} overflow"))
}

fn validate_rgb(width: usize, height: usize, actual: usize) -> Result<(), TransformError> {
    let expected = rgb_len(width, height)?;
    if actual != expected {
        return Err(TransformError::InvalidShape {
            expected: format!("{width}x{height} RGB frame ({expected} bytes)"),
            actual: vec![actual],
        });
    }
    Ok(())
}

fn shape(message: impl Into<String>) -> TransformError {
    TransformError::ShapeError(message.into())
}

#[derive(Clone)]
pub struct Glm53FlashProcessor {
    /// The modality the processor was built for, whose geometry `params` is.
    modality: Modality,
    params: Params,
    pixels: Pixels,
    f16_formula: F16FormulaVerdict,
}

impl Default for Glm53FlashProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Glm53FlashProcessor {
    /// The image processor of the default preprocessor config.
    #[expect(
        clippy::expect_used,
        reason = "the default config sets the checkpoint geometry and CLIP normalization"
    )]
    pub(crate) fn new() -> Self {
        Self::from_config_for(&PreProcessorConfig::default(), Modality::Image)
            .expect("the default preprocessor config is valid")
    }

    /// Resolve the budgets of `modality` (image or video) and the pixel
    /// transform of `config` once; a config the processor cannot serve for
    /// that modality is refused here. Only that modality's settings are
    /// read, so a setting only the other modality's path would refuse does
    /// not stop it. Any other modality is refused.
    pub fn from_config_for(
        config: &PreProcessorConfig,
        modality: Modality,
    ) -> Result<Self, TransformError> {
        let video = match modality {
            Modality::Image => false,
            Modality::Video => true,
            other => {
                return Err(shape(format!(
                    "GLM preprocesses images and video, not {other}"
                )))
            }
        };
        let params = Params::from_config(config, video)?;
        let pixels = Pixels::from_config(config, params)?;
        // With resizing on, the smallest canvas is one aligned patch: a
        // budget under it takes no input, whatever its size.
        if pixels.do_resize && params.max_pixels < params.factor * params.factor * params.temporal {
            return Err(shape("GLM max_pixels is smaller than one aligned patch"));
        }
        let f16_formula = F16FormulaVerdict::for_norm(&pixels.norm);
        Ok(Self {
            modality,
            params,
            pixels,
            f16_formula,
        })
    }

    /// The geometry [`encode`] lays an image of `width` x `height` on, with
    /// the image budgets it was planned under; the error the encode gives
    /// for a size it refuses.
    fn image_geometry(
        &self,
        width: u32,
        height: u32,
    ) -> Result<(Params, Geometry), TransformError> {
        let params = self.params_for(Modality::Image)?;
        let geometry = params.input_geometry(
            self.pixels.do_resize,
            params.temporal,
            false,
            height as usize,
            width as usize,
        )?;
        Ok((params, geometry))
    }

    /// The same padded canvas used by encoding, without allocating pixels.
    fn image_elements(&self, width: u32, height: u32) -> Result<usize, TransformError> {
        let (params, geometry) = self.image_geometry(width, height)?;
        canvas_elements(params, geometry)
    }

    /// [`VisionPreProcessor::preprocess`] written once through `write_band`, in
    /// `dtype`: every image's patches straight into the wire, in the order
    /// and with the values `preprocess` and the write in `dtype` give them,
    /// and no byte tensor between.
    #[inline(never)]
    fn preprocess_into_wire(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
        write_band: impl Fn(&[u8], Geometry, Params, &mut [u8]) -> Result<(), TransformError>,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        TransformError::if_empty(images)?;
        let params = self.params_for(Modality::Image)?;
        let geometries = images
            .iter()
            .map(|image| Ok(self.image_geometry(image.width(), image.height())?.1))
            .collect::<Result<Vec<_>, TransformError>>()?;
        let elements = geometries
            .iter()
            .map(|&geometry| canvas_elements(params, geometry))
            .collect::<Result<Vec<_>, _>>()?;
        let len = wire_len(&elements, dtype.element_size())?;
        // A pooled buffer: its bytes are a previous request's until every
        // image's band is written, and the bands cover it.
        let mut wire = buffer_pool::try_take(len).map_err(|error| {
            TransformError::ReserveRefused(format!("cannot reserve GLM image batch: {error}"))
        })?;
        let written = (|| {
            let mut outputs = ImageOutputs::with_capacity(images.len());
            let mut patches = 0;
            let mut rest = wire.as_mut_slice();
            for ((image, &geometry), elements) in images.iter().zip(&geometries).zip(elements) {
                // A part of `len`, whose sum and product are checked.
                let (band, tail) = rest.split_at_mut(elements * dtype.element_size());
                rest = tail;
                let rgb = prepare(*image, geometry, self.pixels.filter, self.pixels.do_resize)?;
                write_band(&rgb, geometry, params, band)?;
                let (grid_h, grid_w) = params.patch_grid(geometry);
                let count = grid_h * grid_w;
                patches += count;
                outputs.push((1, grid_h, grid_w), count, params.tokens(count));
            }
            debug_assert!(rest.is_empty(), "the image bands cover the wire");
            Ok((outputs, patches))
        })();
        // A refusal past the take (a resize, a scratch reserve) gives the
        // wire back to the pool.
        let (outputs, patches) = match written {
            Ok(written) => written,
            Err(error) => {
                buffer_pool::recycle(wire);
                return Err(error);
            }
        };
        let encoder_input = EncoderInput::wire(
            wire,
            dtype,
            vec![patches, params.features()],
            self.pixels.norm,
        )
        .map_err(shape)?;
        Ok(outputs.into_inputs(images, encoder_input))
    }

    /// The budgets for a call of `modality`: this processor's own, or the
    /// error for a call of the modality it was not built for.
    fn params_for(&self, modality: Modality) -> Result<Params, TransformError> {
        if modality == self.modality {
            Ok(self.params)
        } else {
            Err(shape(format!(
                "this GLM processor was built for {} preprocessing, not {modality}",
                self.modality
            )))
        }
    }
}

impl VisionPreProcessor for Glm53FlashProcessor {
    /// Image geometry and normalization depend only on that image's config.
    /// Video frames, in contrast, share a clip budget and temporal grouping.
    fn supports_per_image_preprocessing(&self) -> bool {
        self.modality == Modality::Image
    }

    /// Image BF16 rows and metadata can be split without sharing a clip budget.
    fn supports_bf16_batch_cache(&self) -> bool {
        self.supports_per_image_preprocessing()
    }

    /// Estimate the exact output size using the encoder's resize and padding rules.
    fn image_input_elements(&self, width: u32, height: u32) -> Option<usize> {
        self.image_elements(width, height).ok()
    }

    fn default_mean(&self) -> [f64; 3] {
        PreProcessorConfig::CLIP_MEAN
    }

    fn default_std(&self) -> [f64; 3] {
        PreProcessorConfig::CLIP_STD
    }

    /// The patches are the image's own bytes, so an engine that normalizes on
    /// device takes them as they are.
    fn emits_pixel_bytes(&self) -> bool {
        true
    }

    /// Pack independent images into one exactly reserved tensor in request order.
    fn preprocess(
        &self,
        images: &[&DynamicImage],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        TransformError::if_empty(images)?;
        let params = self.params_for(Modality::Image)?;
        let norm = self.pixels.norm;
        // Plan the complete batch once instead of reallocating and copying
        // all earlier images whenever the growing output exhausts capacity.
        let expected = images.iter().try_fold(0usize, |total, image| {
            total
                .checked_add(self.image_elements(image.width(), image.height())?)
                .ok_or_else(|| shape("GLM image batch size overflow"))
        })?;
        let mut values = buffer_pool::take_empty(expected).map_err(|error| {
            TransformError::ReserveRefused(format!("cannot reserve GLM image batch: {error}"))
        })?;
        let mut outputs = ImageOutputs::with_capacity(images.len());
        for image in images {
            let patches = encode::<false, _>(
                std::slice::from_ref(*image),
                params.temporal,
                params,
                &self.pixels,
                &mut values,
            )?;
            outputs.push(patches.grid, patches.count, patches.tokens);
        }
        let total = values.len() / params.features();
        let tensor = Array2::from_shape_vec((total, params.features()), values)
            .map_err(|error| shape(format!("failed to build GLM image patches: {error}")))?;
        Ok(outputs.into_inputs(images, EncoderInput::bytes(tensor, norm)))
    }

    /// The batch written once in `dtype` (a float dtype) through the crate's
    /// writer of the processor's normalization, so the shared batch cache,
    /// which also reprocesses mixed hit/miss batches, takes wire storage
    /// directly and can retain the newly seen images. `None` for `uint8`,
    /// whose bytes are `preprocess`'s own, and for a video processor.
    fn preprocess_wire(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        if self.modality != Modality::Image {
            return None;
        }
        if dtype == EncoderDtype::Float16 {
            if let Some(formula) = self.f16_formula.formula() {
                return Some(self.preprocess_into_wire(
                    images,
                    EncoderDtype::Float16,
                    |rgb, g, p, band| write_image_wire_f16(rgb, g, p, formula, band),
                ));
            }
        }
        // Made per call: the processor keeps its normalization rather than a
        // table, and `new` takes the vector formula from it where the core
        // has one, which a writer of tables alone (`of_table`) would not.
        // Its tables, 256 values a channel, are small beside one image's
        // wire.
        let writer = WireWriter::new(&self.pixels.norm, dtype)?;
        Some(self.preprocess_into_wire(images, dtype, |rgb, g, p, band| {
            write_image_wire(rgb, g, p, &writer, band)
        }))
    }

    fn preprocess_video(
        &self,
        frames: &[DynamicImage],
        clip: &VideoClipOptions,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        preprocess_video_frames(
            frames,
            self.params_for(Modality::Video)?,
            &self.pixels,
            clip,
        )
    }

    fn preprocess_video_rgb(
        &self,
        frames: &[RgbFrameRef<'_>],
        clip: &VideoClipOptions,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        preprocess_video_frames(
            frames,
            self.params_for(Modality::Video)?,
            &self.pixels,
            clip,
        )
    }

    /// The tokens of one image, counted on the canvas the encode works on
    /// (the budget search's target, or the source itself under
    /// `do_resize: false`); the preprocessing error for a size it refuses.
    fn calculate_num_tokens(&self, width: u32, height: u32) -> Result<usize, TransformError> {
        let (params, geometry) = self.image_geometry(width, height)?;
        let (grid_h, grid_w) = params.patch_grid(geometry);
        Ok(params.tokens(grid_h * grid_w))
    }

    fn model_name(&self) -> &'static str {
        "glm-5.3-flash"
    }

    fn get_processed_size(&self) -> Option<(u32, u32)> {
        None
    }
}

#[cfg(test)]
mod tests {
    use image::{Rgb, RgbImage};

    use super::*;
    use crate::test_support::{hex, lcg_bytes};

    /// Cached slices must be exactly the same pixels and metadata as a batch,
    /// including different image sizes, repeated images and custom normalization.
    #[test]
    fn independent_images_and_size_estimates_match_the_batch() {
        use std::collections::HashMap;

        use crate::{EncoderDtype, FieldLayout};

        let layouts = HashMap::from([
            ("image_grid_thw".to_string(), FieldLayout::Batched),
            ("patches_per_image".to_string(), FieldLayout::Batched),
        ]);
        let configs = [
            PreProcessorConfig::default(),
            PreProcessorConfig::from_json(
                r#"{"max_image_tokens":32,"patch_expand_factor":2,"do_normalize":false}"#,
            ).unwrap(),
            PreProcessorConfig::from_json(
                r#"{"do_resize":false,"temporal_patch_size":3,"image_mean":[0.1,0.2,0.3],"image_std":[0.2,0.4,0.8]}"#,
            ).unwrap(),
        ];
        let images: Vec<DynamicImage> = [(56, 112), (280, 84), (112, 56)]
            .into_iter()
            .map(|(w, h)| {
                RgbImage::from_fn(w, h, |x, y| {
                    Rgb([(x % 251) as u8, (y % 241) as u8, ((x + y) % 239) as u8])
                })
                .into()
            })
            .collect();
        let refs = [&images[2], &images[0], &images[1], &images[2]];
        for config in configs {
            let processor = Glm53FlashProcessor::from_config_for(&config, Modality::Image).unwrap();
            assert!(processor.supports_per_image_preprocessing());
            assert!(processor.supports_bf16_batch_cache());
            let parts: Vec<_> = refs
                .iter()
                .map(|image| {
                    let output = processor.preprocess(&[*image]).unwrap();
                    assert_eq!(
                        processor.image_input_elements(image.width(), image.height()),
                        Some(output.encoder_input.len())
                    );
                    output
                })
                .collect();
            let joined =
                PreprocessedEncoderInputs::concat_refs(&parts.iter().collect::<Vec<_>>(), &layouts)
                    .unwrap();
            let batch = processor.preprocess(&refs).unwrap();
            let wire = processor
                .preprocess_wire(&refs, EncoderDtype::BFloat16)
                .unwrap()
                .unwrap();
            assert!(matches!(
                wire.encoder_input,
                EncoderInput::Wire {
                    dtype: EncoderDtype::BFloat16,
                    ..
                }
            ));
            assert_eq!(
                wire.encoder_input.write_as(EncoderDtype::BFloat16),
                batch.encoder_input.write_as(EncoderDtype::BFloat16)
            );
            assert_eq!(wire.encoder_input.shape(), batch.encoder_input.shape());
            assert_eq!(wire.feature_token_counts, batch.feature_token_counts);
            assert_eq!(wire.item_sizes, batch.item_sizes);
            assert!(processor
                .preprocess_wire(&refs, EncoderDtype::Uint8)
                .is_none());
            assert_eq!(joined.encoder_input.shape(), batch.encoder_input.shape());
            assert_eq!(joined.feature_token_counts, batch.feature_token_counts);
            assert_eq!(joined.item_sizes, batch.item_sizes);
            for dtype in [
                EncoderDtype::Uint8,
                EncoderDtype::Float32,
                EncoderDtype::BFloat16,
            ] {
                assert_eq!(
                    joined.encoder_input.write_as(dtype),
                    batch.encoder_input.write_as(dtype)
                );
            }
            for (key, value) in &batch.model_specific {
                assert_eq!(
                    format!("{:?}", joined.model_specific[key]),
                    format!("{value:?}")
                );
            }
            assert_eq!(processor.image_input_elements(0, 112), None);
            let video = Glm53FlashProcessor::from_config_for(&config, Modality::Video).unwrap();
            assert!(!video.supports_per_image_preprocessing());
            assert!(!video.supports_bf16_batch_cache());
            assert_eq!(video.image_input_elements(112, 112), None);
            assert!(video
                .preprocess_wire(&refs, EncoderDtype::BFloat16)
                .is_none());
        }
    }

    /// Writes `batch` in one pass through `preprocess_wire` and in two
    /// through `preprocess` and `into_bytes_as`, in every float dtype, and
    /// holds the two to the same bytes and the same outputs around them.
    fn assert_the_one_pass_wire_is_the_written_bytes(
        processor: &Glm53FlashProcessor,
        batch: &[&DynamicImage],
        case: &str,
    ) {
        let two_pass = processor.preprocess(batch).unwrap();
        assert!(
            matches!(two_pass.encoder_input, EncoderInput::U8 { .. }),
            "{case}"
        );
        for dtype in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float16,
            EncoderDtype::Float32,
        ] {
            let one_pass = processor
                .preprocess_wire(batch, dtype)
                .expect("a float dtype is written in one pass")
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
                one_pass.encoder_input.pixel_norm(),
                two_pass.encoder_input.pixel_norm(),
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
            let expected = two_pass.encoder_input.clone().into_bytes_as(dtype).unwrap();
            assert!(!expected.is_empty(), "{case} {dtype}");
            let wire = one_pass.encoder_input.into_bytes_as(dtype).unwrap();
            assert!(
                wire == expected,
                "{case} {dtype}: the one-pass wire differs from the two-pass bytes"
            );
        }
    }

    /// An image of `width` x `height` with an alpha channel of every level.
    fn translucent(width: u32, height: u32, seed: u32) -> DynamicImage {
        let bytes = lcg_bytes((width * height * 4) as usize, seed);
        DynamicImage::ImageRgba8(image::RgbaImage::from_raw(width, height, bytes).unwrap())
    }

    /// The one-pass wire against `preprocess` written out, byte for byte, in
    /// `bfloat16` (the vector formula where the core has it), `float16` (the
    /// tables) and `float32`: odd sizes whose canvas runs past the content
    /// on one side or both, sizes the budget raises and lowers, a size whose
    /// wire the pool may write in bands (whether it did depends on the threads
    /// it has free; the band split itself is held by
    /// `a_wire_written_in_bands_is_the_wire_written_whole`), a gray and a
    /// translucent image, a translucent PNG decoded under each transparency policy, a
    /// batch of several sizes with a repeat, and configs with the resize
    /// off, a temporal patch of three, an expand factor, another patch size,
    /// their own mean and std, and no normalization or rescale.
    #[test]
    fn the_one_pass_wire_is_the_two_pass_bytes_in_every_float_dtype() {
        use crate::{test_support::lcg_rgb_image, types::TransparencyPolicy};

        let default = Glm53FlashProcessor::new();
        let odd = lcg_rgb_image(173, 149, 1);
        let wide = lcg_rgb_image(1001, 77, 2);
        let tall = lcg_rgb_image(57, 333, 3);
        let tiny = lcg_rgb_image(20, 30, 4);
        let aligned = lcg_rgb_image(224, 168, 5);
        let large = lcg_rgb_image(1003, 701, 6);
        let gray = DynamicImage::ImageLuma8(
            image::GrayImage::from_raw(99, 101, lcg_bytes(99 * 101, 7)).unwrap(),
        );
        let alpha = translucent(121, 90, 8);
        for (case, batch) in [
            ("173x149", vec![&odd]),
            ("1001x77", vec![&wide]),
            ("57x333", vec![&tall]),
            ("20x30 raised", vec![&tiny]),
            ("224x168", vec![&aligned]),
            ("1003x701", vec![&large]),
            ("gray 99x101", vec![&gray]),
            ("rgba 121x90", vec![&alpha]),
            ("a batch of sizes", vec![&odd, &aligned, &wide, &odd]),
        ] {
            assert_the_one_pass_wire_is_the_written_bytes(&default, &batch, case);
        }

        let mut png = Vec::new();
        translucent(75, 61, 9)
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        for policy in [
            TransparencyPolicy::KeepAlpha,
            TransparencyPolicy::CompositeOverWhite,
            TransparencyPolicy::DropAlpha,
        ] {
            let decoded = crate::media::decode_image_bytes(&png, None, policy).unwrap();
            assert_the_one_pass_wire_is_the_written_bytes(&default, &[&decoded], policy.as_str());
        }

        let lowered = Glm53FlashProcessor::from_config_for(&config(64), Modality::Image).unwrap();
        assert_the_one_pass_wire_is_the_written_bytes(&lowered, &[&large, &odd], "lowered");
        let with = |json: &str| {
            Glm53FlashProcessor::from_config_for(
                &PreProcessorConfig::from_json(json).unwrap(),
                Modality::Image,
            )
            .unwrap()
        };
        let kept = lcg_rgb_image(112, 56, 10);
        for (case, processor, batch) in [
            (
                "resize off, temporal patch 3, own mean and std",
                with(
                    r#"{"do_resize":false,"temporal_patch_size":3,"image_mean":[0.1,0.2,0.3],"image_std":[0.2,0.4,0.8]}"#,
                ),
                vec![&kept, &aligned],
            ),
            (
                "expand factor 2, no normalization",
                with(r#"{"patch_expand_factor":2,"do_normalize":false}"#),
                vec![&odd, &tiny],
            ),
            ("patch 16", with(r#"{"patch_size":16}"#), vec![&odd, &wide]),
            (
                "no rescale or normalization",
                with(r#"{"do_rescale":false,"do_normalize":false}"#),
                vec![&tall],
            ),
        ] {
            assert_the_one_pass_wire_is_the_written_bytes(&processor, &batch, case);
        }
    }

    /// The one-pass wire refuses, with `preprocess`'s own error and in every
    /// float dtype, a canvas off the factor with the resize off, an aspect
    /// past 200:1 under a filter that does not serve it, a plan past the
    /// image decoder's allocation limit, a batch holding an image with no
    /// pixels, and an empty batch; the `uint8` wire and a video processor
    /// take no one-pass wire.
    #[test]
    fn the_one_pass_wire_refuses_a_plan_as_preprocess_does() {
        let mut no_resize = config(MAX_IMAGE_TOKENS);
        no_resize.do_resize = Some(false);
        let no_resize = Glm53FlashProcessor::from_config_for(&no_resize, Modality::Image).unwrap();
        let mut bilinear = config(MAX_IMAGE_TOKENS);
        bilinear.resampling = Some(2);
        let bilinear = Glm53FlashProcessor::from_config_for(&bilinear, Modality::Image).unwrap();
        let past_the_limit = Glm53FlashProcessor::from_config_for(
            &PreProcessorConfig::from_json(
                r#"{"min_image_tokens":1000000,"max_image_tokens":2000000}"#,
            )
            .unwrap(),
            Modality::Image,
        )
        .unwrap();
        let default = Glm53FlashProcessor::new();
        let rgb = |width, height| {
            DynamicImage::ImageRgb8(RgbImage::from_pixel(width, height, Rgb([1, 2, 3])))
        };
        let (unaligned, thin, ordinary, empty) =
            (rgb(30, 30), rgb(250, 1), rgb(640, 480), rgb(0, 0));
        for (case, processor, batch) in [
            ("off the factor", &no_resize, vec![&unaligned]),
            ("past 200:1", &bilinear, vec![&thin]),
            ("past the decoder limit", &past_the_limit, vec![&ordinary]),
            ("no pixels", &default, vec![&ordinary, &empty]),
            ("no images", &default, vec![]),
        ] {
            let error = processor.preprocess(&batch).unwrap_err().to_string();
            for dtype in [
                EncoderDtype::BFloat16,
                EncoderDtype::Float16,
                EncoderDtype::Float32,
            ] {
                let one_pass = processor
                    .preprocess_wire(&batch, dtype)
                    .expect("a float dtype is written in one pass");
                assert_eq!(one_pass.unwrap_err().to_string(), error, "{case} {dtype}");
            }
        }
        assert!(no_resize
            .preprocess_wire(&[&ordinary], EncoderDtype::Uint8)
            .is_none());
        let video = Glm53FlashProcessor::from_config_for(&video_config(), Modality::Video).unwrap();
        assert!(video
            .preprocess_wire(&[&ordinary], EncoderDtype::Float32)
            .is_none());
    }

    /// An image's wire written in bands of whole merged blocks, as many as the
    /// pool may take and more than the image has blocks, is the wire written
    /// whole, which holds the two-pass bytes.
    #[test]
    fn a_wire_written_in_bands_is_the_wire_written_whole() {
        let processor = Glm53FlashProcessor::new();
        let image = crate::test_support::lcg_rgb_image(173, 149, 11);
        let (params, geometry) = processor.image_geometry(173, 149).unwrap();
        let rgb = prepare(&image, geometry, processor.pixels.filter, true).unwrap();
        let (grid_h, grid_w) = params.patch_grid(geometry);
        let blocks = grid_h / params.merge * (grid_w / params.merge);
        let two_pass = processor.preprocess(&[&image]).unwrap().encoder_input;
        for dtype in [EncoderDtype::BFloat16, EncoderDtype::Float16] {
            let expected = two_pass.clone().into_bytes_as(dtype).unwrap();
            let writer = WireWriter::new(&processor.pixels.norm, dtype).unwrap();
            for tasks in [1, 2, 3, 8, blocks + 1] {
                TOOK_SHORT_HALF_TABLE.set(0);
                let mut wire = vec![0xA5; expected.len()];
                write_image_wire_in_bands(&rgb, geometry, params, &writer, &mut wire, tasks)
                    .unwrap();
                assert!(wire == expected, "{dtype} {tasks} bands");
                if dtype == EncoderDtype::Float16 {
                    assert_eq!(TOOK_SHORT_HALF_TABLE.get(), 1, "f16 {tasks} bands");
                }
            }
        }
        // Formula-less bfloat16 norm exercises the same short half-table
        // band split for every `tasks` value (including `tasks > 1`).
        let no_formula_cfg = PreProcessorConfig::from_json(
            r#"{"do_rescale":false,"image_mean":[-256.0,-256.0,-256.0],"image_std":[1.0,1.0,1.0]}"#,
        )
        .unwrap();
        let no_formula =
            Glm53FlashProcessor::from_config_for(&no_formula_cfg, Modality::Image).unwrap();
        let (nf_params, nf_geometry) = no_formula.image_geometry(173, 149).unwrap();
        let nf_rgb = prepare(&image, nf_geometry, no_formula.pixels.filter, true).unwrap();
        let (nf_gh, nf_gw) = nf_params.patch_grid(nf_geometry);
        let nf_blocks = nf_gh / nf_params.merge * (nf_gw / nf_params.merge);
        let nf_expected = no_formula
            .preprocess(&[&image])
            .unwrap()
            .encoder_input
            .into_bytes_as(EncoderDtype::BFloat16)
            .unwrap();
        let nf_writer = WireWriter::new(&no_formula.pixels.norm, EncoderDtype::BFloat16).unwrap();
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        assert!(matches!(nf_writer, WireWriter::Half { formula: None, .. }));
        for tasks in [1, 2, 3, 8, nf_blocks + 1] {
            TOOK_SHORT_HALF_TABLE.set(0);
            let mut wire = vec![0xA5; nf_expected.len()];
            write_image_wire_in_bands(
                &nf_rgb,
                nf_geometry,
                nf_params,
                &nf_writer,
                &mut wire,
                tasks,
            )
            .unwrap();
            assert!(wire == nf_expected, "formula-less bf16 {tasks} bands");
            assert_eq!(
                TOOK_SHORT_HALF_TABLE.get(),
                1,
                "formula-less bf16 {tasks} bands"
            );
        }
    }

    /// A config with a large patch (512, so each band's planes are 768 KiB),
    /// the resize off and merge and temporal sizes of one writes the
    /// two-pass bytes in every float dtype, through the whole one-pass path
    /// and through one band, two and four bands of the band writer.
    #[test]
    fn a_large_patch_writes_the_two_pass_bytes_in_any_band_count() {
        let config = PreProcessorConfig::from_json(
            r#"{"do_resize":false,"patch_size":512,"merge_size":1,"temporal_patch_size":1,
            "patch_expand_factor":1,"min_pixels":1,"max_pixels":4194304}"#,
        )
        .unwrap();
        let processor = Glm53FlashProcessor::from_config_for(&config, Modality::Image).unwrap();
        let image = crate::test_support::lcg_rgb_image(1024, 1024, 5);
        assert_the_one_pass_wire_is_the_written_bytes(&processor, &[&image], "patch 512");
        let (params, geometry) = processor.image_geometry(1024, 1024).unwrap();
        let rgb = prepare(&image, geometry, processor.pixels.filter, false).unwrap();
        let two_pass = processor.preprocess(&[&image]).unwrap().encoder_input;
        for dtype in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float16,
            EncoderDtype::Float32,
        ] {
            let expected = two_pass.clone().into_bytes_as(dtype).unwrap();
            let writer = WireWriter::new(&processor.pixels.norm, dtype).unwrap();
            for tasks in [1, 2, 4] {
                let mut wire = vec![0xA5; expected.len()];
                write_image_wire_in_bands(&rgb, geometry, params, &writer, &mut wire, tasks)
                    .unwrap();
                assert!(wire == expected, "{dtype} {tasks} bands");
            }
        }
    }

    /// Every patch side from 1 to 20 writes the two-pass bytes, and one
    /// image's whole sub-patches go to `split_rows_short` at sides 8 to 15
    /// and to `split_rows` at every other side: through `preprocess_wire`,
    /// the entry a request takes, and through the band writer alone. Both
    /// counts are of the calling thread's own counters over work that runs
    /// on that thread (`on_caller`, and one task), so no other test's splits
    /// reach them. The bands of the pool run the same writer, its split a
    /// type parameter fixed for the whole image, and write the bytes of one
    /// task in 2, 4 and 8 bands, the last band of each a short one. (Which
    /// split runs is the choice on every target; only on x86-64 with AVX2
    /// does the short one run in place.)
    #[test]
    fn an_image_takes_the_split_its_patch_side_chooses() {
        use crate::vision::rgb_runs::split_counts;
        let kernels = cfg!(all(target_arch = "x86_64", not(target_feature = "avx2")))
            && RgbSplitter::detect().is_vector();
        for patch in 0..=20 {
            assert_eq!(
                splits_short_rows(patch),
                (8..16).contains(&patch),
                "patch {patch}"
            );
        }
        for patch in 1..=20 {
            let config = PreProcessorConfig::from_json(&format!(
                r#"{{"do_resize":false,"patch_size":{patch},"merge_size":2,"temporal_patch_size":2,
                "patch_expand_factor":1,"min_pixels":1,"max_pixels":4194304}}"#
            ))
            .unwrap();
            let processor = Glm53FlashProcessor::from_config_for(&config, Modality::Image).unwrap();
            // Ten by six sub-patches: fifteen merged blocks, which 2, 4 and 8
            // tasks write in that many bands.
            let (width, height) = (10 * patch as u32, 6 * patch as u32);
            let image = crate::test_support::lcg_rgb_image(width, height, patch as u32);
            let label = format!("patch {patch}");
            // Every sub-patch lies whole in the content.
            let whole = (width as usize / patch) * (height as usize / patch);
            let expected = if (8..16).contains(&patch) {
                (whole, 0)
            } else {
                (0, whole)
            };
            let before = split_counts();
            execution::on_caller(|| {
                assert_the_one_pass_wire_is_the_written_bytes(&processor, &[&image], &label);
            });
            let after = split_counts();
            // One image through `preprocess_wire` once a float dtype; the
            // two-pass `preprocess` splits a row at a time and counts in
            // neither.
            assert_eq!(
                (after.short - before.short, after.whole - before.whole),
                (3 * expected.0, 3 * expected.1),
                "{label}: (short, whole) splits through preprocess_wire"
            );
            let (params, geometry) = processor.image_geometry(width, height).unwrap();
            assert_eq!(
                geometry.content,
                (height as usize, width as usize),
                "{label}"
            );
            let (grid_h, grid_w) = params.patch_grid(geometry);
            assert_eq!(grid_h * grid_w, whole, "{label}: sub-patches");
            let rgb = prepare(&image, geometry, processor.pixels.filter, false).unwrap();
            let len = 2 * canvas_elements(params, geometry).unwrap();
            for dtype in [EncoderDtype::BFloat16, EncoderDtype::Float16] {
                let writer = WireWriter::new(&processor.pixels.norm, dtype).unwrap();
                let mut one_task = vec![0xA5; len];
                let before = split_counts();
                write_image_wire_in_bands(&rgb, geometry, params, &writer, &mut one_task, 1)
                    .unwrap();
                let after = split_counts();
                assert_eq!(
                    (after.short - before.short, after.whole - before.whole),
                    expected,
                    "{label} {dtype}: (short, whole) splits of the band writer"
                );
                if kernels && (8..16).contains(&patch) {
                    // At patch 14 the 140x84 content leaves only the bottom-right
                    // sub-patch's final row with fewer than 48 bytes (2 steps);
                    // slicing at each sub-patch's last pixel would take 120 steps.
                    let expected_steps = if patch == 14 {
                        2
                    } else {
                        whole * patch * if patch > 8 { 2 } else { 1 }
                    };
                    assert_eq!(
                        after.eight_steps - before.eight_steps,
                        expected_steps,
                        "{label} {dtype}: in-place eight-pixel steps of the band writer"
                    );
                }
                let mut wire = vec![0xA5; len];
                write_image_wire_in_bands_of::<false, _>(
                    &rgb, geometry, params, &writer, &mut wire, 1,
                )
                .unwrap();
                assert!(wire == one_task, "{label} {dtype}: the short split's bytes");
                let blocks = whole / 4;
                assert_eq!(blocks, 15, "{label}: merged blocks");
                for tasks in [2, 4, 8] {
                    let band_blocks = blocks.div_ceil(tasks);
                    assert_eq!(blocks.div_ceil(band_blocks), tasks, "{label}: bands");
                    assert_ne!(blocks % band_blocks, 0, "{label}: a short last band");
                    wire.fill(0xA5);
                    write_image_wire_in_bands(&rgb, geometry, params, &writer, &mut wire, tasks)
                        .unwrap();
                    assert!(wire == one_task, "{label} {dtype} {tasks} bands");
                }
            }
        }
    }

    /// A batch whose wire size overflows `usize`, in its sum or in its bytes,
    /// is refused rather than sized by a wrapped count.
    #[test]
    fn a_wire_size_that_overflows_is_refused() {
        assert_eq!(wire_len(&[3, 4], 2).unwrap(), 14);
        assert!(wire_len(&[usize::MAX / 2 + 1], 2).is_err());
        assert!(wire_len(&[usize::MAX, 1], 1).is_err());
    }

    fn config(max_tokens: usize) -> PreProcessorConfig {
        PreProcessorConfig::from_json(&format!(
            r#"{{"do_resize":true,"patch_size":14,"merge_size":2,"temporal_patch_size":2,
            "patch_expand_factor":1,"min_image_tokens":16,"max_image_tokens":{max_tokens}}}"#
        ))
        .unwrap()
    }

    fn grid(output: &PreprocessedEncoderInputs, key: &str) -> Vec<i64> {
        match output.model_specific.get(key).unwrap() {
            ModelSpecificValue::IntTensor { data, .. } => data.clone(),
            value => panic!("unexpected grid value: {value:?}"),
        }
    }

    /// The resize filter follows the resampling filter of the config (the
    /// `resample` key): 3, and a config without one, keep bicubic; another
    /// value takes its own filter.
    #[test]
    fn the_resize_filter_follows_the_resample_key() {
        let filter = |resample: Option<usize>| {
            let mut config = config(MAX_IMAGE_TOKENS);
            config.resampling = resample;
            let params = Params::from_config(&config, false).unwrap();
            Pixels::from_config(&config, params).unwrap().filter
        };

        assert_eq!(filter(Some(3)), FilterType::CatmullRom);
        assert_eq!(filter(None), FilterType::CatmullRom);
        assert_eq!(filter(Some(2)), FilterType::Triangle);
        assert_eq!(filter(Some(0)), FilterType::Nearest);
    }

    /// A processor is built for images or video; any other modality is
    /// refused when it is built rather than on every call.
    #[test]
    fn construction_refuses_a_modality_it_does_not_preprocess() {
        for modality in [Modality::Audio, Modality::ImageEmbeds] {
            assert!(
                Glm53FlashProcessor::from_config_for(&PreProcessorConfig::default(), modality)
                    .is_err(),
                "{modality}"
            );
        }
    }

    #[test]
    fn construction_reports_an_unusable_expand_factor() {
        // A present but unusable `patch_expand_factor` is the configuration
        // error the parameters report, not a count of zero.
        let mut config = PreProcessorConfig::default();
        config
            .extra
            .insert("patch_expand_factor".to_string(), serde_json::json!("x"));
        let constructed = Glm53FlashProcessor::from_config_for(&config, Modality::Image)
            .err()
            .unwrap()
            .to_string();
        assert_eq!(
            constructed,
            Params::from_config(&config, false)
                .err()
                .unwrap()
                .to_string()
        );
    }

    /// A patch row whose elements pass `usize` is refused when the processor
    /// is made, for image and video, rather than sized by a wrapped product
    /// in either path; its sides alone stay within `usize`.
    #[test]
    fn a_patch_row_that_overflows_is_refused_at_construction() {
        let config = PreProcessorConfig::from_json(&format!(
            r#"{{"do_resize":false,"patch_size":{},"merge_size":1,"temporal_patch_size":2,
            "min_pixels":1,"max_pixels":1}}"#,
            1usize << (usize::BITS / 2 - 1)
        ))
        .unwrap();
        for modality in [Modality::Image, Modality::Video] {
            let error = Glm53FlashProcessor::from_config_for(&config, modality)
                .err()
                .expect("a patch row past usize is refused");
            assert!(
                error.to_string().contains("GLM features overflow"),
                "{error}"
            );
        }
    }

    /// The video processor config this family's checkpoint ships, the keys
    /// the engine's own processor reads.
    fn video_config() -> PreProcessorConfig {
        PreProcessorConfig::from_json(
            r#"{"do_rescale":true,"video_processor_type":"Glm5NextVideoProcessor",
            "patch_expand_factor":1,"merge_size":2,"image_mean":[0.48145466,0.4578275,0.40821073],
            "image_std":[0.26862954,0.26130258,0.27577711],"temporal_patch_size":2,"patch_size":14,
            "min_image_tokens":16,"max_image_tokens":240000,"fps":2}"#,
        )
        .unwrap()
    }

    /// A video config keeps its checkpoint's token budget. An image config
    /// used for video keeps the video default, and explicit video token
    /// budgets take precedence.
    #[test]
    fn video_budget_respects_the_checkpoint_token_budget() {
        let ppt = 2 * 28 * 28;
        let params = Params::from_config(&video_config(), true).unwrap();
        assert_eq!(params.max_pixels, MAX_VIDEO_TOKENS * ppt);
        assert_eq!(params.min_pixels, 16 * ppt);
        assert_eq!(
            params.geometry(32, 2060, 3416).unwrap().target,
            (2072, 3416)
        );

        for (tokens, side) in [(14_400, 3360), (40_000, 5600)] {
            let mut config = video_config();
            config
                .extra
                .insert("max_image_tokens".into(), serde_json::json!(tokens));
            let params = Params::from_config(&config, true).unwrap();
            assert_eq!(params.max_pixels, tokens * ppt);
            assert_eq!(params.geometry(2, 5600, 5600).unwrap().target, (side, side));
        }

        let image_fallback = Params::from_config(&config(MAX_IMAGE_TOKENS), true).unwrap();
        assert_eq!(image_fallback.max_pixels, MAX_VIDEO_TOKENS * ppt);

        let mut explicit = video_config();
        explicit
            .extra
            .insert("max_video_tokens".into(), serde_json::json!(50_000));
        let explicit = Params::from_config(&explicit, true).unwrap();
        assert_eq!(explicit.max_pixels, 50_000 * ppt);
    }

    /// A clip's floor follows the checkpoint's video token key and leaves
    /// the ceiling alone; a floor above the ceiling is refused.
    #[test]
    fn video_floor_follows_the_checkpoint_video_token_key() {
        let ppt = 2 * 28 * 28;
        let mut explicit = video_config();
        explicit
            .extra
            .insert("min_video_tokens".into(), serde_json::json!(64));
        let params = Params::from_config(&explicit, true).unwrap();
        assert_eq!(params.min_pixels, 64 * ppt);
        assert_eq!(params.max_pixels, MAX_VIDEO_TOKENS * ppt);

        let above = serde_json::json!(MAX_VIDEO_TOKENS + 1);
        explicit.extra.insert("min_video_tokens".into(), above);
        assert!(Params::from_config(&explicit, true).is_err());
    }

    #[test]
    fn geometry_matches_reference_edge_cases() {
        let params = Params::from_config(&config(MAX_VIDEO_TOKENS), true).unwrap();
        let long_video = params.geometry(512, 2160, 3840).unwrap();
        assert_eq!(long_video.target, (644, 1120));
        assert_eq!(params.geometry(1, 1, 1).unwrap().target, (168, 168));

        let mut expanded = config(MAX_IMAGE_TOKENS);
        expanded
            .extra
            .insert("patch_expand_factor".into(), serde_json::json!(2));
        let expanded = Params::from_config(&expanded, false).unwrap();
        assert_eq!(
            expanded.geometry(expanded.temporal, 1, 1).unwrap().target,
            (224, 224)
        );
    }

    #[test]
    fn image_resize_preserves_content_padding() {
        let image = DynamicImage::ImageRgb8(RgbImage::from_pixel(400, 200, Rgb([255, 0, 0])));
        let output =
            Glm53FlashProcessor::from_config_for(&config(MAX_IMAGE_TOKENS), Modality::Image)
                .unwrap()
                .preprocess(&[&image])
                .unwrap();
        assert_eq!(grid(&output, "image_grid_thw"), vec![1, 16, 30]);
        let padding = (-PreProcessorConfig::CLIP_MEAN[0] / PreProcessorConfig::CLIP_STD[0]) as f32;
        assert!(output
            .encoder_input
            .as_f32()
            .iter()
            .any(|value| (*value - padding).abs() < 1e-5));
    }

    /// A batch's and a clip's patch buffer is the pool's: written out, it
    /// goes back to its class, and the next run writes the same bytes into it.
    #[test]
    fn a_batch_and_a_clip_write_their_patches_into_a_pooled_buffer() {
        use crate::buffer_pool::{self, BufferPool};

        static BATCH: BufferPool = BufferPool::new();
        static CLIP: BufferPool = BufferPool::new();
        let frame = DynamicImage::ImageRgb8(RgbImage::from_fn(400, 200, |x, y| {
            Rgb([x as u8, y as u8, (x ^ y) as u8])
        }));
        let frames = [frame.clone(), frame.clone()];
        let image =
            Glm53FlashProcessor::from_config_for(&config(MAX_IMAGE_TOKENS), Modality::Image)
                .unwrap();
        let video = Glm53FlashProcessor::from_config_for(&video_config(), Modality::Video).unwrap();
        let clip = VideoClipOptions::sampled_at(2.0);
        let bytes = |output: Result<PreprocessedEncoderInputs, TransformError>| {
            output
                .unwrap()
                .encoder_input
                .into_bytes_as(EncoderDtype::Uint8)
                .unwrap()
        };
        let reused = |pool: &'static BufferPool, run: &dyn Fn() -> Vec<u8>| {
            buffer_pool::with_pool(pool, || {
                let first = run();
                assert_eq!(
                    pool.held(),
                    buffer_pool::allocation_capacity(first.len()),
                    "the patch buffer went back to its class"
                );
                assert!(run() == first, "the bytes differ on the reused buffer");
            });
        };
        reused(&BATCH, &|| bytes(image.preprocess(&[&frame])));
        reused(&CLIP, &|| bytes(video.preprocess_video(&frames, &clip)));
    }

    #[test]
    fn borrowed_and_dynamic_video_paths_match_layout_and_timing() {
        let rgb = [[10, 20, 30], [40, 50, 60], [70, 80, 90]]
            .map(|color| RgbImage::from_pixel(80, 40, Rgb(color)));
        let dynamic = rgb
            .iter()
            .cloned()
            .map(DynamicImage::ImageRgb8)
            .collect::<Vec<_>>();
        let borrowed = rgb
            .iter()
            .map(|frame| RgbFrameRef {
                width: frame.width(),
                height: frame.height(),
                data: frame.as_raw(),
            })
            .collect::<Vec<_>>();
        let mut resize = config(MAX_VIDEO_TOKENS);
        resize.min_pixels = Some(1);
        resize.max_pixels = Some(4 * 28 * 56);
        let resize = Glm53FlashProcessor::from_config_for(&resize, Modality::Video).unwrap();
        let clip = VideoClipOptions::sampled_at(2.0);
        let dynamic = resize.preprocess_video(&dynamic, &clip).unwrap();
        let borrowed = resize.preprocess_video_rgb(&borrowed, &clip).unwrap();
        assert_eq!(dynamic.encoder_input, borrowed.encoder_input);
        assert_eq!(grid(&dynamic, "video_grid_thw"), vec![2, 2, 4]);
        // The entry's video layout slices the clip by `patches_per_image`, the
        // legacy map's one sizes key, so the video output carries that count
        // beside `patches_per_video`: the grid's product, the encoder rows the
        // assembler checks the item sizes against.
        assert_eq!(grid(&dynamic, "patches_per_image"), vec![2 * 2 * 4]);
        assert_eq!(
            grid(&dynamic, "patches_per_image"),
            grid(&dynamic, "patches_per_video")
        );
        assert!(matches!(
            dynamic.model_specific.get("video_second_per_grid"),
            Some(ModelSpecificValue::Tensor { data, .. }) if data == &[1.0]
        ));

        let frames = [
            DynamicImage::ImageRgb8(RgbImage::from_pixel(28, 28, Rgb([10, 20, 30]))),
            DynamicImage::ImageRgb8(RgbImage::from_pixel(28, 28, Rgb([40, 50, 60]))),
        ];
        let mut no_resize = config(MAX_VIDEO_TOKENS);
        no_resize.do_resize = Some(false);
        no_resize.do_normalize = Some(false);
        let output = Glm53FlashProcessor::from_config_for(&no_resize, Modality::Video)
            .unwrap()
            .preprocess_video(&frames, &clip)
            .unwrap();
        let flat = output.encoder_input.flat_f32().into_owned();
        let patch = &flat[..1176];
        for (offset, value) in [10.0, 40.0, 20.0, 50.0, 30.0, 60.0].into_iter().enumerate() {
            assert!((patch[offset * 196] - value / 255.0).abs() < 1e-6);
        }
    }

    /// `encode` writes what the plain per-byte gather over the padded canvas
    /// writes: the merged blocks in row-major order, each sub-patch channel
    /// by channel, each channel once per frame of the temporal patch, a frame
    /// past the clip's end repeating the last one, zero bytes where the
    /// canvas extends past the frame; and it appends to what the buffer holds.
    #[test]
    fn encode_writes_gradient_frames_as_the_per_byte_gather_does() {
        // A frame that is its own canvas, and one whose 196x168 canvas has a
        // patch column and a patch row it only partly covers and one of each
        // it does not reach.
        for (width, height, do_resize) in [(56_usize, 84_usize, false), (173, 149, true)] {
            let frames: Vec<Vec<u8>> = (0..4)
                .map(|seed| lcg_bytes(width * height * 3, seed))
                .collect();
            // Clips that end inside a temporal patch, by one frame and by two
            // and with two frames in it, and a single frame.
            for (temporal_patch, count) in [(2, 3), (3, 4), (3, 2), (2, 1)] {
                let mut config = config(MAX_VIDEO_TOKENS);
                config.do_resize = Some(do_resize);
                config.temporal_patch_size = Some(temporal_patch);
                let params = Params::from_config(&config, true).unwrap();
                let pixels = Pixels::from_config(&config, params).unwrap();
                let geometry = params
                    .input_geometry(do_resize, count, true, height, width)
                    .unwrap();
                assert_eq!(geometry.content, (height, width));
                let (canvas_h, canvas_w) = geometry.target;
                let clip: Vec<RgbFrameRef<'_>> = frames[..count]
                    .iter()
                    .map(|data| RgbFrameRef {
                        width: width as u32,
                        height: height as u32,
                        data,
                    })
                    .collect();
                let mut values = vec![0xAA];
                encode::<true, _>(&clip, count, params, &pixels, &mut values).unwrap();

                let (patch, merged) = (params.patch, params.merge * params.patch);
                let mut expected = vec![0xAA];
                for group in clip.chunks(params.temporal) {
                    for block_row in 0..canvas_h / merged {
                        for block_col in 0..canvas_w / merged {
                            for merge_h in 0..params.merge {
                                for merge_w in 0..params.merge {
                                    let top = block_row * merged + merge_h * patch;
                                    let left = block_col * merged + merge_w * patch;
                                    for channel in 0..3 {
                                        for temporal in 0..params.temporal {
                                            let frame = group[temporal.min(group.len() - 1)].data;
                                            for y in top..top + patch {
                                                for x in left..left + patch {
                                                    expected.push(if y < height && x < width {
                                                        frame[(y * width + x) * 3 + channel]
                                                    } else {
                                                        0
                                                    });
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                assert_eq!(
                    values, expected,
                    "{width}x{height}, temporal patch {temporal_patch}, {count} frames"
                );
            }
        }
    }

    #[test]
    fn rescale_flags_and_invalid_transforms_are_honored() {
        let image = DynamicImage::ImageRgb8(RgbImage::from_pixel(28, 28, Rgb([10, 20, 30])));
        let first = |config: &PreProcessorConfig| {
            Glm53FlashProcessor::from_config_for(config, Modality::Image)
                .and_then(|processor| processor.preprocess(&[&image]))
                .map(|output| output.encoder_input.as_f32()[[0, 0]])
        };
        let mut config = config(MAX_IMAGE_TOKENS);
        config.do_resize = Some(false);
        config.do_normalize = Some(false);
        assert!((first(&config).unwrap() - 10.0 / 255.0).abs() < 1e-6);
        config.do_rescale = Some(false);
        assert_eq!(first(&config).unwrap(), 10.0);
        config.do_rescale = Some(true);
        config.rescale_factor = Some(0.5);
        assert_eq!(first(&config).unwrap(), 5.0);

        config.do_normalize = Some(true);
        config.image_std = Some(vec![0.0, 1.0, 1.0]);
        assert!(first(&config).is_err());
        config.image_std = None;
        config.rescale_factor = Some(f64::NAN);
        assert!(first(&config).is_err());
    }

    /// The patches are the image's own bytes, so an engine that normalizes on
    /// device takes them unchanged; a float destination maps each byte the
    /// way transformers' processor does, `(byte - mean / rescale) / (std /
    /// rescale)` in f32.
    #[test]
    fn patches_are_pixel_bytes_normalized_with_the_references_rounding() {
        let image = DynamicImage::ImageRgb8(RgbImage::from_pixel(28, 28, Rgb([255, 128, 7])));
        let mut config = config(MAX_IMAGE_TOKENS);
        config.do_resize = Some(false);
        let processor = Glm53FlashProcessor::from_config_for(&config, Modality::Image).unwrap();
        assert!(processor.emits_pixel_bytes());
        let output = processor.preprocess(&[&image]).unwrap();
        let EncoderInput::U8 { patches, norm } = &output.encoder_input else {
            panic!("GLM patches should be pixel bytes");
        };
        let channel_block = TEMPORAL_PATCH_SIZE * PATCH_SIZE * PATCH_SIZE;
        assert_eq!(norm.channel_block, channel_block);
        assert_eq!(patches[[0, 0]], 255);
        assert_eq!(patches[[0, channel_block]], 128);
        assert_eq!(patches[[0, 2 * channel_block]], 7);
        let into_bytes = (1.0 / (1.0 / 255.0_f64)) as f32;
        let reference = |byte: f32, channel: usize| {
            (byte - PreProcessorConfig::CLIP_MEAN[channel] as f32 * into_bytes)
                / (PreProcessorConfig::CLIP_STD[channel] as f32 * into_bytes)
        };
        let floats = output.encoder_input.as_f32();
        assert_eq!(floats[[0, 0]].to_bits(), reference(255.0, 0).to_bits());
        assert_eq!(
            floats[[0, channel_block]].to_bits(),
            reference(128.0, 1).to_bits()
        );
        assert_eq!(
            floats[[0, 2 * channel_block]].to_bits(),
            reference(7.0, 2).to_bits()
        );
        // Every byte of every channel maps to the reference's f32, bit for
        // bit: the table a float destination reads is the whole contract.
        let table = norm.table_f32();
        for (channel, column) in table.iter().enumerate() {
            for (byte, value) in column.iter().enumerate() {
                assert_eq!(
                    value.to_bits(),
                    reference(byte as f32, channel).to_bits(),
                    "channel {channel} byte {byte}"
                );
            }
        }
    }

    #[test]
    fn a_picture_past_200_to_1_is_served_at_the_reference_grid() {
        // The reference resize holds no aspect check: a 1 x 250 and a
        // 250 x 1 picture are served, and its budget search leaves a
        // 1 x 250000 strip on one aligned patch.
        let params = Params::from_config(&config(MAX_IMAGE_TOKENS), false).unwrap();
        let target = |height, width| {
            params
                .geometry(params.temporal, height, width)
                .unwrap()
                .target
        };
        assert_eq!(target(250, 1), (1792, 28));
        assert_eq!(target(1, 250), (28, 1792));
        assert_eq!(target(1, 250_000), (params.factor, params.factor));
        assert_eq!(target(10, 1990), (28, 2016));
        let processor =
            Glm53FlashProcessor::from_config_for(&config(MAX_IMAGE_TOKENS), Modality::Image)
                .unwrap();
        assert_eq!(processor.calculate_num_tokens(1, 250).unwrap(), 64);
        assert_eq!(processor.calculate_num_tokens(250, 1).unwrap(), 64);
    }

    #[test]
    fn a_picture_past_200_to_1_is_held_to_the_decoders_allocation_limit() {
        // The limit every decoded image is reserved against.
        let limit = image::Limits::default().max_alloc.unwrap();
        assert_eq!(limit, 512 * 1024 * 1024);
        let params = Params::from_config(&config(MAX_IMAGE_TOKENS), false).unwrap();
        // The plan alone: no picture is decoded and no buffer is taken.
        let plan = |height, width| params.geometry(params.temporal, height, width);
        assert_eq!(
            plan(1, 1_000_000).unwrap().target,
            (params.factor, params.factor)
        );
        assert!(plan(1_000_000, 1).is_ok());
        for (height, width) in [(1, 4_000_000), (20_000_000, 1)] {
            let error = plan(height, width).unwrap_err().to_string();
            assert!(
                error.contains(&format!(
                    "GLM aspect ratio must be below 200:1, got {height}x{width}"
                )),
                "{error}"
            );
        }
        // The count refuses what the encode refuses.
        let processor =
            Glm53FlashProcessor::from_config_for(&config(MAX_IMAGE_TOKENS), Modality::Image)
                .unwrap();
        assert!(processor.calculate_num_tokens(4_000_000, 1).is_err());
        assert!(processor.calculate_num_tokens(1_000_000, 1).is_ok());
    }

    #[test]
    fn a_picture_past_200_to_1_is_refused_as_before_under_another_filter() {
        // Bilinear (`resample` 2): main's refusal stands, by the plan and by
        // the count; inside 200:1 the picture is served.
        let mut bilinear = config(MAX_IMAGE_TOKENS);
        bilinear.resampling = Some(2);
        let params = Params::from_config(&bilinear, false).unwrap();
        let error = params
            .geometry(params.temporal, 1, 250)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("GLM aspect ratio must be below 200:1, got 1x250"),
            "{error}"
        );
        assert!(params.geometry(params.temporal, 10, 1990).is_ok());
        let processor = Glm53FlashProcessor::from_config_for(&bilinear, Modality::Image).unwrap();
        assert!(processor.calculate_num_tokens(250, 1).is_err());
        assert!(processor.calculate_num_tokens(1990, 10).is_ok());
    }

    #[test]
    fn mistyped_extra_keys_error_instead_of_silently_defaulting() {
        // A wrongly-typed budget key must not silently become the default:
        // the resulting token geometry would desync gateway and engine.
        let mut bad = config(MAX_IMAGE_TOKENS);
        bad.extra
            .insert("max_image_tokens".into(), serde_json::json!("8000"));
        assert!(Params::from_config(&bad, false).is_err());

        // Integral JSON floats are accepted (float-happy toolchains).
        let mut float_expand = config(MAX_IMAGE_TOKENS);
        float_expand
            .extra
            .insert("patch_expand_factor".into(), serde_json::json!(2.0));
        let params = Params::from_config(&float_expand, false).unwrap();
        assert_eq!(params.factor, 14 * 2 * 2, "2.0 must read as expand=2");

        // A non-positive fps fails the video path loudly.
        let frames = [DynamicImage::ImageRgb8(RgbImage::from_pixel(
            56,
            56,
            Rgb([1, 2, 3]),
        ))];
        assert!(
            Glm53FlashProcessor::from_config_for(&config(MAX_VIDEO_TOKENS), Modality::Video)
                .unwrap()
                .preprocess_video(&frames, &VideoClipOptions::sampled_at(0.0))
                .is_err()
        );
    }

    #[test]
    fn video_budget_ignores_image_token_caps() {
        // With no dedicated video config the gateway falls back to the
        // image config; an image-scale max_image_tokens must not cap a
        // clip's volume. pixels_per_token = factor^2 * temporal.
        let ppt = 28 * 28 * 2;
        let capped = config(100);
        let image = Params::from_config(&capped, false).unwrap();
        assert_eq!(image.max_pixels, 100 * ppt);
        let video = Params::from_config(&capped, true).unwrap();
        assert_eq!(video.max_pixels, MAX_VIDEO_TOKENS * ppt);
    }

    #[test]
    fn video_frames_with_mismatched_dimensions_error() {
        let frames = [
            DynamicImage::ImageRgb8(RgbImage::from_pixel(56, 56, Rgb([1, 2, 3]))),
            DynamicImage::ImageRgb8(RgbImage::from_pixel(28, 56, Rgb([1, 2, 3]))),
        ];
        let err = Glm53FlashProcessor::from_config_for(&config(MAX_VIDEO_TOKENS), Modality::Video)
            .unwrap()
            .preprocess_video(&frames, &VideoClipOptions::sampled_at(2.0))
            .unwrap_err();
        assert!(err.to_string().contains("identical dimensions"), "{err}");
    }

    #[test]
    fn degenerate_budgets_and_unaligned_no_resize_error() {
        // max_pixels smaller than one aligned patch can fit nothing.
        let mut tiny = config(MAX_IMAGE_TOKENS);
        tiny.min_pixels = Some(1);
        tiny.max_pixels = Some(1);
        let params = Params::from_config(&tiny, false).unwrap();
        let err = params.geometry(1, 100, 100).unwrap_err();
        assert!(err.to_string().contains("aligned patch"), "{err}");
        // With resizing on, such a budget builds no processor.
        assert!(Glm53FlashProcessor::from_config_for(&tiny, Modality::Image)
            .is_err_and(|err| err.to_string().contains("aligned patch")));

        // do_resize=false hands the canvas alignment burden to the caller.
        let mut no_resize = config(MAX_IMAGE_TOKENS);
        no_resize.do_resize = Some(false);
        let unaligned = DynamicImage::ImageRgb8(RgbImage::from_pixel(30, 30, Rgb([1, 2, 3])));
        let no_resize = Glm53FlashProcessor::from_config_for(&no_resize, Modality::Image).unwrap();
        let err = no_resize.preprocess(&[&unaligned]).unwrap_err();
        assert!(err.to_string().contains("not aligned"), "{err}");
        // The size-only count takes the same source canvas as the encode.
        assert_eq!(no_resize.calculate_num_tokens(56, 56).unwrap(), 4);
        assert!(no_resize.calculate_num_tokens(30, 30).is_err());
    }

    #[test]
    fn multi_image_batches_accumulate_grids_and_patches() {
        let images = [
            DynamicImage::ImageRgb8(RgbImage::from_pixel(56, 56, Rgb([10, 20, 30]))),
            DynamicImage::ImageRgb8(RgbImage::from_pixel(112, 56, Rgb([40, 50, 60]))),
        ];
        let output =
            Glm53FlashProcessor::from_config_for(&config(MAX_IMAGE_TOKENS), Modality::Image)
                .unwrap()
                .preprocess(&images.iter().collect::<Vec<_>>())
                .unwrap();
        let grids = grid(&output, "image_grid_thw");
        assert_eq!(grids.len(), 6, "one [t,h,w] row per image");
        let rows: usize = grids
            .chunks(3)
            .map(|row| (row[0] * row[1] * row[2]) as usize)
            .sum();
        assert_eq!(
            output.encoder_input.shape()[0],
            rows,
            "patch rows must equal the summed grid volumes"
        );
    }

    /// A bicubic resize takes the reference's kernel, torchvision's
    /// antialiased bicubic on the bytes, which its CPU path runs natively on
    /// `u8`. Pillow's bicubic agrees with it at ordinary ratios and parts by
    /// one or two 8-bit levels at the scale extremes, so the pins are two extreme
    /// upscales: the digest of the reference's bytes (torchvision 0.28.0 on
    /// the seeded input) and the positions where Pillow's bytes differ.
    #[test]
    fn prepare_resizes_with_the_reference_kernel_at_extreme_ratios() {
        use sha2::{Digest, Sha256};

        struct Case {
            width: u32,
            height: u32,
            seed: u32,
            // SHA-256 of the reference's 28x28 bytes.
            digest: &'static str,
            // (index, Pillow's byte, the reference's byte) where the two kernels part.
            differing: &'static [(usize, u8, u8)],
        }

        let cases = [
            Case {
                width: 2,
                height: 2,
                seed: 11,
                digest: "58b97a38d107b21c7635038b616e5fd0593204b93b82bdca5ddf413f20c7866d",
                differing: &[
                    (597, 132, 133),
                    (600, 132, 133),
                    (626, 123, 122),
                    (653, 152, 153),
                    (660, 172, 171),
                    (902, 163, 164),
                    (1040, 97, 98),
                    (1292, 85, 84),
                    (1490, 205, 204),
                    (1689, 253, 252),
                    (1692, 253, 252),
                    (1718, 98, 99),
                    (1745, 225, 224),
                    (1752, 3, 4),
                ],
            },
            Case {
                width: 7,
                height: 5,
                seed: 13,
                digest: "aaf8d4df4d527fe8ad579d91011a959e53427463ffcdf8331683256ac2838e7b",
                differing: &[
                    (662, 205, 206),
                    (1157, 155, 154),
                    (1260, 24, 25),
                    (1315, 33, 34),
                    (1702, 89, 90),
                ],
            },
        ];
        for case in cases {
            let Case {
                width,
                height,
                seed,
                digest,
                differing,
            } = case;
            let data = lcg_bytes((width * height * 3) as usize, seed);
            let image = DynamicImage::ImageRgb8(RgbImage::from_raw(width, height, data).unwrap());
            // Content and target both 28x28: the resized bytes are the whole canvas.
            let geometry = Geometry {
                target: (28, 28),
                content: (28, 28),
            };
            let bytes = prepare(&image, geometry, FilterType::CatmullRom, true).unwrap();
            assert_eq!(bytes.len(), 28 * 28 * 3);
            for &(index, pillow, reference) in differing {
                assert_eq!(
                    bytes[index], reference,
                    "{width}x{height} -> 28x28 byte {index} (Pillow gives {pillow})"
                );
            }
            assert_eq!(
                hex(&Sha256::digest(bytes.as_ref())),
                digest,
                "{width}x{height} -> 28x28"
            );
        }
    }

    #[test]
    fn a_pixel_budget_past_the_image_decoders_allocation_limit_is_refused_on_the_plan() {
        // A pixel floor this large plans an ordinary image far past the limit
        // the image decoder admits for one decoded image; the plan alone is
        // read, no buffer is built.
        let config = PreProcessorConfig::from_json(
            r#"{"min_image_tokens":1000000,"max_image_tokens":2000000}"#,
        )
        .unwrap();
        let processor = Glm53FlashProcessor::from_config_for(&config, Modality::Image).unwrap();
        assert!(processor.calculate_num_tokens(640, 480).is_err());
        // A config that plans within the limit reads as before.
        let within = Glm53FlashProcessor::new();
        assert!(within.calculate_num_tokens(640, 480).is_ok());
    }

    #[test]
    fn an_image_canvas_is_counted_over_its_whole_temporal_patch() {
        // With the resize off the canvas is the source: one layer of float
        // tensor of this canvas fits the limit the image decoder admits for
        // one decoded image, so a video frame of it plans; an image is laid
        // over the whole temporal patch of two and passes the limit. The
        // geometry alone is read, no buffer is built.
        let params = Params::from_config(&PreProcessorConfig::default(), false).unwrap();
        assert_eq!(params.temporal, 2);
        let limit = image::Limits::default().max_alloc.unwrap();
        assert!(5_600 * 5_600 * TENSOR_PIXEL_BYTES <= limit);
        assert!(5_600 * 5_600 * TENSOR_PIXEL_BYTES * 2 > limit);
        assert!(params
            .input_geometry(false, params.temporal, true, 5_600, 5_600)
            .is_ok());
        assert!(params
            .input_geometry(false, params.temporal, false, 5_600, 5_600)
            .is_err());
    }

    /// Pins the out-of-line short-row 16-bit table writer (`float16` and
    /// formula-less `bfloat16` on patch sides `8..16`) for exact parity against
    /// two-pass `preprocess` across `preprocess_wire` and direct
    /// `write_image_wire_in_bands` writes into exact-length dirty (`0xA5`)
    /// buffers (single and multi-band), partial-edge strips, and temporal
    /// counts `1..=3`, and verifies `bfloat16` (with formula), `float32`,
    /// `uint8`, and patch-16 stay off the table-only path.
    #[test]
    fn short_rows_half_table_wire_matches_float_path_across_dirty_buffers_and_edges() {
        for (resize, patch, temporal, w, h) in [
            (true, 14usize, 2usize, 1u32, 1u32),
            (true, 14, 2, 1, 45),
            (true, 14, 2, 45, 1),
            (true, 14, 2, 29, 27),
            (false, 14, 1, 56, 56),
            (false, 14, 2, 28, 28),
            (false, 14, 3, 56, 56),
            (false, 14, 2, 560, 560),
            (false, 16, 2, 64, 64),
        ] {
            let cfg = PreProcessorConfig::from_json(&format!(
                r#"{{"do_resize":{resize},"patch_size":{patch},"merge_size":2,"temporal_patch_size":{temporal},"patch_expand_factor":1,"min_pixels":1,"max_pixels":4194304}}"#
            ))
            .unwrap();
            let proc = Glm53FlashProcessor::from_config_for(&cfg, Modality::Image).unwrap();
            let img = crate::test_support::lcg_rgb_image(
                w,
                h,
                (patch * 97 + temporal * 13 + w as usize) as u32,
            );
            let ref_out = proc.preprocess(&[&img]).unwrap();
            let (params, geometry) = proc.image_geometry(w, h).unwrap();
            let rgb = prepare(&img, geometry, proc.pixels.filter, resize).unwrap();

            for dtype in [
                EncoderDtype::Float16,
                EncoderDtype::BFloat16,
                EncoderDtype::Float32,
                EncoderDtype::Uint8,
            ] {
                TOOK_SHORT_HALF_TABLE.set(0);
                let actual = proc.preprocess_wire(&[&img], dtype);
                let took = TOOK_SHORT_HALF_TABLE.get();
                match dtype {
                    EncoderDtype::Float16 => {
                        let has_formula = F16Formula::for_norm(&proc.pixels.norm).is_some();
                        assert_eq!(
                            took,
                            usize::from(!has_formula && splits_short_rows(patch)),
                            "patch={patch} {w}x{h} f16 has_formula={has_formula} took={took}"
                        );
                    }
                    EncoderDtype::Float32 | EncoderDtype::Uint8 => {
                        assert_eq!(
                            took, 0,
                            "patch={patch} {w}x{h} {dtype} must not take f16 table"
                        );
                    }
                    EncoderDtype::BFloat16 => {
                        // Read from the writer's own variant: `half_table_only`
                        // is the dispatch under test and must not supply its
                        // own expectation.
                        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
                        let has_formula = matches!(
                            WireWriter::new(&proc.pixels.norm, EncoderDtype::BFloat16),
                            Some(WireWriter::Half {
                                formula: Some(_),
                                ..
                            })
                        );
                        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                        let has_formula = false;
                        assert_eq!(
                            took,
                            usize::from(!has_formula && splits_short_rows(patch)),
                            "patch={patch} {w}x{h} bf16 has_formula={has_formula} took={took}"
                        );
                    }
                }
                if dtype == EncoderDtype::Uint8 {
                    assert!(actual.is_none(), "uint8 has no one-pass wire");
                    continue;
                }
                let wire_bytes = actual
                    .expect("float dtype writes one-pass wire")
                    .unwrap()
                    .encoder_input
                    .into_bytes_as(dtype)
                    .unwrap();
                let ref_bytes = ref_out.encoder_input.clone().into_bytes_as(dtype).unwrap();
                // `assert!` and not `assert_eq!`: a failure must not print two
                // multi-megabyte wires.
                assert!(
                    wire_bytes == ref_bytes,
                    "patch={patch} t={temporal} {w}x{h} {dtype}"
                );
                // Pass exact-length `0xA5` buffers directly so release builds
                // cannot mask unwritten edge or trailing strips with zero-fill.
                let writer = WireWriter::new(&proc.pixels.norm, dtype).unwrap();
                for tasks in [1usize, 2, 3] {
                    let mut dirty = vec![0xA5_u8; ref_bytes.len()];
                    write_image_wire_in_bands(&rgb, geometry, params, &writer, &mut dirty, tasks)
                        .unwrap();
                    assert!(
                        dirty == ref_bytes,
                        "dirty 0xA5 band write patch={patch} t={temporal} {w}x{h} {dtype} tasks={tasks}"
                    );
                }
            }
        }

        // A `bfloat16` norm whose table contains exact round-to-nearest-even
        // ties (`(1.0 - (-256.0)) / 1.0 = 257.0 = 0x4380_8000` rounds down to
        // `0x4380` in the table, whereas the half-up vector formulas produce
        // `0x4381`) defeats both `Affine` and `ThreeOp` on every target, so the
        // formula-less `bfloat16` arm of `half_table_only` is exercised on CI.
        for (patch, w, h) in [(14usize, 56u32, 56u32), (16, 64, 64)] {
            let cfg = PreProcessorConfig::from_json(&format!(
                r#"{{"do_resize":false,"do_rescale":false,"patch_size":{patch},"merge_size":2,"temporal_patch_size":2,"patch_expand_factor":1,"min_pixels":1,"max_pixels":4194304,"image_mean":[-256.0,-256.0,-256.0],"image_std":[1.0,1.0,1.0]}}"#
            ))
            .unwrap();
            let proc = Glm53FlashProcessor::from_config_for(&cfg, Modality::Image).unwrap();
            let writer = WireWriter::new(&proc.pixels.norm, EncoderDtype::BFloat16).unwrap();
            #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
            assert!(
                matches!(writer, WireWriter::Half { formula: None, .. }),
                "patch={patch}: norm must defeat the bfloat16 vector formula"
            );
            let img = crate::test_support::lcg_rgb_image(w, h, (patch * 131 + 7) as u32);
            let ref_bytes = proc
                .preprocess(&[&img])
                .unwrap()
                .encoder_input
                .into_bytes_as(EncoderDtype::BFloat16)
                .unwrap();

            TOOK_SHORT_HALF_TABLE.set(0);
            let wire_bytes = proc
                .preprocess_wire(&[&img], EncoderDtype::BFloat16)
                .expect("bfloat16 writes one-pass wire")
                .unwrap()
                .encoder_input
                .into_bytes_as(EncoderDtype::BFloat16)
                .unwrap();
            let took = TOOK_SHORT_HALF_TABLE.get();
            assert_eq!(
                took,
                usize::from(splits_short_rows(patch)),
                "patch={patch} {w}x{h} formula-less bf16 took={took}"
            );
            assert!(
                wire_bytes == ref_bytes,
                "patch={patch} {w}x{h} formula-less bf16 bytes differ"
            );
            let (params, geometry) = proc.image_geometry(w, h).unwrap();
            let rgb = prepare(&img, geometry, proc.pixels.filter, false).unwrap();
            for tasks in [1usize, 2, 3] {
                TOOK_SHORT_HALF_TABLE.set(0);
                let mut dirty = vec![0xA5_u8; ref_bytes.len()];
                write_image_wire_in_bands(&rgb, geometry, params, &writer, &mut dirty, tasks)
                    .unwrap();
                assert_eq!(
                    TOOK_SHORT_HALF_TABLE.get(),
                    usize::from(splits_short_rows(patch)),
                    "patch={patch} formula-less bf16 tasks={tasks}"
                );
                assert!(
                    dirty == ref_bytes,
                    "dirty 0xA5 patch={patch} {w}x{h} formula-less bf16 tasks={tasks}"
                );
            }
        }
    }

    #[test]
    fn an_image_is_counted_and_sized_over_its_whole_temporal_patch() {
        // The token count and the element count of an image read the canvas
        // as an image, not as a video frame: with the resize off, one of
        // 5600 by 5600 laid over the temporal patch of two passes the limit
        // the image decoder admits for one decoded image and both refuse it;
        // one of 560 by 560 reads as before. No buffer is built.
        let config = PreProcessorConfig::from_json(r#"{"do_resize":false}"#).unwrap();
        let processor = Glm53FlashProcessor::from_config_for(&config, Modality::Image).unwrap();
        assert!(processor.calculate_num_tokens(5_600, 5_600).is_err());
        assert!(processor.image_input_elements(5_600, 5_600).is_none());
        assert!(processor.calculate_num_tokens(560, 560).is_ok());
        assert!(processor.image_input_elements(560, 560).is_some());
    }

    /// Patch-14 temporal-2 bfloat16 twin wire matches the base band writer and
    /// two-pass float output into dirty (`0xA5`) buffers across boundary patch
    /// sizes (`13, 14, 15, 16`), temporal counts (`1, 2, 3`), partial-edge
    /// strips (`1x1`, `1x45`, `45x1`, `29x27`), multi-band tasks, all four wire
    /// dtypes, and zero-row / zero-column refusals.
    #[test]
    fn patch14_temporal2_bf16_twin_wire_matches_reference_across_dirty_buffers_and_boundaries() {
        for (patch, temporal) in [(13, 2), (14, 1), (14, 2), (14, 3), (15, 2), (16, 2)] {
            let cfg_direct = PreProcessorConfig::from_json(&format!(
                r#"{{"do_resize":false,"patch_size":{patch},"merge_size":2,"temporal_patch_size":{temporal},"patch_expand_factor":1,"min_pixels":1,"max_pixels":4194304}}"#
            ))
            .unwrap();
            let direct =
                Glm53FlashProcessor::from_config_for(&cfg_direct, Modality::Image).unwrap();
            let (w, h) = (4 * patch as u32, 4 * patch as u32);
            let image = crate::test_support::lcg_rgb_image(w, h, (patch * 13 + temporal) as u32);
            let label = format!("patch={patch} t={temporal} {w}x{h}");
            assert_the_one_pass_wire_is_the_written_bytes(&direct, &[&image], &label);
            let (params, geometry) = direct.image_geometry(w, h).unwrap();
            let (grid_h, grid_w) = params.patch_grid(geometry);
            let writer = WireWriter::new(&direct.pixels.norm, EncoderDtype::BFloat16).unwrap();
            let len = grid_h * grid_w * params.features() * writer.element_size();
            let rgb = image.as_rgb8().unwrap().as_raw();
            let mut baseline = vec![0x5Au8; len];
            write_image_wire_in_bands_of::<false, _>(
                rgb,
                geometry,
                params,
                &writer,
                &mut baseline,
                1,
            )
            .unwrap();
            for tasks in [1, 2, 4] {
                let mut dirty = vec![0xA5u8; len];
                write_image_wire_in_bands(rgb, geometry, params, &writer, &mut dirty, tasks)
                    .unwrap();
                assert_eq!(dirty, baseline, "dirty {label} tasks={tasks}");
            }
            let cfg_resize = PreProcessorConfig::from_json(&format!(
                r#"{{"do_resize":true,"patch_size":{patch},"merge_size":2,"temporal_patch_size":{temporal},"min_pixels":1,"max_pixels":4194304}}"#
            ))
            .unwrap();
            let resized =
                Glm53FlashProcessor::from_config_for(&cfg_resize, Modality::Image).unwrap();
            for (sw, sh) in [(1u32, 1u32), (1, 45), (45, 1), (29, 27)] {
                let strip = crate::test_support::lcg_rgb_image(sw, sh, sw * 31 + sh);
                let slabel = format!("resize patch={patch} t={temporal} {sw}x{sh}");
                assert_the_one_pass_wire_is_the_written_bytes(&resized, &[&strip], &slabel);
            }
        }
        let default_proc = Glm53FlashProcessor::new();
        for (w, h) in [(0u32, 0u32), (0, 28), (28, 0)] {
            let empty = DynamicImage::new_rgb8(w, h);
            assert!(default_proc.preprocess(&[&empty]).is_err());
            assert!(default_proc
                .preprocess_wire(&[&empty], EncoderDtype::BFloat16)
                .unwrap()
                .is_err());
        }
    }

    /// Pins [`WireWriter::BF16_AFFINE_TWIN_MAX_WIRE_BYTES`]: an image strictly
    /// under the bound (`1344x1036`, `16,708,608 B`) takes the fused twin road,
    /// while one strictly over it (`1568x896`, `16,859,136 B`) stays on the
    /// streaming base road; both write bit-identical bytes into dirty (`0xA5`)
    /// buffers.
    #[test]
    fn patch14_temporal2_bf16_twin_wire_respects_size_bound() {
        use crate::pixel_convert::twin14_probe;

        let cfg = PreProcessorConfig::from_json(
            r#"{"do_resize":false,"patch_size":14,"merge_size":2,"temporal_patch_size":2,"patch_expand_factor":1,"min_pixels":1,"max_pixels":16777216}"#,
        )
        .unwrap();
        let proc = Glm53FlashProcessor::from_config_for(&cfg, Modality::Image).unwrap();
        let writer = WireWriter::new(&proc.pixels.norm, EncoderDtype::BFloat16).unwrap();
        let has_twin = writer.has_bf16_affine_twin();
        assert_eq!(
            writer.uses_bf16_affine_twin(14, 2, WireWriter::BF16_AFFINE_TWIN_MAX_WIRE_BYTES),
            has_twin
        );
        assert!(!writer.uses_bf16_affine_twin(
            14,
            2,
            WireWriter::BF16_AFFINE_TWIN_MAX_WIRE_BYTES + 1
        ));

        for (w, h, expect_twin) in [(1344u32, 1036u32, has_twin), (1568u32, 896u32, false)] {
            let image = crate::test_support::lcg_rgb_image(w, h, w * 7 + h);
            let (params, geometry) = proc.image_geometry(w, h).unwrap();
            let (grid_h, grid_w) = params.patch_grid(geometry);
            let len = grid_h * grid_w * params.features() * writer.element_size();
            assert_eq!(
                len <= WireWriter::BF16_AFFINE_TWIN_MAX_WIRE_BYTES,
                w == 1344,
                "{w}x{h} wire={len}"
            );
            let rgb = image.as_rgb8().unwrap().as_raw();
            let mut baseline = vec![0x5Au8; len];
            write_image_wire_in_bands_of::<true, _>(
                rgb,
                geometry,
                params,
                &writer,
                &mut baseline,
                1,
            )
            .unwrap();
            let before = twin14_probe::count();
            let mut dirty = vec![0xA5u8; len];
            write_image_wire_in_bands(rgb, geometry, params, &writer, &mut dirty, 1).unwrap();
            let calls = twin14_probe::count() - before;
            let expected_calls = if expect_twin { grid_h * grid_w * 3 } else { 0 };
            assert_eq!(
                calls, expected_calls,
                "road mismatch for {w}x{h} (wire={len})"
            );
            assert_eq!(dirty, baseline, "bytes mismatch for {w}x{h}");
        }
    }

    /// Derives the largest `glm53_flash` picture at or under the literal
    /// 16 MiB bound (`1,783` merged `28x28` blocks = `28x49,924`,
    /// `16,774,464 B`) and the smallest over it (`1,784` blocks =
    /// `224x6,244`, `16,783,872 B`), pins the constant to `16 << 20`, and
    /// verifies the bound is applied per picture rather than per batch.
    #[test]
    fn patch14_temporal2_bf16_twin_wire_bound_to_block_and_per_image_batch() {
        use crate::pixel_convert::twin14_probe;

        const TWIN_MAX_WIRE_BYTES: usize = 16 << 20;
        const CHANNELS_PER_BLOCK: usize = 2 * 2 * 3;
        assert_eq!(
            WireWriter::BF16_AFFINE_TWIN_MAX_WIRE_BYTES,
            TWIN_MAX_WIRE_BYTES
        );

        let cfg = PreProcessorConfig::from_json(
            r#"{"do_resize":true,"patch_size":14,"merge_size":2,"temporal_patch_size":2,"patch_expand_factor":1,"min_image_tokens":16,"max_image_tokens":8000,"image_mean":[0.48145466,0.4578275,0.40821073],"image_std":[0.26862954,0.26130258,0.27577711]}"#,
        )
        .unwrap();
        let proc = Glm53FlashProcessor::from_config_for(&cfg, Modality::Image).unwrap();
        let params = proc.params_for(Modality::Image).unwrap();
        let writer = WireWriter::new(&proc.pixels.norm, EncoderDtype::BFloat16).unwrap();
        let has_twin = writer.has_bf16_affine_twin();
        assert_eq!(
            writer.uses_bf16_affine_twin(14, 2, TWIN_MAX_WIRE_BYTES),
            has_twin
        );
        assert!(!writer.uses_bf16_affine_twin(14, 2, TWIN_MAX_WIRE_BYTES + 1));

        let block_bytes = params.merge * params.merge * params.features() * writer.element_size();
        assert_eq!(block_bytes, 9_408);
        let max_blocks = TWIN_MAX_WIRE_BYTES / block_bytes;
        let most_square = |blocks: usize| -> (u32, u32) {
            let mut bw = (blocks as f64).sqrt() as usize;
            while !blocks.is_multiple_of(bw) {
                bw -= 1;
            }
            let bh = blocks / bw;
            ((bw * params.factor) as u32, (bh * params.factor) as u32)
        };
        let (under_w, under_h) = most_square(max_blocks);
        let (over_w, over_h) = most_square(max_blocks + 1);
        assert_eq!((under_w, under_h), (28, 49_924));
        assert_eq!((over_w, over_h), (224, 6_244));

        let under_img = crate::test_support::lcg_rgb_image(under_w, under_h, 11);
        let over_img = crate::test_support::lcg_rgb_image(over_w, over_h, 23);
        for (label, img, expect_bytes, expect_twin) in [
            (
                "glm53_flash largest <= 16 MiB",
                &under_img,
                max_blocks * block_bytes,
                usize::from(has_twin) * max_blocks * CHANNELS_PER_BLOCK,
            ),
            (
                "glm53_flash smallest > 16 MiB",
                &over_img,
                (max_blocks + 1) * block_bytes,
                0,
            ),
        ] {
            let want = proc
                .preprocess(&[img])
                .unwrap()
                .encoder_input
                .write_as(EncoderDtype::BFloat16);
            assert_eq!(want.len(), expect_bytes, "{label}");
            let (calls, got) = execution::on_caller(|| {
                let before = twin14_probe::count();
                let wire = proc
                    .preprocess_wire(&[img], EncoderDtype::BFloat16)
                    .unwrap()
                    .unwrap();
                (
                    twin14_probe::count() - before,
                    wire.encoder_input.write_as(EncoderDtype::BFloat16),
                )
            });
            assert_eq!(calls, expect_twin, "road mismatch for {label}");
            assert_eq!(got, want, "bytes mismatch for {label}");
        }

        // Batch 1: two pictures each under 16 MiB (9,633,792 B) whose sum
        // exceeds 16 MiB (19,267,584 B) -> both take the twin road.
        let half_side = 32 * params.factor as u32;
        let half_bytes = 32 * 32 * block_bytes;
        assert!(half_bytes <= TWIN_MAX_WIRE_BYTES);
        assert!(2 * half_bytes > TWIN_MAX_WIRE_BYTES);
        let half_a = crate::test_support::lcg_rgb_image(half_side, half_side, 31);
        let half_b = crate::test_support::lcg_rgb_image(half_side, half_side, 47);
        let want_all_under = proc
            .preprocess(&[&half_a, &half_b])
            .unwrap()
            .encoder_input
            .write_as(EncoderDtype::BFloat16);
        assert_eq!(want_all_under.len(), 2 * half_bytes);
        let (calls_all_under, got_all_under) = execution::on_caller(|| {
            let before = twin14_probe::count();
            let wire = proc
                .preprocess_wire(&[&half_a, &half_b], EncoderDtype::BFloat16)
                .unwrap()
                .unwrap();
            (
                twin14_probe::count() - before,
                wire.encoder_input.write_as(EncoderDtype::BFloat16),
            )
        });
        assert_eq!(
            calls_all_under,
            2 * 32 * 32 * CHANNELS_PER_BLOCK * usize::from(has_twin),
            "batch of under-bound pictures must dispatch per picture, not by batch total"
        );
        assert_eq!(got_all_under, want_all_under);

        // Batch 2: one picture over 16 MiB and two small pictures under it ->
        // only the two under-bound pictures take the twin road.
        let small_a = crate::test_support::lcg_rgb_image(
            4 * params.factor as u32,
            4 * params.factor as u32,
            53,
        );
        let small_b = crate::test_support::lcg_rgb_image(
            5 * params.factor as u32,
            4 * params.factor as u32,
            59,
        );
        let mixed = [&small_a, &over_img, &small_b];
        let want_mixed = proc
            .preprocess(&mixed)
            .unwrap()
            .encoder_input
            .write_as(EncoderDtype::BFloat16);
        let (calls_mixed, got_mixed) = execution::on_caller(|| {
            let before = twin14_probe::count();
            let wire = proc
                .preprocess_wire(&mixed, EncoderDtype::BFloat16)
                .unwrap()
                .unwrap();
            (
                twin14_probe::count() - before,
                wire.encoder_input.write_as(EncoderDtype::BFloat16),
            )
        });
        assert_eq!(
            calls_mixed,
            (4 * 4 + 5 * 4) * CHANNELS_PER_BLOCK * usize::from(has_twin),
            "mixed batch must take twin road only for the two under-bound pictures"
        );
        assert_eq!(got_mixed, want_mixed);
    }

    /// Unfilled pooled video buffers reuse recycled storage on unresized and resized clips
    /// across 1, 2, 3, and 33 frames, leave no pattern byte, and clear on mid-clip errors.
    #[test]
    fn video_unfilled_buffer_leaves_no_pattern_byte_and_clears_on_error() {
        use crate::{
            buffer_pool::{self, BufferPool, SENTINEL},
            encoder_inputs::EncoderInputView,
        };

        static POOL: BufferPool = BufferPool::new();
        const PATTERN: u8 = 0x5A;
        let clip = VideoClipOptions::sampled_at(2.0);
        let proc =
            Glm53FlashProcessor::from_config_for(&PreProcessorConfig::default(), Modality::Video)
                .unwrap();
        let params = proc.params_for(Modality::Video).unwrap();

        let check_case = |p: &Glm53FlashProcessor,
                          w: usize,
                          h: usize,
                          nf: usize,
                          require_pooled: bool,
                          require_resized: bool| {
            let pp = p.params_for(Modality::Video).unwrap();
            // Keep source pixels distinct from both `PATTERN` and `SENTINEL`.
            let stride = w * h * 3;
            let raw: Vec<u8> = (0..stride + nf * 19)
                .map(|i| ((i * 37 + 11) % 64) as u8)
                .collect();
            let frames: Vec<RgbFrameRef<'_>> = (0..nf)
                .map(|k| RgbFrameRef {
                    width: w as u32,
                    height: h as u32,
                    data: &raw[k * 19..k * 19 + stride],
                })
                .collect();
            let geom = pp.input_geometry(true, nf, true, h, w).unwrap();
            if require_resized {
                assert_ne!(geom.content, (h, w), "{w}x{h} nf={nf} must resize");
                assert_ne!(geom.content, geom.target, "{w}x{h} nf={nf} must pad edges");
            }
            let (gh, gw) = pp.patch_grid(geom);
            let expected = nf.div_ceil(pp.temporal) * gh * gw * pp.features();
            let mut poisoned_ptr = std::ptr::null();
            if require_pooled || expected >= buffer_pool::SMALLEST {
                assert!(
                    expected >= buffer_pool::SMALLEST,
                    "{w}x{h} nf={nf} expected={expected} below pool minimum"
                );
                let cap = buffer_pool::allocation_capacity(expected);
                let poisoned = vec![PATTERN; cap];
                poisoned_ptr = poisoned.as_ptr();
                POOL.recycle(poisoned);
            }

            let out =
                buffer_pool::with_pool(&POOL, || p.preprocess_video_rgb(&frames, &clip).unwrap());
            let out_ptr = match out.encoder_input.view() {
                EncoderInputView::U8 { patches, .. } => patches.as_slice().unwrap().as_ptr(),
                _ => panic!("expected U8 encoder input"),
            };
            if !poisoned_ptr.is_null() {
                assert_eq!(
                    out_ptr, poisoned_ptr,
                    "pooled video take must reuse recycled poisoned buffer at {w}x{h} nf={nf}"
                );
            }
            let got = out.encoder_input.write_as(EncoderDtype::Uint8);
            assert_eq!(got.len(), expected, "{w}x{h} nf={nf}");
            assert!(
                !got.contains(&PATTERN) && !got.contains(&SENTINEL),
                "unwritten pattern/sentinel byte leaked at {w}x{h} nf={nf}"
            );
            // Compare against an independent zero-initialized non-video reference encode.
            let mut ref_vals = vec![0u8; 1];
            encode::<false, _>(&frames, nf, pp, &p.pixels, &mut ref_vals).unwrap();
            assert_eq!(got, &ref_vals[1..], "byte mismatch at {w}x{h} nf={nf}");
        };

        for nf in [1usize, 2, 3, 33] {
            check_case(&proc, 255, 197, nf, true, false);
            check_case(&proc, 33, 31, nf, nf == 33, false);
        }

        // Budget-forced downscale through ClipResize into a pooled class with edge padding.
        let resized_cfg =
            PreProcessorConfig::from_json(r#"{"do_resize":true,"max_video_tokens":200}"#).unwrap();
        let resized_proc =
            Glm53FlashProcessor::from_config_for(&resized_cfg, Modality::Video).unwrap();
        for nf in [2usize, 3] {
            check_case(&resized_proc, 641, 473, nf, true, true);
        }

        // A mid-clip error after frame group 0 clears the unfilled buffer before returning Err.
        let good = vec![17u8; 28 * 28 * 3];
        let bad = vec![17u8; 28 * 28 * 3 - 3];
        let frames = [
            RgbFrameRef {
                width: 28,
                height: 28,
                data: &good,
            },
            RgbFrameRef {
                width: 28,
                height: 28,
                data: &good,
            },
            RgbFrameRef {
                width: 28,
                height: 28,
                data: &bad,
            },
        ];
        let mut values = Vec::new();
        let err = encode::<true, _>(&frames, 3, params, &proc.pixels, &mut values);
        assert!(err.is_err());
        assert!(values.is_empty(), "mid-clip error left stale bytes exposed");
    }

    /// Shared bicubic kernels decline mismatched source/target sizes and non-bicubic filters,
    /// and match one-off resizing across multi-size resized clips.
    #[test]
    fn video_shared_bicubic_declines_wrong_sizes_and_matches_reference() {
        assert!(ClipResize::new(4, (64, 64), (28, 28), true, FilterType::Triangle).is_none());
        assert!(ClipResize::new(4, (64, 64), (28, 28), false, FilterType::CatmullRom).is_none());
        let kernels = ClipResize::new(4, (64, 64), (28, 28), true, FilterType::CatmullRom);
        #[cfg(target_arch = "x86_64")]
        assert!(kernels.is_some());

        if let Some(kernels) = kernels {
            let mut shared = Some(kernels);
            let mut init = false;
            // Mismatched target size must fall back to one-off resize instead of reusing (28, 28).
            let img64 = crate::test_support::lcg_rgb_image(64, 64, 7);
            let geom_other_dst = Geometry {
                target: (56, 56),
                content: (56, 56),
            };
            let got_dst = prepare_shared(
                &img64,
                geom_other_dst,
                FilterType::CatmullRom,
                true,
                4,
                &mut init,
                &mut shared,
            )
            .unwrap();
            let want_dst = prepare(&img64, geom_other_dst, FilterType::CatmullRom, true).unwrap();
            assert_eq!(got_dst.len(), 56 * 56 * 3);
            assert_eq!(got_dst.as_ref(), want_dst.as_ref());

            // Mismatched source size must fall back instead of reusing (64, 64) kernels.
            let img56 = crate::test_support::lcg_rgb_image(56, 56, 13);
            let geom_dst28 = Geometry {
                target: (28, 28),
                content: (28, 28),
            };
            let got_src = prepare_shared(
                &img56,
                geom_dst28,
                FilterType::CatmullRom,
                true,
                4,
                &mut init,
                &mut shared,
            )
            .unwrap();
            let want_src = prepare(&img56, geom_dst28, FilterType::CatmullRom, true).unwrap();
            assert_eq!(got_src.as_ref(), want_src.as_ref());
        }

        // Two resized clips of different sizes and a bilinear resized clip match one-off encode.
        for (resampling, seed) in [(3u32, 19u32), (2u32, 29u32)] {
            let cfg = PreProcessorConfig::from_json(&format!(
                r#"{{"do_resize":true,"resampling":{resampling},"patch_size":14,"merge_size":2,
                "temporal_patch_size":2,"patch_expand_factor":1,"min_video_tokens":4,"max_video_tokens":8}}"#
            ))
            .unwrap();
            let proc = Glm53FlashProcessor::from_config_for(&cfg, Modality::Video).unwrap();
            let params = proc.params_for(Modality::Video).unwrap();
            let clip = VideoClipOptions::sampled_at(2.0);
            for (w, h) in [(120u32, 80u32), (96u32, 64u32)] {
                let imgs: Vec<DynamicImage> = (0..4)
                    .map(|k| crate::test_support::lcg_rgb_image(w, h, seed + k))
                    .collect();
                let got = proc
                    .preprocess_video(&imgs, &clip)
                    .unwrap()
                    .encoder_input
                    .write_as(EncoderDtype::Uint8);
                let mut want = vec![0u8; 1];
                encode::<false, _>(&imgs, imgs.len(), params, &proc.pixels, &mut want).unwrap();
                assert_eq!(got, &want[1..], "resampling={resampling} {w}x{h}");
            }
        }
    }

    /// Video full sub-patches take `split_rows_short` at patch 14 and `split_rows` at patch 16.
    #[test]
    fn video_full_subpatches_take_row_splitters() {
        use crate::vision::rgb_runs::split_counts;

        let clip = VideoClipOptions::sampled_at(2.0);
        for (patch, expect_short, expect_whole) in [(14usize, true, false), (16, false, true)] {
            let cfg = PreProcessorConfig::from_json(&format!(
                r#"{{"do_resize":false,"patch_size":{patch},"merge_size":2,
                "temporal_patch_size":2,"patch_expand_factor":1,"min_pixels":1,"max_pixels":4194304}}"#
            ))
            .unwrap();
            let proc = Glm53FlashProcessor::from_config_for(&cfg, Modality::Video).unwrap();
            let side = (4 * patch) as u32;
            let imgs = [
                crate::test_support::lcg_rgb_image(side, side, 3),
                crate::test_support::lcg_rgb_image(side, side, 5),
            ];
            let before = split_counts();
            let got = proc
                .preprocess_video(&imgs, &clip)
                .unwrap()
                .encoder_input
                .write_as(EncoderDtype::Uint8);
            let after = split_counts();
            assert_eq!(after.short > before.short, expect_short, "patch {patch}");
            assert_eq!(after.whole > before.whole, expect_whole, "patch {patch}");
            let mut want = vec![0u8; 1];
            let params = proc.params_for(Modality::Video).unwrap();
            encode::<false, _>(&imgs, 2, params, &proc.pixels, &mut want).unwrap();
            assert_eq!(got, &want[1..], "patch {patch} bytes");
        }
    }

    /// Pure kernel-share gate requires at least two uniform, valid-length frames.
    #[test]
    fn can_share_clip_kernels_requires_multiple_uniform_valid_frames() {
        let good = vec![7u8; 64 * 48 * 3];
        let short = vec![7u8; 64 * 48 * 3 - 3];
        let long = vec![7u8; 64 * 48 * 3 + 3];
        let other = vec![7u8; 32 * 48 * 3];
        let f_good = RgbFrameRef {
            width: 64,
            height: 48,
            data: &good,
        };
        let f_empty = RgbFrameRef {
            width: 64,
            height: 48,
            data: &[],
        };
        let f_short = RgbFrameRef {
            width: 64,
            height: 48,
            data: &short,
        };
        let f_long = RgbFrameRef {
            width: 64,
            height: 48,
            data: &long,
        };
        let f_ragged = RgbFrameRef {
            width: 32,
            height: 48,
            data: &other,
        };

        assert!(!can_share_clip_kernels::<RgbFrameRef<'_>>(&[]));
        assert!(!can_share_clip_kernels(&[f_good]));
        assert!(can_share_clip_kernels(&[f_good, f_good]));
        assert!(can_share_clip_kernels(&[f_good, f_good, f_good]));
        assert!(!can_share_clip_kernels(&[f_good, f_empty]));
        assert!(!can_share_clip_kernels(&[f_good, f_short]));
        assert!(!can_share_clip_kernels(&[f_good, f_long]));
        assert!(!can_share_clip_kernels(&[f_good, f_good, f_empty]));
        assert!(!can_share_clip_kernels(&[f_good, f_good, f_good, f_short]));
        assert!(!can_share_clip_kernels(&[f_good, f_ragged]));

        let img_a = crate::test_support::lcg_rgb_image(64, 48, 1);
        let img_b = crate::test_support::lcg_rgb_image(32, 48, 2);
        assert!(!can_share_clip_kernels(std::slice::from_ref(&img_a)));
        assert!(can_share_clip_kernels(&[img_a.clone(), img_a.clone()]));
        assert!(!can_share_clip_kernels(&[img_a, img_b]));
    }

    /// `RgbFrameRef::is_valid_rgb` and `checked_rgb_len` agree with `validate_rgb` on every shape.
    #[test]
    fn is_valid_rgb_agrees_with_validate_rgb_across_grid() {
        let scratch = vec![0u8; 64 * 48 * 3 + 3];
        for (width, height) in [
            (0_u32, 0_u32),
            (0, 64),
            (64, 0),
            (1, 1),
            (7, 5),
            (64, 48),
            (200_000, 200_000),
            (u32::MAX, 1),
            (u32::MAX, u32::MAX),
        ] {
            let (w, h) = (width as usize, height as usize);
            let expected = checked_rgb_len(w, h);
            assert_eq!(expected, rgb_len(w, h).ok(), "{width}x{height}");
            for actual in [
                0,
                1,
                3,
                expected.map_or(7, |n| n.saturating_sub(1)),
                expected.unwrap_or(12),
                expected.map_or(usize::MAX, |n| n.saturating_add(1)),
            ] {
                let want = validate_rgb(w, h, actual).is_ok();
                assert_eq!(
                    expected == Some(actual),
                    want,
                    "{width}x{height} actual={actual}"
                );
                if actual <= scratch.len() {
                    let frame = RgbFrameRef {
                        width,
                        height,
                        data: &scratch[..actual],
                    };
                    assert_eq!(
                        frame.is_valid_rgb(),
                        want,
                        "frame {width}x{height} len={actual}"
                    );
                }
            }
        }
        assert_eq!(checked_rgb_len(usize::MAX, 1), None);
        assert!(validate_rgb(usize::MAX, 1, 0).is_err());
    }
}
