//! GLM-5.3-Flash image and video preprocessing.

use std::borrow::Cow;

use image::{imageops::FilterType, DynamicImage, GenericImageView};
use ndarray::Array2;

use super::qwen_vl_base::pixel_norm;
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
use crate::pixel_convert::{F32Formula, VerifiedBf16Affine};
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
    /// Only under the bicubic filter is a picture past 200:1 served.
    bicubic: bool,
}

#[derive(Debug, Clone, Copy)]
struct Geometry {
    target: (usize, usize),
    content: (usize, usize),
}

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

/// A present-yet-unusable value is a config error, since a silent default would change the
/// alignment factor and the token geometry.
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
        // An image config used as a video fallback keeps the checkpoint video default: its
        // image-scale `max_image_tokens` must not silently become a clip's volume cap.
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
        let normalize = config.do_normalize.unwrap_or(true);
        // The parser drops a `media_proc_cfg` mean or std it cannot convert, as if absent; with
        // normalization on, that is refused here instead of read as the default.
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

    fn features(self) -> usize {
        3 * self.temporal * self.patch * self.patch
    }

    fn patch_grid(self, geometry: Geometry) -> (usize, usize) {
        (
            geometry.target.0 / self.patch,
            geometry.target.1 / self.patch,
        )
    }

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
        // The reference resize has no aspect check; past 200:1 a picture is served only under the
        // bicubic filter, with its resize held to `image::Limits::default()`'s allocation limit.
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

/// In source samples on each side of an output sample before a downscale widens it.
const BICUBIC_SUPPORT: f64 = 2.0;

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

fn video_token_budget(config: &PreProcessorConfig) -> Result<usize, TransformError> {
    if !config.extra.contains_key("video_processor_type") {
        return Ok(MAX_VIDEO_TOKENS);
    }
    if !config.extra.contains_key("max_image_tokens") {
        return Ok(MAX_VIDEO_TOKENS);
    }
    extra_usize(config, "max_image_tokens", MAX_VIDEO_TOKENS)
}

/// The reference's fused rescale and normalize, `(byte - mean / rescale) / (std / rescale)`, the
/// rounding transformers' processor and an engine that normalizes on device share.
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
    // Its own checked product rather than `params.features()`, which is slower on the `uint8` path.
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

fn wire_len(elements: &[usize], element_size: usize) -> Result<usize, TransformError> {
    elements
        .iter()
        .try_fold(0usize, |total, &elements| total.checked_add(elements))
        .and_then(|total| total.checked_mul(element_size))
        .ok_or_else(|| shape("GLM image batch size overflow"))
}

/// The merged blocks go to the pool in bands by the rule [`EncoderInput::into_bytes_as`] splits its
/// patch rows by: at least 32 patches a band.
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

fn write_image_wire_in_bands(
    rgb: &[u8],
    geometry: Geometry,
    params: Params,
    writer: &WireWriter,
    band: &mut [u8],
    tasks: usize,
) -> Result<(), TransformError> {
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    if params.patch == 14 && params.temporal == 2 {
        if let Some(affine) = writer.bf16_affine_params() {
            if try_write_image_wire_bf16_fused(rgb, geometry, params, writer, band, tasks, affine)?
            {
                return Ok(());
            }
        } else if let Some(formula) = writer.f32_formula() {
            if try_write_image_wire_f32_fused(rgb, geometry, params, writer, band, tasks, formula)?
            {
                return Ok(());
            }
        }
    }
    if writer.uses_bf16_affine_twin(params.patch, params.temporal, band.len()) {
        write_image_wire_in_bands_twin14(rgb, geometry, params, writer, band, tasks)
    } else if splits_short_rows(params.patch) {
        write_image_wire_in_bands_short_rows(rgb, geometry, params, writer, band, tasks)
    } else {
        write_image_wire_in_bands_of::<false, _>(rgb, geometry, params, writer, band, tasks)
    }
}

fn checked_wire_band(
    rgb: &[u8],
    geometry: Geometry,
    params: Params,
    element_size: usize,
    band_len: usize,
) -> Result<(usize, usize, usize, usize), TransformError> {
    let (content_h, content_w) = geometry.content;
    validate_rgb(content_w, content_h, rgb.len())?;
    let (grid_h, grid_w) = params.patch_grid(geometry);
    let (block_rows, block_cols) = (grid_h / params.merge, grid_w / params.merge);
    let blocks = product(&[block_rows, block_cols], "GLM merged block count")?;
    let block_bytes = product(
        &[params.merge, params.merge, params.features(), element_size],
        "GLM merged block bytes",
    )?;
    if product(&[blocks, block_bytes], "GLM image wire bytes")? != band_len {
        return Err(shape(format!(
            "GLM image wire band holds {band_len} bytes, {blocks} merged blocks of {block_bytes} needed"
        )));
    }
    Ok((block_rows, block_cols, blocks, block_bytes))
}

fn block_band_size(blocks: usize, tasks: usize) -> usize {
    blocks.div_ceil(tasks).max(1)
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[expect(
    clippy::too_many_arguments,
    reason = "shared band dispatcher for aligned and padded fused patch grids"
)]
fn write_fused_patch_grid_bands<F, E>(
    rgb: &[u8],
    geometry: Geometry,
    params: Params,
    element_size: usize,
    band: &mut [u8],
    tasks: usize,
    call_fused_raw: F,
    write_edge_raw: E,
) -> Result<bool, TransformError>
where
    F: Fn(&[u8], usize, usize, &mut [u8]) -> bool + Sync,
    E: Fn(usize, &mut [u8], &mut [u8; 3 * 14 * 14], usize, usize) + Sync,
{
    use std::sync::atomic::{AtomicBool, Ordering};

    use crate::pixel_convert::avx2;

    const PATCH: usize = 14;

    let (block_rows, block_cols, blocks, block_bytes) =
        checked_wire_band(rgb, geometry, params, element_size, band.len())?;
    if !avx2::detected() {
        return Ok(false);
    }
    let (content_h, content_w) = geometry.content;
    let merged_patch = params.merge * PATCH;
    let full_br = (content_h / merged_patch).min(block_rows);
    let full_bc = (content_w / merged_patch).min(block_cols);
    if full_br == 0 || full_bc == 0 {
        return Ok(false);
    }
    let all_wrote = AtomicBool::new(true);
    #[cfg(test)]
    let stats = tests::current_wire_band_stats();

    let call_fused = |src: &[u8], cols: usize, start: usize, dst: &mut [u8]| {
        if call_fused_raw(src, cols, start, dst) {
            #[cfg(test)]
            if let Some(stats) = stats {
                stats.record_fused(dst.len() / block_bytes);
            }
        } else {
            all_wrote.store(false, Ordering::Relaxed);
        }
    };

    let write_edge = |first_block: usize, dst: &mut [u8], scratch: &mut [u8; 3 * PATCH * PATCH]| {
        #[cfg(test)]
        if let Some(stats) = stats {
            stats.record_edge(dst.len() / block_bytes);
        }
        write_edge_raw(first_block, dst, scratch, block_cols, block_bytes);
    };

    if full_bc == block_cols && full_br == block_rows {
        if tasks <= 1 {
            #[cfg(test)]
            if let Some(stats) = stats {
                stats.record_task(blocks);
            }
            call_fused(rgb, block_cols, 0, band);
        } else {
            let band_blocks = block_band_size(blocks, tasks);
            execution::scope(|spawner| {
                let call_fused = &call_fused;
                for (index, sub) in band.chunks_mut(band_blocks * block_bytes).enumerate() {
                    #[cfg(test)]
                    if let Some(stats) = stats {
                        stats.record_task(sub.len() / block_bytes);
                    }
                    spawner.spawn(move |_| call_fused(rgb, block_cols, index * band_blocks, sub));
                }
            });
        }
        return Ok(all_wrote.load(Ordering::Relaxed));
    }

    let write_block_range = |start_block: usize, mut rem_blocks: usize, mut slice: &mut [u8]| {
        let mut scratch = [0u8; 3 * PATCH * PATCH];
        let mut br = start_block / block_cols;
        let mut c0 = start_block % block_cols;
        let mut block = start_block;
        while rem_blocks > 0 {
            if br >= full_br {
                write_edge(block, slice, &mut scratch);
                break;
            }
            let seg_blocks = (block_cols - c0).min(rem_blocks);
            let c1 = c0 + seg_blocks;
            let (seg, rest) = slice.split_at_mut(seg_blocks * block_bytes);
            slice = rest;
            let fused_end = c1.min(full_bc);
            if c0 < fused_end {
                let rgb_row = &rgb[br * merged_patch * content_w * 3..];
                call_fused(
                    rgb_row,
                    full_bc,
                    c0,
                    &mut seg[..(fused_end - c0) * block_bytes],
                );
            }
            if fused_end < c1 {
                let edge_c0 = c0.max(full_bc);
                write_edge(
                    br * block_cols + edge_c0,
                    &mut seg[(edge_c0 - c0) * block_bytes..],
                    &mut scratch,
                );
            }
            block += seg_blocks;
            rem_blocks -= seg_blocks;
            br += 1;
            c0 = 0;
        }
    };

    if tasks <= 1 {
        #[cfg(test)]
        if let Some(stats) = stats {
            stats.record_task(blocks);
        }
        write_block_range(0, blocks, band);
    } else {
        let band_blocks = block_band_size(blocks, tasks);
        execution::scope(|spawner| {
            let write_block_range = &write_block_range;
            for (index, sub) in band.chunks_mut(band_blocks * block_bytes).enumerate() {
                let start = index * band_blocks;
                let count = (blocks - start).min(band_blocks);
                #[cfg(test)]
                if let Some(stats) = stats {
                    stats.record_task(count);
                }
                spawner.spawn(move |_| write_block_range(start, count, sub));
            }
        });
    }
    Ok(all_wrote.load(Ordering::Relaxed))
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
fn try_write_image_wire_bf16_fused(
    rgb: &[u8],
    geometry: Geometry,
    params: Params,
    writer: &WireWriter,
    band: &mut [u8],
    tasks: usize,
    affine: VerifiedBf16Affine,
) -> Result<bool, TransformError> {
    use crate::pixel_convert::avx2::write_bf16_affine_patch_grid;

    const PATCH: usize = 14;
    const TEMPORAL: usize = 2;

    if params.patch != PATCH || params.temporal != TEMPORAL {
        return Ok(false);
    }
    let content_w = geometry.content.1;
    let twin = writer.uses_bf16_affine_twin(PATCH, TEMPORAL, band.len());
    write_fused_patch_grid_bands(
        rgb,
        geometry,
        params,
        writer.element_size(),
        band,
        tasks,
        |src, cols, start, dst| {
            if twin {
                write_bf16_affine_patch_grid::<PATCH, TEMPORAL, true>(
                    src,
                    content_w,
                    params.merge,
                    cols,
                    start,
                    dst,
                    affine,
                )
            } else {
                write_bf16_affine_patch_grid::<PATCH, TEMPORAL, false>(
                    src,
                    content_w,
                    params.merge,
                    cols,
                    start,
                    dst,
                    affine,
                )
            }
        },
        |first_block, dst, scratch, block_cols, block_bytes| {
            if twin {
                write_wire_blocks::<true, _>(
                    rgb,
                    geometry.content,
                    params,
                    &TwinBf16(writer),
                    (block_cols, first_block),
                    dst,
                    block_bytes,
                    scratch,
                );
            } else {
                write_wire_blocks::<true, _>(
                    rgb,
                    geometry.content,
                    params,
                    writer,
                    (block_cols, first_block),
                    dst,
                    block_bytes,
                    scratch,
                );
            }
        },
    )
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
fn try_write_image_wire_f32_fused(
    rgb: &[u8],
    geometry: Geometry,
    params: Params,
    writer: &WireWriter,
    band: &mut [u8],
    tasks: usize,
    formula: F32Formula,
) -> Result<bool, TransformError> {
    use crate::pixel_convert::avx2::write_f32_patch_grid;

    const PATCH: usize = 14;
    const TEMPORAL: usize = 2;

    if params.patch != PATCH || params.temporal != TEMPORAL {
        return Ok(false);
    }
    let content_w = geometry.content.1;
    let twin = WireWriter::uses_f32_twin(PATCH, TEMPORAL, band.len());
    write_fused_patch_grid_bands(
        rgb,
        geometry,
        params,
        writer.element_size(),
        band,
        tasks,
        |src, cols, start, dst| {
            if twin {
                write_f32_patch_grid::<PATCH, TEMPORAL, true>(
                    src,
                    content_w,
                    params.merge,
                    cols,
                    start,
                    dst,
                    formula,
                )
            } else {
                write_f32_patch_grid::<PATCH, TEMPORAL, false>(
                    src,
                    content_w,
                    params.merge,
                    cols,
                    start,
                    dst,
                    formula,
                )
            }
        },
        |first_block, dst, scratch, block_cols, block_bytes| {
            write_wire_blocks::<true, _>(
                rgb,
                geometry.content,
                params,
                writer,
                (block_cols, first_block),
                dst,
                block_bytes,
                scratch,
            );
        },
    )
}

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

/// Table-only writers go to their own function so the table strip loop does not share register
/// pressure with the inlined vector `bfloat16` writer.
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

trait RunWriter: StripWriter {
    const TWIN_BF16: bool = false;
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

/// Each band's scratch is reserved fallibly before any band is dispatched, so a refused reserve is
/// the crate's refusal rather than an abort inside a task.
fn write_image_wire_in_bands_of<const SHORT_ROWS: bool, W: RunWriter>(
    rgb: &[u8],
    geometry: Geometry,
    params: Params,
    writer: &W,
    band: &mut [u8],
    tasks: usize,
) -> Result<(), TransformError> {
    let (_block_rows, block_cols, blocks, block_bytes) =
        checked_wire_band(rgb, geometry, params, writer.element_size(), band.len())?;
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
    #[cfg(test)]
    let stats = tests::current_wire_band_stats();
    if tasks <= 1 {
        #[cfg(test)]
        if let Some(stats) = stats {
            stats.record_task(blocks);
        }
        write_blocks(0, band, &mut scratch()?);
        return Ok(());
    }
    let band_blocks = block_band_size(blocks, tasks);
    let mut scratches = (0..blocks.div_ceil(band_blocks))
        .map(|_| scratch())
        .collect::<Result<Vec<_>, _>>()?;
    execution::scope(|spawner| {
        let write_blocks = &write_blocks;
        let bands = band.chunks_mut(band_blocks * block_bytes);
        for (index, (band, planes)) in bands.zip(&mut scratches).enumerate() {
            #[cfg(test)]
            if let Some(stats) = stats {
                stats.record_task(band.len() / block_bytes);
            }
            spawner.spawn(move |_| write_blocks(index * band_blocks, band, planes));
        }
    });
    Ok(())
}

pub(super) fn splits_short_rows(patch: usize) -> bool {
    (rgb_runs::SHORT_RUN..rgb_runs::WHOLE_RUN).contains(&patch)
}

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
                // Leaving the rest of the frame in view on SHORT_ROWS lets the last row of a
                // 14-pixel patch take the 16-pixel step except at the bottom-right corner.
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

fn canvas_elements(params: Params, geometry: Geometry) -> Result<usize, TransformError> {
    product(
        &[geometry.target.0, geometry.target.1, 3, params.temporal],
        "GLM image tensor elements",
    )
}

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
    #[expect(
        clippy::expect_used,
        reason = "the default config sets the checkpoint geometry and CLIP normalization"
    )]
    pub(crate) fn new() -> Self {
        Self::from_config_for(&PreProcessorConfig::default(), Modality::Image)
            .expect("the default preprocessor config is valid")
    }

    /// The processor of `config` for `modality`; an error for a modality other than image or
    /// video, or a config the processor cannot serve for it.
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

    fn image_elements(&self, width: u32, height: u32) -> Result<usize, TransformError> {
        let (params, geometry) = self.image_geometry(width, height)?;
        canvas_elements(params, geometry)
    }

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
        // A pooled buffer: its bytes are a previous request's until every image's band is written.
        let mut wire = buffer_pool::try_take(len).map_err(|error| {
            TransformError::ReserveRefused(format!("cannot reserve GLM image batch: {error}"))
        })?;
        let written = (|| {
            let mut outputs = ImageOutputs::with_capacity(images.len());
            let mut patches = 0;
            let mut rest = wire.as_mut_slice();
            for ((image, &geometry), elements) in images.iter().zip(&geometries).zip(elements) {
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

    fn supports_bf16_batch_cache(&self) -> bool {
        self.supports_per_image_preprocessing()
    }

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

    fn preprocess(
        &self,
        images: &[&DynamicImage],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        TransformError::if_empty(images)?;
        let params = self.params_for(Modality::Image)?;
        let norm = self.pixels.norm;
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

    /// `None` for `uint8`, whose bytes are `preprocess`'s own, and for a video processor.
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

    fn translucent(width: u32, height: u32, seed: u32) -> DynamicImage {
        let bytes = lcg_bytes((width * height * 4) as usize, seed);
        DynamicImage::ImageRgba8(image::RgbaImage::from_raw(width, height, bytes).unwrap())
    }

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
            let (width, height) = (10 * patch as u32, 6 * patch as u32);
            let image = crate::test_support::lcg_rgb_image(width, height, patch as u32);
            let label = format!("patch {patch}");
            let whole = (width as usize / patch) * (height as usize / patch);
            let expected = if (8..16).contains(&patch) {
                (whole, 0)
            } else {
                (0, whole)
            };
            let fused = kernels && patch == 14;
            let split_wires = if fused { 1 } else { 3 };
            let before = split_counts();
            execution::on_caller(|| {
                assert_the_one_pass_wire_is_the_written_bytes(&processor, &[&image], &label);
            });
            let after = split_counts();
            assert_eq!(
                (after.short - before.short, after.whole - before.whole),
                (split_wires * expected.0, split_wires * expected.1),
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
                let fused_band = fused && dtype == EncoderDtype::BFloat16;
                assert_eq!(
                    (after.short - before.short, after.whole - before.whole),
                    if fused_band { (0, 0) } else { expected },
                    "{label} {dtype}: (short, whole) splits of the band writer"
                );
                if kernels && !fused_band && (8..16).contains(&patch) {
                    // At patch 14 the 140x84 content leaves only the bottom-right sub-patch's final
                    // row with fewer than 48 bytes (2 steps).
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

    fn video_config() -> PreProcessorConfig {
        PreProcessorConfig::from_json(
            r#"{"do_rescale":true,"video_processor_type":"Glm5NextVideoProcessor",
            "patch_expand_factor":1,"merge_size":2,"image_mean":[0.48145466,0.4578275,0.40821073],
            "image_std":[0.26862954,0.26130258,0.27577711],"temporal_patch_size":2,"patch_size":14,
            "min_image_tokens":16,"max_image_tokens":240000,"fps":2}"#,
        )
        .unwrap()
    }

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
        let reused = |label: &str, pool: &'static BufferPool, run: &dyn Fn() -> Vec<u8>| {
            buffer_pool::with_pool(pool, || {
                let first = run();
                assert_eq!(
                    pool.held(),
                    0,
                    "{label}: the moved patch buffer is owned by caller"
                );
                let address = first.as_ptr();
                let reference = first.clone();
                buffer_pool::recycle(first);
                let expected = buffer_pool::allocation_capacity(reference.len());
                assert_eq!(
                    pool.held(),
                    expected,
                    "{label}: the patch buffer went back to its class"
                );
                let second = run();
                assert_eq!(
                    second.as_ptr(),
                    address,
                    "{label}: the second run took the first run's buffer"
                );
                assert!(
                    second == reference,
                    "{label}: the bytes differ on the reused buffer"
                );
                buffer_pool::recycle(second);
                assert_eq!(
                    pool.held(),
                    expected,
                    "{label}: second patch buffer returned to its class"
                );
            });
        };
        reused("batch", &BATCH, &|| bytes(image.preprocess(&[&frame])));
        reused("clip", &CLIP, &|| {
            bytes(video.preprocess_video(&frames, &clip))
        });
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
        // The entry's video layout slices the clip by `patches_per_image`, so the video output
        // carries that count beside `patches_per_video`.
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

    #[test]
    fn encode_writes_gradient_frames_as_the_per_byte_gather_does() {
        for (width, height, do_resize) in [(56_usize, 84_usize, false), (173, 149, true)] {
            let frames: Vec<Vec<u8>> = (0..4)
                .map(|seed| lcg_bytes(width * height * 3, seed))
                .collect();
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
        let limit = image::Limits::default().max_alloc.unwrap();
        assert_eq!(limit, 512 * 1024 * 1024);
        let params = Params::from_config(&config(MAX_IMAGE_TOKENS), false).unwrap();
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
        let processor =
            Glm53FlashProcessor::from_config_for(&config(MAX_IMAGE_TOKENS), Modality::Image)
                .unwrap();
        assert!(processor.calculate_num_tokens(4_000_000, 1).is_err());
        assert!(processor.calculate_num_tokens(1_000_000, 1).is_ok());
    }

    #[test]
    fn a_picture_past_200_to_1_is_refused_as_before_under_another_filter() {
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
        let mut bad = config(MAX_IMAGE_TOKENS);
        bad.extra
            .insert("max_image_tokens".into(), serde_json::json!("8000"));
        assert!(Params::from_config(&bad, false).is_err());

        let mut float_expand = config(MAX_IMAGE_TOKENS);
        float_expand
            .extra
            .insert("patch_expand_factor".into(), serde_json::json!(2.0));
        let params = Params::from_config(&float_expand, false).unwrap();
        assert_eq!(params.factor, 14 * 2 * 2, "2.0 must read as expand=2");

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

    #[test]
    fn prepare_resizes_with_the_reference_kernel_at_extreme_ratios() {
        use sha2::{Digest, Sha256};

        struct Case {
            width: u32,
            height: u32,
            seed: u32,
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
                        // Read from the writer's own variant: `half_table_only` is under test and
                        // must not supply its own expectation.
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

        // 257.0 = 0x4380_8000 rounds down to 0x4380 in the table but to 0x4381 in the half-up
        // vector formulas, so this norm defeats both `Affine` and `ThreeOp`.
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
        let config = PreProcessorConfig::from_json(r#"{"do_resize":false}"#).unwrap();
        let processor = Glm53FlashProcessor::from_config_for(&config, Modality::Image).unwrap();
        assert!(processor.calculate_num_tokens(5_600, 5_600).is_err());
        assert!(processor.image_input_elements(5_600, 5_600).is_none());
        assert!(processor.calculate_num_tokens(560, 560).is_ok());
        assert!(processor.image_input_elements(560, 560).is_some());
    }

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

    use std::{
        cell::Cell,
        sync::atomic::{AtomicUsize, Ordering},
    };

    pub(super) struct WireBandStats {
        fused_calls: AtomicUsize,
        fused_blocks: AtomicUsize,
        edge_blocks: AtomicUsize,
        tasks: AtomicUsize,
        max_task_blocks: AtomicUsize,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct WireBandSnapshot {
        fused_calls: usize,
        fused_blocks: usize,
        edge_blocks: usize,
        tasks: usize,
        max_task_blocks: usize,
    }

    impl WireBandStats {
        const fn new() -> Self {
            Self {
                fused_calls: AtomicUsize::new(0),
                fused_blocks: AtomicUsize::new(0),
                edge_blocks: AtomicUsize::new(0),
                tasks: AtomicUsize::new(0),
                max_task_blocks: AtomicUsize::new(0),
            }
        }

        fn reset(&self) {
            self.fused_calls.store(0, Ordering::Relaxed);
            self.fused_blocks.store(0, Ordering::Relaxed);
            self.edge_blocks.store(0, Ordering::Relaxed);
            self.tasks.store(0, Ordering::Relaxed);
            self.max_task_blocks.store(0, Ordering::Relaxed);
        }

        fn snapshot(&self) -> WireBandSnapshot {
            WireBandSnapshot {
                fused_calls: self.fused_calls.load(Ordering::Relaxed),
                fused_blocks: self.fused_blocks.load(Ordering::Relaxed),
                edge_blocks: self.edge_blocks.load(Ordering::Relaxed),
                tasks: self.tasks.load(Ordering::Relaxed),
                max_task_blocks: self.max_task_blocks.load(Ordering::Relaxed),
            }
        }

        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        pub(super) fn record_fused(&self, blocks: usize) {
            self.fused_calls.fetch_add(1, Ordering::Relaxed);
            self.fused_blocks.fetch_add(blocks, Ordering::Relaxed);
        }

        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        pub(super) fn record_edge(&self, blocks: usize) {
            self.edge_blocks.fetch_add(blocks, Ordering::Relaxed);
        }

        pub(super) fn record_task(&self, blocks: usize) {
            self.tasks.fetch_add(1, Ordering::Relaxed);
            self.max_task_blocks.fetch_max(blocks, Ordering::Relaxed);
        }
    }

    thread_local! {
        static WIRE_BAND_STATS_SINK: Cell<Option<&'static WireBandStats>> = const { Cell::new(None) };
    }

    pub(super) fn current_wire_band_stats() -> Option<&'static WireBandStats> {
        WIRE_BAND_STATS_SINK.with(Cell::get)
    }

    fn with_wire_band_stats<R>(
        sink: &'static WireBandStats,
        work: impl FnOnce() -> R,
    ) -> (WireBandSnapshot, R) {
        struct Reset(Option<&'static WireBandStats>);
        impl Drop for Reset {
            fn drop(&mut self) {
                WIRE_BAND_STATS_SINK.with(|cell| cell.set(self.0));
            }
        }
        sink.reset();
        let _reset = Reset(WIRE_BAND_STATS_SINK.with(|cell| cell.replace(Some(sink))));
        let out = work();
        (sink.snapshot(), out)
    }

    #[test]
    fn glm53_bf16_fused_band_writer_matches_reference_counts_bands_and_falls_back() {
        use crate::{
            buffer_pool::BufferPool,
            pixel_convert::{patch_grid_probe, twin14_probe},
        };

        let can_dispatch = {
            #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
            {
                std::arch::is_x86_feature_detected!("avx2")
            }
            #[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
            {
                false
            }
        };

        let proc = Glm53FlashProcessor::new();
        let writer = WireWriter::new(&proc.pixels.norm, EncoderDtype::BFloat16).unwrap();
        static WORKER_STATS: WireBandStats = WireBandStats::new();

        // Both sides of the 16 MiB twin bound: exact 1 call at tasks=1, exact worker calls at tasks=4.
        for (w, h, tasks, expect_calls) in [
            (112u32, 112u32, 1usize, usize::from(can_dispatch)),
            (112, 112, 4, if can_dispatch { 4 } else { 0 }),
            (1344, 1036, 1, usize::from(can_dispatch)),
            (1568, 896, 1, usize::from(can_dispatch)),
            (1568, 896, 4, if can_dispatch { 4 } else { 0 }),
        ] {
            let image = crate::test_support::lcg_rgb_image(w, h, w * 13 + h);
            let (params, geometry) = proc.image_geometry(w, h).unwrap();
            let (grid_h, grid_w) = params.patch_grid(geometry);
            let len = grid_h * grid_w * params.features() * writer.element_size();
            let rgb = image.as_rgb8().unwrap().as_raw();
            let mut want = vec![0x5Au8; len];
            write_image_wire_in_bands_of::<true, _>(rgb, geometry, params, &writer, &mut want, 1)
                .unwrap();
            let (calls, got) = if tasks == 1 {
                execution::on_caller(|| {
                    let before = patch_grid_probe::count();
                    let mut got = vec![0xA5u8; len];
                    write_image_wire_in_bands(rgb, geometry, params, &writer, &mut got, tasks)
                        .unwrap();
                    (patch_grid_probe::count() - before, got)
                })
            } else {
                let (snap, got) = with_wire_band_stats(&WORKER_STATS, || {
                    let mut got = vec![0xA5u8; len];
                    write_image_wire_in_bands(rgb, geometry, params, &writer, &mut got, tasks)
                        .unwrap();
                    got
                });
                (snap.fused_calls, got)
            };
            assert_eq!(got, want, "GLM aligned {w}x{h} tasks={tasks}");
            assert_eq!(calls, expect_calls, "GLM call count {w}x{h} tasks={tasks}");
        }

        // Padded 225x197 at tasks=4: block-split into 4 tasks of 18 blocks, 56 fused and 16 edge.
        {
            let image = crate::test_support::lcg_rgb_image(225, 197, 31);
            let (params, geometry) = proc.image_geometry(225, 197).unwrap();
            let (grid_h, grid_w) = params.patch_grid(geometry);
            let len = grid_h * grid_w * params.features() * writer.element_size();
            let rgb = image.as_rgb8().unwrap().as_raw();
            let mut want = vec![0x5Au8; len];
            write_image_wire_in_bands_of::<true, _>(rgb, geometry, params, &writer, &mut want, 1)
                .unwrap();
            let (snap, got) = with_wire_band_stats(&WORKER_STATS, || {
                let mut got = vec![0xA5u8; len];
                write_image_wire_in_bands(rgb, geometry, params, &writer, &mut got, 4).unwrap();
                got
            });
            assert_eq!(got, want, "GLM padded 225x197 tasks=4");
            assert_eq!(snap.tasks, 4, "GLM padded 225x197 tasks=4 task count");
            assert_eq!(
                snap.max_task_blocks, 18,
                "GLM padded 225x197 tasks=4 max task blocks"
            );
            assert_eq!(
                snap.fused_blocks,
                if can_dispatch { 7 * 8 } else { 0 },
                "GLM padded 225x197 tasks=4 fused blocks"
            );
            assert_eq!(
                snap.edge_blocks,
                if can_dispatch { 72 - 7 * 8 } else { 0 },
                "GLM padded 225x197 tasks=4 edge blocks"
            );
        }

        // Short RGB slice: 112x112 matches default min_pixels (content 112x112 = 37,632 B) so
        // the intact slice succeeds and removing one byte exercises the boundary on both roads.
        {
            let image = crate::test_support::lcg_rgb_image(112, 112, 37);
            let (params, geometry) = proc.image_geometry(112, 112).unwrap();
            assert_eq!(geometry.content, (112, 112));
            let rgb = image.as_rgb8().unwrap().as_raw();
            let short_rgb = &rgb[..rgb.len() - 1];
            for dtype in [EncoderDtype::BFloat16, EncoderDtype::Float32] {
                let w = WireWriter::new(&proc.pixels.norm, dtype).unwrap();
                let len = canvas_elements(params, geometry).unwrap() * w.element_size();
                for tasks in [1usize, 4usize] {
                    let mut out = vec![0xA5u8; len];
                    write_image_wire_in_bands(rgb, geometry, params, &w, &mut out, tasks)
                        .expect("intact 112x112 RGB must succeed");
                    let err =
                        write_image_wire_in_bands(short_rgb, geometry, params, &w, &mut out, tasks)
                            .expect_err("one-byte-short RGB must fail");
                    assert!(
                        matches!(err, TransformError::InvalidShape { .. }),
                        "short RGB {dtype:?} tasks={tasks}: expected InvalidShape, got {err:?}"
                    );
                }
            }
        }

        // Dirty-pool reuse >= SMALLEST across aligned, padded <=16 MiB, and padded >16 MiB
        // (right+bottom 1920x1080, bottom-only 1568x897, right-only 1569x896).
        let big_cfg = PreProcessorConfig::from_json(
            r#"{"do_resize":true,"max_image_tokens":16000,"patch_size":14,"merge_size":2,"temporal_patch_size":2,"patch_expand_factor":1}"#,
        )
        .unwrap();
        let big_proc = Glm53FlashProcessor::from_config_for(&big_cfg, Modality::Image).unwrap();
        static DIRTY_POOL: BufferPool = BufferPool::new();
        for (label, p, w, h, seed, expect_row_calls, over_twin_bound) in [
            ("aligned", &proc, 224u32, 224u32, 23u32, 1usize, false),
            ("padded", &proc, 225, 197, 29, 197 / 28, false),
            (
                "padded_over16m_both",
                &big_proc,
                1920,
                1080,
                59,
                1080 / 28,
                true,
            ),
            (
                "padded_over16m_bottom",
                &proc,
                1568,
                897,
                61,
                897 / 28,
                true,
            ),
            ("padded_over16m_right", &proc, 1569, 896, 67, 896 / 28, true),
        ] {
            let img = crate::test_support::lcg_rgb_image(w, h, seed);
            let want = p
                .preprocess(&[&img])
                .unwrap()
                .encoder_input
                .into_bytes_as(EncoderDtype::BFloat16)
                .unwrap();
            assert!(
                want.len() >= buffer_pool::SMALLEST,
                "GLM {label} wire {} must meet SMALLEST",
                want.len()
            );
            assert_eq!(
                want.len() > WireWriter::BF16_AFFINE_TWIN_MAX_WIRE_BYTES,
                over_twin_bound,
                "GLM {label} wire {} bound mismatch",
                want.len()
            );
            let (seeded_ptr, calls, twin_calls, got) = buffer_pool::with_pool(&DIRTY_POOL, || {
                let mut seeded = buffer_pool::take(want.len());
                seeded.fill(0xA5);
                let seeded_ptr = seeded.as_ptr();
                buffer_pool::recycle(seeded);
                let (calls, twin_calls, out) = execution::on_caller(|| {
                    let before = patch_grid_probe::count();
                    let before_twin = twin14_probe::count();
                    let out = p
                        .preprocess_wire(&[&img], EncoderDtype::BFloat16)
                        .unwrap()
                        .unwrap()
                        .encoder_input
                        .into_bytes_as(EncoderDtype::BFloat16)
                        .unwrap();
                    (
                        patch_grid_probe::count() - before,
                        twin14_probe::count() - before_twin,
                        out,
                    )
                });
                (seeded_ptr, calls, twin_calls, out)
            });
            assert_eq!(
                got.as_ptr(),
                seeded_ptr,
                "GLM {label} {w}x{h} must reuse the seeded dirty pool buffer"
            );
            assert_eq!(got, want, "GLM dirty-pool {label} {w}x{h} mismatch");
            assert_eq!(
                calls,
                if can_dispatch { expect_row_calls } else { 0 },
                "GLM {label} {w}x{h} band call count"
            );
            if over_twin_bound {
                assert_eq!(twin_calls, 0, "GLM {label} >16 MiB must stay off twin14");
            }
        }

        // Merge sizes other than 2 (merge_size=1 and merge_size=3, aligned and padded).
        for (label, merge, do_resize, w, h, seed, expect_calls) in [
            ("merge1_14x14", 1usize, false, 14u32, 14u32, 71u32, 1usize),
            ("merge1_56x28", 1, false, 56, 28, 73, 1),
            ("merge1_45x31", 1, true, 45, 31, 79, 31 / 14),
            ("merge3_42x42", 3, false, 42, 42, 83, 1),
            ("merge3_84x42", 3, false, 84, 42, 89, 1),
            ("merge3_45x43", 3, true, 45, 43, 97, 43 / 42),
        ] {
            let cfg = PreProcessorConfig::from_json(&format!(
                r#"{{"do_resize":{do_resize},"patch_size":14,"merge_size":{merge},"temporal_patch_size":2,"patch_expand_factor":1,"min_pixels":1,"max_pixels":4194304}}"#
            ))
            .unwrap();
            let p = Glm53FlashProcessor::from_config_for(&cfg, Modality::Image).unwrap();
            let img = crate::test_support::lcg_rgb_image(w, h, seed);
            let want = p
                .preprocess(&[&img])
                .unwrap()
                .encoder_input
                .into_bytes_as(EncoderDtype::BFloat16)
                .unwrap();
            let (calls, got) = execution::on_caller(|| {
                let before = patch_grid_probe::count();
                let out = p
                    .preprocess_wire(&[&img], EncoderDtype::BFloat16)
                    .unwrap()
                    .unwrap()
                    .encoder_input
                    .into_bytes_as(EncoderDtype::BFloat16)
                    .unwrap();
                (patch_grid_probe::count() - before, out)
            });
            assert_eq!(got, want, "GLM {label} {w}x{h} bytes mismatch");
            assert_eq!(
                calls,
                if can_dispatch { expect_calls } else { 0 },
                "GLM {label} {w}x{h} call count"
            );
        }

        // Fallbacks: other wires, temporal != 2, patch != 14, ThreeOp norm -> 0 fused band calls.
        let small = crate::test_support::lcg_rgb_image(56, 56, 41);
        for dtype in [EncoderDtype::Float32, EncoderDtype::Float16] {
            let want = proc
                .preprocess(&[&small])
                .unwrap()
                .encoder_input
                .into_bytes_as(dtype)
                .unwrap();
            let (calls, got) = execution::on_caller(|| {
                let before = patch_grid_probe::count();
                let out = proc
                    .preprocess_wire(&[&small], dtype)
                    .unwrap()
                    .unwrap()
                    .encoder_input
                    .into_bytes_as(dtype)
                    .unwrap();
                (patch_grid_probe::count() - before, out)
            });
            assert_eq!(calls, 0, "GLM {dtype:?} must fall back");
            assert_eq!(got, want, "GLM {dtype:?} bytes mismatch");
        }
        assert!(
            proc.preprocess_wire(&[&small], EncoderDtype::Uint8)
                .is_none(),
            "GLM Uint8 preprocess_wire must return None"
        );
        for (label, json) in [
            (
                "temporal_1",
                r#"{"do_resize":false,"patch_size":14,"merge_size":2,"temporal_patch_size":1,"patch_expand_factor":1,"min_pixels":1,"max_pixels":4194304}"#,
            ),
            (
                "patch_12",
                r#"{"do_resize":false,"patch_size":12,"merge_size":2,"temporal_patch_size":2,"patch_expand_factor":1,"min_pixels":1,"max_pixels":4194304}"#,
            ),
            (
                "three_op",
                r#"{"do_resize":false,"patch_size":14,"merge_size":2,"temporal_patch_size":2,"patch_expand_factor":1,"min_pixels":1,"max_pixels":4194304,"image_mean":[0.025,0.025,0.025],"image_std":[0.885,0.885,0.885]}"#,
            ),
        ] {
            let cfg = PreProcessorConfig::from_json(json).unwrap();
            let p = Glm53FlashProcessor::from_config_for(&cfg, Modality::Image).unwrap();
            let img = crate::test_support::lcg_rgb_image(48, 48, 53);
            let img = if label == "patch_12" {
                img
            } else {
                small.clone()
            };
            let want = p
                .preprocess(&[&img])
                .unwrap()
                .encoder_input
                .into_bytes_as(EncoderDtype::BFloat16)
                .unwrap();
            let (calls, got) = execution::on_caller(|| {
                let before = patch_grid_probe::count();
                let out = p
                    .preprocess_wire(&[&img], EncoderDtype::BFloat16)
                    .unwrap()
                    .unwrap()
                    .encoder_input
                    .into_bytes_as(EncoderDtype::BFloat16)
                    .unwrap();
                (patch_grid_probe::count() - before, out)
            });
            assert_eq!(calls, 0, "GLM {label} must fall back");
            assert_eq!(got, want, "GLM {label} bytes mismatch");
        }
    }

    #[test]
    fn glm53_bf16_fused_padded_split_matches_old_road_tasks_and_block_counts() {
        let can_dispatch = {
            #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
            {
                std::arch::is_x86_feature_detected!("avx2")
            }
            #[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
            {
                false
            }
        };
        let cfg = PreProcessorConfig::from_json(
            r#"{"do_resize":true,"patch_size":14,"merge_size":2,"temporal_patch_size":2,"patch_expand_factor":1,"min_image_tokens":1,"max_image_tokens":16000}"#,
        )
        .unwrap();
        let proc = Glm53FlashProcessor::from_config_for(&cfg, Modality::Image).unwrap();
        let writer = WireWriter::new(&proc.pixels.norm, EncoderDtype::BFloat16).unwrap();
        static SPLIT_STATS: WireBandStats = WireBandStats::new();

        let cases: &[(u32, u32, usize, usize, usize)] = &[
            (330, 250, 1, 1, 108),
            (330, 250, 2, 2, 54),
            (330, 250, 3, 3, 36),
            (330, 250, 5, 5, 22),
            (330, 250, 8, 8, 14),
            (400, 300, 1, 1, 165),
            (400, 300, 2, 2, 83),
            (400, 300, 3, 3, 55),
            (400, 300, 5, 5, 33),
            (400, 300, 8, 8, 21),
            (640, 480, 8, 8, 52),
            (1280, 720, 8, 8, 150),
            (1920, 1080, 8, 8, 337),
            (336, 252, 8, 8, 14),
            (420, 308, 8, 8, 21),
            (1990, 10, 1, 1, 72),
            (1990, 10, 2, 2, 36),
            (1990, 10, 3, 3, 24),
            (1990, 10, 5, 5, 15),
            (1990, 10, 8, 8, 9),
            (10, 1990, 1, 1, 72),
            (10, 1990, 2, 2, 36),
            (10, 1990, 3, 3, 24),
            (10, 1990, 5, 5, 15),
            (10, 1990, 8, 8, 9),
            (28, 28, 1, 1, 1),
            (28, 28, 2, 1, 1),
            (28, 28, 3, 1, 1),
            (28, 28, 5, 1, 1),
            (28, 28, 8, 1, 1),
            (2016, 2016, 8, 8, 648),
        ];

        for &(w, h, tasks, expected_tasks, expected_max_blocks) in cases {
            let image = crate::test_support::lcg_rgb_image(w, h, w.wrapping_mul(31) ^ h);
            let (params, geometry) = proc.image_geometry(w, h).unwrap();
            assert_eq!(geometry.content, (h as usize, w as usize), "{w}x{h}");
            let (grid_h, grid_w) = params.patch_grid(geometry);
            let (block_rows, block_cols) = (grid_h / params.merge, grid_w / params.merge);
            let blocks = block_rows * block_cols;
            let merged_patch = params.merge * params.patch;
            let full_br = (geometry.content.0 / merged_patch).min(block_rows);
            let full_bc = (geometry.content.1 / merged_patch).min(block_cols);
            let has_full = full_br > 0 && full_bc > 0;
            let full_blocks = full_br * full_bc;
            let len = grid_h * grid_w * params.features() * writer.element_size();
            let rgb = image.as_rgb8().unwrap().as_raw();
            let (old_stats, want) = with_wire_band_stats(&SPLIT_STATS, || {
                let mut out = vec![0x5Au8; len];
                write_image_wire_in_bands_of::<true, _>(
                    rgb, geometry, params, &writer, &mut out, tasks,
                )
                .unwrap();
                out
            });
            let (got_stats, got) = with_wire_band_stats(&SPLIT_STATS, || {
                let mut out = vec![0xA5u8; len];
                write_image_wire_in_bands(rgb, geometry, params, &writer, &mut out, tasks).unwrap();
                out
            });
            assert_eq!(got, want, "GLM split bytes {w}x{h} tasks={tasks}");
            assert_eq!(
                old_stats.tasks, expected_tasks,
                "old road tasks {w}x{h} tasks={tasks}"
            );
            assert_eq!(
                old_stats.max_task_blocks, expected_max_blocks,
                "old road max task blocks {w}x{h} tasks={tasks}"
            );
            assert_eq!(
                got_stats.tasks, expected_tasks,
                "GLM task count {w}x{h} tasks={tasks}"
            );
            assert_eq!(
                got_stats.max_task_blocks, expected_max_blocks,
                "GLM largest task {w}x{h} tasks={tasks}"
            );
            let expect_fused = if can_dispatch && has_full {
                full_blocks
            } else {
                0
            };
            let expect_edge = if can_dispatch && has_full && full_blocks < blocks {
                blocks - full_blocks
            } else {
                0
            };
            assert_eq!(
                got_stats.fused_blocks, expect_fused,
                "GLM fused blocks {w}x{h} tasks={tasks}"
            );
            assert_eq!(
                got_stats.edge_blocks, expect_edge,
                "GLM edge blocks {w}x{h} tasks={tasks}"
            );
        }
    }

    #[test]
    fn glm53_f32_fused_band_writer_matches_reference_counts_bands_and_falls_back() {
        use crate::{pixel_convert::patch_grid_probe, test_support::assert_same_bytes};

        const F32_TWIN_MAX_WIRE_BYTES: usize = 16 << 20;

        let can_dispatch = {
            #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
            {
                std::arch::is_x86_feature_detected!("avx2")
            }
            #[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
            {
                false
            }
        };
        assert_eq!(WireWriter::F32_TWIN_MAX_WIRE_BYTES, F32_TWIN_MAX_WIRE_BYTES);
        assert!(WireWriter::uses_f32_twin(14, 2, F32_TWIN_MAX_WIRE_BYTES));
        assert!(!WireWriter::uses_f32_twin(
            14,
            2,
            F32_TWIN_MAX_WIRE_BYTES + 1
        ));

        let cfg = PreProcessorConfig::from_json(
            r#"{"do_resize":true,"patch_size":14,"merge_size":2,"temporal_patch_size":2,"patch_expand_factor":1,"min_image_tokens":1,"max_image_tokens":16000}"#,
        )
        .unwrap();
        let proc = Glm53FlashProcessor::from_config_for(&cfg, Modality::Image).unwrap();
        let writer = WireWriter::new(&proc.pixels.norm, EncoderDtype::Float32).unwrap();
        static F32_STATS: WireBandStats = WireBandStats::new();

        for (w, h, tasks) in [
            (28u32, 28u32, 1usize),
            (112, 112, 1),
            (112, 112, 4),
            (336, 252, 8),
            (756, 924, 1),
            (757, 896, 1),
            (784, 896, 1),
            (29, 29, 1),
            (225, 197, 1),
            (225, 197, 4),
            (330, 250, 8),
            (1569, 896, 4),
            (1568, 897, 4),
            (1990, 10, 8),
            (10, 1990, 8),
        ] {
            let image = crate::test_support::lcg_rgb_image(w, h, w.wrapping_mul(29) ^ h);
            let (params, geometry) = proc.image_geometry(w, h).unwrap();
            assert_eq!(geometry.content, (h as usize, w as usize), "{w}x{h}");
            let (grid_h, grid_w) = params.patch_grid(geometry);
            let (block_rows, block_cols) = (grid_h / params.merge, grid_w / params.merge);
            let merged_patch = params.merge * params.patch;
            let full_br = (geometry.content.0 / merged_patch).min(block_rows);
            let full_bc = (geometry.content.1 / merged_patch).min(block_cols);
            let has_full = full_br > 0 && full_bc > 0;
            let len = grid_h * grid_w * params.features() * writer.element_size();
            let rgb = image.as_rgb8().unwrap().as_raw();

            let mut want = vec![0x5Au8; len];
            write_image_wire_in_bands_of::<true, _>(rgb, geometry, params, &writer, &mut want, 1)
                .unwrap();

            let (road_counts, snap, got) = if tasks == 1 {
                execution::on_caller(|| {
                    let (b_all, b_twin, b_copy) = (
                        patch_grid_probe::f32_count(),
                        patch_grid_probe::f32_twin_count(),
                        patch_grid_probe::f32_copy_count(),
                    );
                    let (snap, out) = with_wire_band_stats(&F32_STATS, || {
                        let mut out = vec![0xA5u8; len];
                        write_image_wire_in_bands(rgb, geometry, params, &writer, &mut out, tasks)
                            .unwrap();
                        out
                    });
                    (
                        Some((
                            patch_grid_probe::f32_count() - b_all,
                            patch_grid_probe::f32_twin_count() - b_twin,
                            patch_grid_probe::f32_copy_count() - b_copy,
                        )),
                        snap,
                        out,
                    )
                })
            } else {
                // `patch_grid_probe` road counters are thread-local so pool tasks are tallied by
                // `WireBandStats::fused_calls` while twin/copy selection is pinned at `tasks == 1`.
                let (snap, out) = with_wire_band_stats(&F32_STATS, || {
                    let mut out = vec![0xA5u8; len];
                    write_image_wire_in_bands(rgb, geometry, params, &writer, &mut out, tasks)
                        .unwrap();
                    out
                });
                (None, snap, out)
            };

            assert_same_bytes(
                &got,
                &want,
                &format!("GLM f32 parity {w}x{h} tasks={tasks}"),
            );
            let plane_bytes = params.patch * params.patch * writer.element_size();
            let chan_bytes = params.temporal * plane_bytes;
            for (idx, ch) in got.chunks_exact(chan_bytes).enumerate() {
                assert_same_bytes(
                    &ch[..plane_bytes],
                    &ch[plane_bytes..],
                    &format!("GLM f32 twin mismatch {w}x{h} tasks={tasks} ch={idx}"),
                );
            }
            let expect_fused_blocks = if can_dispatch && has_full {
                full_br * full_bc
            } else {
                0
            };
            assert_eq!(
                snap.fused_blocks, expect_fused_blocks,
                "GLM f32 fused blocks {w}x{h} tasks={tasks}"
            );
            let expect_calls = if !can_dispatch || !has_full {
                0
            } else if tasks <= 1 {
                if full_br == block_rows && full_bc == block_cols {
                    1
                } else {
                    full_br
                }
            } else {
                let blocks = block_rows * block_cols;
                let band_blocks = block_band_size(blocks, tasks);
                if full_br == block_rows && full_bc == block_cols {
                    blocks.div_ceil(band_blocks)
                } else {
                    let mut calls = 0usize;
                    let mut start = 0usize;
                    while start < blocks {
                        let mut rem = (blocks - start).min(band_blocks);
                        let mut br = start / block_cols;
                        let mut c0 = start % block_cols;
                        while rem > 0 && br < full_br {
                            let seg = (block_cols - c0).min(rem);
                            if c0 < (c0 + seg).min(full_bc) {
                                calls += 1;
                            }
                            rem -= seg;
                            br += 1;
                            c0 = 0;
                        }
                        start += band_blocks;
                    }
                    calls
                }
            };
            assert_eq!(
                snap.fused_calls, expect_calls,
                "GLM f32 fused calls {w}x{h} tasks={tasks}"
            );
            if let Some((probe_calls, twin_calls, copy_calls)) = road_counts {
                assert_eq!(
                    probe_calls, expect_calls,
                    "GLM f32 probe calls {w}x{h} tasks=1"
                );
                let expect_twin = len <= F32_TWIN_MAX_WIRE_BYTES;
                assert_eq!(
                    twin_calls,
                    if expect_twin { expect_calls } else { 0 },
                    "GLM f32 twin road calls {w}x{h} wire={len}"
                );
                assert_eq!(
                    copy_calls,
                    if expect_twin { 0 } else { expect_calls },
                    "GLM f32 copy road calls {w}x{h} wire={len}"
                );
                if w == 757 && h == 896 {
                    assert_eq!(len, 16_859_136);
                    assert_eq!(
                        (twin_calls, copy_calls),
                        if can_dispatch { (0, 32) } else { (0, 0) },
                        "757x896 padded above 16 MiB must use copy road on AVX2 and fall back otherwise"
                    );
                }
            } else if w == 336 && h == 252 && tasks == 8 && can_dispatch {
                assert_eq!(
                    (snap.tasks, snap.max_task_blocks, snap.fused_calls),
                    (8, 14, 8),
                    "GLM f32 aligned 336x252 tasks=8 split"
                );
            }
        }

        for (label, merge, w, h) in [
            ("merge1_14x14", 1usize, 14u32, 14u32),
            ("merge1_45x31", 1, 45, 31),
            ("merge3_42x42", 3, 42, 42),
            ("merge3_45x43", 3, 45, 43),
        ] {
            let mcfg = PreProcessorConfig::from_json(&format!(
                r#"{{"do_resize":true,"patch_size":14,"merge_size":{merge},"temporal_patch_size":2,"patch_expand_factor":1,"min_pixels":1,"max_pixels":4194304}}"#
            ))
            .unwrap();
            let p = Glm53FlashProcessor::from_config_for(&mcfg, Modality::Image).unwrap();
            let img = crate::test_support::lcg_rgb_image(w, h, w + h * 7);
            let want = p
                .preprocess(&[&img])
                .unwrap()
                .encoder_input
                .into_bytes_as(EncoderDtype::Float32)
                .unwrap();
            let (calls, got) = execution::on_caller(|| {
                let before = patch_grid_probe::f32_count();
                let out = p
                    .preprocess_wire(&[&img], EncoderDtype::Float32)
                    .unwrap()
                    .unwrap()
                    .encoder_input
                    .into_bytes_as(EncoderDtype::Float32)
                    .unwrap();
                (patch_grid_probe::f32_count() - before, out)
            });
            assert_same_bytes(&got, &want, &format!("GLM f32 {label} parity"));
            assert_eq!(calls > 0, can_dispatch, "GLM f32 {label} dispatch");
        }

        let small = crate::test_support::lcg_rgb_image(112, 112, 43);
        let (params, geometry) = proc.image_geometry(112, 112).unwrap();
        let rgb = small.as_rgb8().unwrap().as_raw();
        let table = proc.pixels.norm.table_f32();
        let table_writer = WireWriter::of_table(&table, EncoderDtype::Float32).unwrap();
        let len = canvas_elements(params, geometry).unwrap() * table_writer.element_size();
        let mut want_tbl = vec![0x5Au8; len];
        write_image_wire_in_bands_of::<true, _>(
            rgb,
            geometry,
            params,
            &table_writer,
            &mut want_tbl,
            1,
        )
        .unwrap();
        let (tbl_calls, got_tbl) = execution::on_caller(|| {
            let before = patch_grid_probe::f32_count();
            let mut out = vec![0xA5u8; len];
            write_image_wire_in_bands(rgb, geometry, params, &table_writer, &mut out, 1).unwrap();
            (patch_grid_probe::f32_count() - before, out)
        });
        assert_eq!(tbl_calls, 0, "table-only f32 writer must fall back");
        assert_same_bytes(&got_tbl, &want_tbl, "table-only f32 bytes mismatch");

        for (label, json, side) in [
            (
                "temporal_1",
                r#"{"do_resize":false,"patch_size":14,"merge_size":2,"temporal_patch_size":1,"patch_expand_factor":1,"min_pixels":1,"max_pixels":4194304}"#,
                56u32,
            ),
            (
                "patch_12",
                r#"{"do_resize":false,"patch_size":12,"merge_size":2,"temporal_patch_size":2,"patch_expand_factor":1,"min_pixels":1,"max_pixels":4194304}"#,
                48u32,
            ),
        ] {
            let fcfg = PreProcessorConfig::from_json(json).unwrap();
            let p = Glm53FlashProcessor::from_config_for(&fcfg, Modality::Image).unwrap();
            let img = crate::test_support::lcg_rgb_image(side, side, 61);
            let want = p
                .preprocess(&[&img])
                .unwrap()
                .encoder_input
                .into_bytes_as(EncoderDtype::Float32)
                .unwrap();
            let (calls, got) = execution::on_caller(|| {
                let before = patch_grid_probe::f32_count();
                let out = p
                    .preprocess_wire(&[&img], EncoderDtype::Float32)
                    .unwrap()
                    .unwrap()
                    .encoder_input
                    .into_bytes_as(EncoderDtype::Float32)
                    .unwrap();
                (patch_grid_probe::f32_count() - before, out)
            });
            assert_eq!(calls, 0, "GLM f32 {label} must fall back");
            assert_same_bytes(&got, &want, &format!("GLM f32 {label} bytes mismatch"));
        }
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    #[test]
    fn glm53_fused_band_writer_declines_without_avx2_before_spawning_or_writing() {
        use crate::pixel_convert::patch_grid_probe;

        let proc = Glm53FlashProcessor::new();
        patch_grid_probe::without_avx2(|| {
            let no_avx_f32 = WireWriter::new(&proc.pixels.norm, EncoderDtype::Float32).unwrap();
            let no_avx_bf16 = WireWriter::new(&proc.pixels.norm, EncoderDtype::BFloat16).unwrap();
            assert!(no_avx_f32.f32_formula().is_none());
            assert!(no_avx_bf16.bf16_affine_params().is_none());
        });
        let f32_writer = WireWriter::new(&proc.pixels.norm, EncoderDtype::Float32).unwrap();
        let bf16_writer = WireWriter::new(&proc.pixels.norm, EncoderDtype::BFloat16).unwrap();
        let Some(formula) = f32_writer.f32_formula() else {
            return;
        };
        let Some(affine) = bf16_writer.bf16_affine_params() else {
            return;
        };
        static NO_AVX2_STATS: WireBandStats = WireBandStats::new();

        for (w, h, tasks) in [(112u32, 112u32, 1usize), (225, 197, 1), (225, 197, 4)] {
            let image = crate::test_support::lcg_rgb_image(w, h, w * 19 + h);
            let (params, geometry) = proc.image_geometry(w, h).unwrap();
            let (grid_h, grid_w) = params.patch_grid(geometry);
            let rgb = image.as_rgb8().unwrap().as_raw();

            let f32_len = grid_h * grid_w * params.features() * f32_writer.element_size();
            let before_f32 = patch_grid_probe::f32_count();
            let (snap_f32, (wrote_f32, out_f32)) = with_wire_band_stats(&NO_AVX2_STATS, || {
                patch_grid_probe::without_avx2(|| {
                    let mut out = vec![0xA5u8; f32_len];
                    let wrote = try_write_image_wire_f32_fused(
                        rgb,
                        geometry,
                        params,
                        &f32_writer,
                        &mut out,
                        tasks,
                        formula,
                    )
                    .unwrap();
                    (wrote, out)
                })
            });
            assert!(!wrote_f32, "f32 fused must decline without AVX2");
            assert_eq!(patch_grid_probe::f32_count() - before_f32, 0);
            assert_eq!(snap_f32.tasks, 0, "f32 must spawn 0 tasks without AVX2");
            assert_eq!(snap_f32.edge_blocks, 0, "f32 must write 0 edge blocks");
            assert_eq!(snap_f32.fused_blocks, 0, "f32 must write 0 fused blocks");
            assert_eq!(snap_f32.fused_calls, 0, "f32 must make 0 fused calls");
            assert!(
                out_f32.iter().all(|&b| b == 0xA5),
                "f32 must leave band untouched without AVX2"
            );

            let bf16_len = grid_h * grid_w * params.features() * bf16_writer.element_size();
            let before_bf16 = patch_grid_probe::count();
            let (snap_bf16, (wrote_bf16, out_bf16)) = with_wire_band_stats(&NO_AVX2_STATS, || {
                patch_grid_probe::without_avx2(|| {
                    let mut out = vec![0xA5u8; bf16_len];
                    let wrote = try_write_image_wire_bf16_fused(
                        rgb,
                        geometry,
                        params,
                        &bf16_writer,
                        &mut out,
                        tasks,
                        affine,
                    )
                    .unwrap();
                    (wrote, out)
                })
            });
            assert!(!wrote_bf16, "bf16 fused must decline without AVX2");
            assert_eq!(patch_grid_probe::count() - before_bf16, 0);
            assert_eq!(snap_bf16.tasks, 0, "bf16 must spawn 0 tasks without AVX2");
            assert_eq!(snap_bf16.edge_blocks, 0, "bf16 must write 0 edge blocks");
            assert_eq!(snap_bf16.fused_blocks, 0, "bf16 must write 0 fused blocks");
            assert_eq!(snap_bf16.fused_calls, 0, "bf16 must make 0 fused calls");
            assert!(
                out_bf16.iter().all(|&b| b == 0xA5),
                "bf16 must leave band untouched without AVX2"
            );
        }

        let padded = crate::test_support::lcg_rgb_image(225, 197, 83);
        let (params, geometry) = proc.image_geometry(225, 197).unwrap();
        let (grid_h, grid_w) = params.patch_grid(geometry);
        let rgb = padded.as_rgb8().unwrap().as_raw();
        for (label, writer) in [("f32", &f32_writer), ("bf16", &bf16_writer)] {
            let len = grid_h * grid_w * params.features() * writer.element_size();
            let mut want = vec![0x5Au8; len];
            write_image_wire_in_bands_of::<true, _>(rgb, geometry, params, writer, &mut want, 1)
                .unwrap();
            let (snap, got) = with_wire_band_stats(&NO_AVX2_STATS, || {
                patch_grid_probe::without_avx2(|| {
                    let mut out = vec![0xA5u8; len];
                    write_image_wire_in_bands(rgb, geometry, params, writer, &mut out, 4).unwrap();
                    out
                })
            });
            crate::test_support::assert_same_bytes(
                &got,
                &want,
                &format!("{label} fallback parity without AVX2"),
            );
            assert_eq!(snap.fused_calls, 0, "{label} fused calls without AVX2");
            assert_eq!(snap.fused_blocks, 0, "{label} fused blocks without AVX2");
            assert_eq!(snap.edge_blocks, 0, "{label} edge blocks without AVX2");
            assert_eq!(snap.tasks, 4, "{label} only fallback tasks without AVX2");
        }
    }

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
