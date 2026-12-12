//! GLM-5.3-Flash image and video preprocessing.

use std::borrow::Cow;

use image::{imageops::FilterType, DynamicImage, GenericImageView};
use ndarray::Array2;

use super::qwen_vl_base::pixel_norm;
use crate::{
    buffer_pool,
    encoder_inputs::{EncoderDtype, EncoderInput, ModelSpecificValue, PixelNorm},
    types::{Modality, RgbFrameRef},
    vision::{
        preprocessor_config::PreProcessorConfig,
        processor::{
            reserve_video_buffer, PreprocessedEncoderInputs, VideoBuffer, VideoClipOptions,
            VisionPreProcessor,
        },
        rgb_runs::RgbSplitter,
        transforms::{
            buffer_over_decoder_limit, pil_to_filter, resize_bicubic_torch_aa_rgb,
            resize_rgb_bytes, rgb_bytes, round_half_to_even, TransformError, TENSOR_PIXEL_BYTES,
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
        let triple = |values: &Option<Vec<f64>>, default| {
            values
                .as_ref()
                .filter(|values| values.len() >= 3)
                .map(|values| [values[0], values[1], values[2]])
                .unwrap_or(default)
        };
        Ok(Self {
            patch,
            merge,
            temporal,
            factor,
            min_pixels,
            max_pixels,
            mean: triple(&config.image_mean, PreProcessorConfig::CLIP_MEAN),
            std: triple(&config.image_std, PreProcessorConfig::CLIP_STD),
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
            // The budget search aligns its canvas; an unresized canvas is the
            // source itself, the request's geometry, as the reference's patch
            // reshape refuses it.
            let message = format!(
                "GLM canvas {target_h}x{target_w} is not aligned to the configured factor {}",
                self.factor
            );
            return Err(if do_resize {
                shape(message)
            } else {
                TransformError::UnsupportedGeometry(message)
            });
        }
        // The canvas is held to the allocation limit of the image decoder by
        // the largest buffer it becomes, the float patch tensor: an image is
        // laid over the whole temporal patch, a video frame once. A pixel
        // budget that plans past it is refused here, before any buffer is
        // built.
        let layers = if is_video { 1 } else { self.temporal as u64 };
        let over_limit = |(height, width): (usize, usize)| {
            buffer_over_decoder_limit(
                width as u64,
                height as u64,
                TENSOR_PIXEL_BYTES.saturating_mul(layers),
            )
        };
        if let Some((bytes, limit)) = over_limit(geometry.target) {
            let refusal = format!(
                "GLM canvas {target_h}x{target_w} lays a float tensor of {bytes} bytes, above the {limit} bytes the image decoder admits for one decoded image"
            );
            // A budget whose canvas passes the limit for a 1x1 source, its
            // smallest, admits no source: the config's error. Under any other
            // the source is too large.
            let admits_none = self
                .geometry(frames, 1, 1)
                .is_ok_and(|least| over_limit(least.target).is_some());
            return Err(if admits_none {
                shape(refusal)
            } else {
                TransformError::UnsupportedGeometry(refusal)
            });
        }
        Ok(geometry)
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
                return Err(TransformError::UnsupportedGeometry(format!(
                    "GLM max_pixels={} is smaller than one aligned patch for {frames} frames",
                    self.max_pixels
                )));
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
            return Err(TransformError::UnsupportedGeometry(format!(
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
    norm.table_f32()
        .iter()
        .flatten()
        .all(|value| value.is_finite())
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
    let resized = if filter == FilterType::CatmullRom {
        resize_bicubic_torch_aa_rgb(
            raw.as_ref(),
            source_w,
            source_h,
            content_w as u32,
            content_h as u32,
        )?
    } else {
        resize_rgb_bytes(
            raw.as_ref(),
            source_w,
            source_h,
            content_w as u32,
            content_h as u32,
            filter,
        )?
    };
    Ok(Cow::Owned(resized.into_raw()))
}

/// Append resized RGB frames to `values` as merged patch rows with temporal
/// padding; a `values` with no allocation yet takes a pooled buffer first.
/// After an error `values` holds a partial append.
fn encode<F: RgbSource>(
    frames: &[F],
    budget_frames: usize,
    params: Params,
    pixels: &Pixels,
    values: &mut Vec<u8>,
    is_video: bool,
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
        is_video,
        source_size.1 as usize,
        source_size.0 as usize,
    )?;
    let (height, width) = geometry.target;
    let (content_h, content_w) = geometry.content;
    let (grid_h, grid_w) = (height / params.patch, width / params.patch);
    let grid_t = frames.len().div_ceil(params.temporal);
    let count = product(&[grid_t, grid_h, grid_w], "GLM patch count")?;
    let features = product(
        &[3, params.temporal, params.patch, params.patch],
        "GLM features",
    )?;
    let expected = product(&[count, features], "GLM patch output size")?;
    if is_video {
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
    if values.capacity() == 0 {
        *values = buffer_pool::take_empty(expected).map_err(refused)?;
    }
    values.try_reserve_exact(expected).map_err(refused)?;
    // Write bounded row slices rather than growing the Vec for each pixel.
    let written = values.len();
    values.resize(written + expected, 0);
    let mut remaining = &mut values[written..];
    let norm = pixels.norm;
    let filter = pixels.filter;
    let merged_patch = params.merge * params.patch;
    let splitter = RgbSplitter::detect();
    // One channel of a patch holds its plane once per frame of the temporal patch.
    let plane = params.patch * params.patch;
    let channel = params.temporal * plane;

    for temporal_index in 0..grid_t {
        let start = temporal_index * params.temporal;
        let end = (start + params.temporal).min(frames.len());
        let prepared = frames[start..end]
            .iter()
            .map(|frame| prepare(frame, geometry, filter, do_resize))
            .collect::<Result<Vec<_>, _>>()?;
        TransformError::if_empty(&prepared)?;
        for patch_row in 0..grid_h / params.merge {
            for patch_col in 0..grid_w / params.merge {
                let (y0, x0) = (patch_row * merged_patch, patch_col * merged_patch);
                for merge_h in 0..params.merge {
                    for merge_w in 0..params.merge {
                        let (patch, rest) = remaining.split_at_mut(3 * channel);
                        remaining = rest;
                        let (red, rest) = patch.split_at_mut(channel);
                        let (green, blue) = rest.split_at_mut(channel);
                        // The canvas past the content is zero bytes, which
                        // `values` holds there already.
                        let top = y0 + merge_h * params.patch;
                        let left = (x0 + merge_w * params.patch).min(content_w);
                        let run = (content_w - left).min(params.patch);
                        let rows = content_h.saturating_sub(top).min(params.patch);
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
        tokens: count / (params.merge * params.merge),
    })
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
    let patches = encode(frames, frames.len(), params, pixels, &mut values, true)?;
    let fps = clip.sample_fps;
    if !fps.is_finite() || fps <= 0.0 {
        return Err(shape(format!("GLM video fps must be positive, got {fps}")));
    }
    let (grid_t, grid_h, grid_w) = patches.grid;
    let features = 3 * params.temporal * params.patch * params.patch;
    let tensor = Array2::from_shape_vec((patches.count, features), values)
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

fn rgb_len(width: usize, height: usize) -> Result<usize, TransformError> {
    product(&[width, height, 3], "GLM RGB byte length")
}

fn product(values: &[usize], label: &str) -> Result<usize, TransformError> {
    values
        .iter()
        .try_fold(1usize, |total, value| total.checked_mul(*value))
        .ok_or_else(|| shape(format!("{label} overflow")))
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
        Ok(Self {
            modality,
            params,
            pixels,
        })
    }

    /// The same padded canvas used by encoding, without allocating pixels.
    fn image_elements(&self, width: u32, height: u32) -> Result<usize, TransformError> {
        let params = self.params_for(Modality::Image)?;
        let geometry = params.input_geometry(
            self.pixels.do_resize,
            params.temporal,
            false,
            height as usize,
            width as usize,
        )?;
        product(
            &[geometry.target.0, geometry.target.1, 3, params.temporal],
            "GLM image tensor elements",
        )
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
        let mut grids = Vec::with_capacity(images.len() * 3);
        let mut counts = Vec::with_capacity(images.len());
        let mut tokens = Vec::with_capacity(images.len());
        for image in images {
            let patches = encode(
                std::slice::from_ref(*image),
                params.temporal,
                params,
                &self.pixels,
                &mut values,
                false,
            )?;
            grids.extend([
                patches.grid.0 as i64,
                patches.grid.1 as i64,
                patches.grid.2 as i64,
            ]);
            counts.push(patches.count as i64);
            tokens.push(patches.tokens);
        }
        let features = 3 * params.temporal * params.patch * params.patch;
        let total = values.len() / features;
        let tensor = Array2::from_shape_vec((total, features), values)
            .map_err(|error| shape(format!("failed to build GLM image patches: {error}")))?;
        Ok(PreprocessedEncoderInputs::new(
            EncoderInput::bytes(tensor, norm),
            tokens,
            images
                .iter()
                .copied()
                .map(GenericImageView::dimensions)
                .collect(),
        )
        .with_extra(
            "image_grid_thw",
            ModelSpecificValue::int_2d(grids, images.len(), 3),
        )
        .with_extra("patches_per_image", ModelSpecificValue::int_1d(counts)))
    }

    /// The shared batch cache also reprocesses mixed hit/miss batches. Give
    /// that path wire storage directly so it can retain the newly seen images.
    fn preprocess_wire(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        if self.modality != Modality::Image || dtype != EncoderDtype::BFloat16 {
            return None;
        }
        Some(self.preprocess(images).and_then(|mut output| {
            let dimensions = output.encoder_input.shape().to_vec();
            let bytes = output.encoder_input.into_bytes_as(dtype).map_err(shape)?;
            output.encoder_input =
                EncoderInput::wire(bytes, dtype, dimensions, self.pixels.norm).map_err(shape)?;
            Ok(output)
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
        let params = self.params_for(Modality::Image)?;
        let geometry = params.input_geometry(
            self.pixels.do_resize,
            params.temporal,
            false,
            height as usize,
            width as usize,
        )?;
        Ok(
            geometry.target.0 / params.patch * (geometry.target.1 / params.patch)
                / (params.merge * params.merge),
        )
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
                .preprocess_wire(&refs, EncoderDtype::Float32)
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
                encode(&clip, count, params, &pixels, &mut values, true).unwrap();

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
            let error = plan(height, width).unwrap_err();
            assert!(
                matches!(&error, TransformError::UnsupportedGeometry(message) if message.contains(&format!(
                    "GLM aspect ratio must be below 200:1, got {height}x{width}"
                ))),
                "{error:?}"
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
        let error = params.geometry(params.temporal, 1, 250).unwrap_err();
        assert!(
            matches!(&error, TransformError::UnsupportedGeometry(message)
                if message.contains("GLM aspect ratio must be below 200:1, got 1x250")),
            "{error:?}"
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

    /// A budget of one temporal patch of one aligned patch takes two frames;
    /// four are the clip's own excess.
    #[test]
    fn a_clip_over_the_budget_at_one_aligned_patch_is_the_requests_geometry() {
        let mut budget = config(MAX_IMAGE_TOKENS);
        budget.min_pixels = Some(1);
        budget.max_pixels = Some(28 * 28 * 2);
        let params = Params::from_config(&budget, true).unwrap();
        assert!(params.geometry(2, 28, 28).is_ok());
        assert!(matches!(
            params.geometry(4, 28, 28),
            Err(TransformError::UnsupportedGeometry(_))
        ));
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
        // With resizing on, such a budget builds no processor: a config error.
        assert!(matches!(
            Glm53FlashProcessor::from_config_for(&tiny, Modality::Image),
            Err(TransformError::ShapeError(message)) if message.contains("aligned patch")
        ));

        // do_resize=false hands the canvas alignment burden to the caller: an
        // unaligned image is the request's geometry.
        let mut no_resize = config(MAX_IMAGE_TOKENS);
        no_resize.do_resize = Some(false);
        let unaligned = DynamicImage::ImageRgb8(RgbImage::from_pixel(30, 30, Rgb([1, 2, 3])));
        let no_resize = Glm53FlashProcessor::from_config_for(&no_resize, Modality::Image).unwrap();
        let err = no_resize.preprocess(&[&unaligned]).unwrap_err();
        assert!(
            matches!(&err, TransformError::UnsupportedGeometry(message) if message.contains("not aligned")),
            "{err:?}"
        );
        // The size-only count takes the same source canvas as the encode.
        assert_eq!(no_resize.calculate_num_tokens(56, 56).unwrap(), 4);
        assert!(matches!(
            no_resize.calculate_num_tokens(30, 30),
            Err(TransformError::UnsupportedGeometry(_))
        ));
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
        assert!(matches!(
            processor.calculate_num_tokens(640, 480),
            Err(TransformError::ShapeError(_))
        ));
        // A config that plans within the limit reads as before.
        let within = Glm53FlashProcessor::new();
        assert!(within.calculate_num_tokens(640, 480).is_ok());
    }

    /// The video budget GLM-5.3-Flash ships (240,000 tokens) serves an
    /// ordinary clip and plans two frames of 6720x6720 past the limit: the
    /// request's geometry. The plan alone is read, no buffer is built.
    #[test]
    fn a_frame_too_large_for_the_shipped_video_budget_is_the_requests_geometry() {
        let params = Params::from_config(&config(240_000), true).unwrap();
        assert!(params.input_geometry(true, 2, true, 480, 640).is_ok());
        assert!(matches!(
            params.input_geometry(true, 2, true, 6_720, 6_720),
            Err(TransformError::UnsupportedGeometry(message)) if message.contains("541900800 bytes")
        ));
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
        // The canvas is the request's own: its geometry is refused.
        assert!(matches!(
            params.input_geometry(false, params.temporal, false, 5_600, 5_600),
            Err(TransformError::UnsupportedGeometry(_))
        ));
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
}
