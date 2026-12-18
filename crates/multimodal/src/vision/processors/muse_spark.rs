//! Muse Spark image and video preprocessing.
//!
//! The family's reference image and video processors share one pipeline:
//! the image (or every frame of a clip) is resized to the patch grid whose
//! aspect ratio is closest to the input's under a merged-token cap
//! (`smart_resize`), with the torchvision `uint8` antialiased Lanczos
//! resample; the bytes are rescaled and normalized in one fused step; and the
//! pixels are laid out as flat patch rows of `temporal x channel x patch x
//! patch` values, the image repeated on every temporal slot, a clip's frames
//! paired up with the last frame repeated to fill the final pair. The engine
//! reads the rows with one `[t, h, w]` grid per item and merges `merge_size²`
//! neighbouring patches into one token, so an item costs `t * h * w /
//! merge_size²` tokens.
//!
//! Every parameter comes from the checkpoint's processor config (its
//! `image_processor` section for images, `video_processor` for clips):
//! `patch_size`, `merge_size`, `temporal_patch_size`, `max_image_tokens`
//! (images) or `max_video_frame_tokens` (each frame of a clip), the mean, std
//! and rescale factor. Absent values take the reference classes' defaults.
//!
//! The patch rows are produced as the image's own bytes with their
//! normalization ([`EncoderInput::U8`]), so the destination's dtype is written
//! once at serialization and a cached item serves every destination.

use std::collections::TryReserveError;

use image::DynamicImage;
use ndarray::Array2;

use super::qwen_vl_base::pixel_norm;
use crate::{
    buffer_pool,
    encoder_inputs::{
        EncoderDtype, EncoderInput, ModelSpecificValue, PixelNorm, PreprocessedEncoderInputs,
    },
    types::RgbFrameRef,
    vision::{
        preprocessor_config::PreProcessorConfig,
        processor::{VideoClipOptions, VisionPreProcessor},
        rgb_runs::{self, RgbSplitter},
        transforms::{resize_lanczos_torch_aa_rgb_bytes, rgb_bytes, ClipBicubic, TransformError},
    },
};

/// Spatial patch size of the reference image and video processors.
pub(crate) const DEFAULT_PATCH_SIZE: usize = 14;
/// Patches merged into one token along each spatial axis.
pub(crate) const DEFAULT_MERGE_SIZE: usize = 2;
/// Frames per temporal patch.
pub(crate) const DEFAULT_TEMPORAL_PATCH_SIZE: usize = 2;
/// The reference image processor's merged-token cap per image.
pub(crate) const DEFAULT_MAX_IMAGE_TOKENS: usize = 4096;
/// The reference video processor class's merged-token cap per frame; the
/// released checkpoints raise it in their processor config.
pub(crate) const DEFAULT_MAX_VIDEO_FRAME_TOKENS: usize = 144;
/// Normalization mean of the family.
pub(crate) const MUSE_SPARK_MEAN: [f64; 3] = [0.5, 0.5, 0.5];
/// Normalization std of the family.
pub(crate) const MUSE_SPARK_STD: [f64; 3] = [0.5, 0.5, 0.5];

const CHANNELS: usize = 3;

/// The processor's view of one preprocessor config.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MuseSparkVisionSettings {
    pub patch_size: usize,
    pub merge_size: usize,
    pub temporal_patch_size: usize,
    /// Merged-token cap: per image for an image config, per frame for a
    /// video config.
    pub max_tokens: usize,
}

impl MuseSparkVisionSettings {
    /// The settings of an image config: the cap is `max_image_tokens`.
    pub(crate) fn for_images(config: &PreProcessorConfig) -> Self {
        Self::read(
            config,
            Self::cap(config, "max_image_tokens").unwrap_or(DEFAULT_MAX_IMAGE_TOKENS),
        )
    }

    /// The settings of a video config: the cap is `max_video_frame_tokens`,
    /// applied to every frame.
    pub(crate) fn for_video(config: &PreProcessorConfig) -> Self {
        Self::read(
            config,
            Self::cap(config, "max_video_frame_tokens").unwrap_or(DEFAULT_MAX_VIDEO_FRAME_TOKENS),
        )
    }

    /// A cap of `config`, read by the rule of
    /// [`PreProcessorConfig::extra_usize`]: a non-negative integer, also one
    /// written as an integral float (`256.0`), which the reference classes
    /// take as the number. A value the rule cannot read reads as an absent
    /// key does: the class default applies.
    fn cap(config: &PreProcessorConfig, key: &str) -> Option<usize> {
        config.extra_usize(key).ok().flatten()
    }

    fn read(config: &PreProcessorConfig, max_tokens: usize) -> Self {
        Self {
            patch_size: config.get_patch_size(DEFAULT_PATCH_SIZE).max(1),
            merge_size: config.merge_size.unwrap_or(DEFAULT_MERGE_SIZE).max(1),
            temporal_patch_size: config
                .temporal_patch_size
                .unwrap_or(DEFAULT_TEMPORAL_PATCH_SIZE)
                .max(1),
            max_tokens: max_tokens.max(1),
        }
    }

    /// Pixels per merged token along each axis.
    fn factor(&self) -> usize {
        self.patch_size * self.merge_size
    }

    /// Values in one patch row: `temporal x channel x patch x patch`.
    fn patch_features(&self) -> usize {
        self.temporal_patch_size * CHANNELS * self.patch_size * self.patch_size
    }

    /// The resize target of a `height` x `width` input and the patch grid
    /// behind it. A grid past the token cap is refused: the reference falls
    /// back to the uncapped ideal grid where no rounding of it fits the cap.
    fn plan(&self, height: usize, width: usize) -> Result<ResizePlan, TransformError> {
        if height == 0 || width == 0 {
            return Err(TransformError::ShapeError(format!(
                "Muse Spark cannot resize an empty {width}x{height} image"
            )));
        }
        let (grid_rows, grid_cols) =
            smart_resize_grid(height, width, self.factor(), self.max_tokens);
        let tokens = grid_rows.saturating_mul(grid_cols);
        if tokens > self.max_tokens {
            return Err(TransformError::ShapeError(format!(
                "Muse Spark cannot fit a {width}x{height} input under its cap of {} merged tokens: its grid holds {tokens}",
                self.max_tokens
            )));
        }
        Ok(ResizePlan {
            height: grid_rows * self.factor(),
            width: grid_cols * self.factor(),
            grid_h: grid_rows * self.merge_size,
            grid_w: grid_cols * self.merge_size,
            tokens,
        })
    }
}

/// One item's resize target and patch grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ResizePlan {
    /// Resized height in pixels.
    pub height: usize,
    /// Resized width in pixels.
    pub width: usize,
    /// Patch rows (`h` of the grid).
    pub grid_h: usize,
    /// Patch columns (`w` of the grid).
    pub grid_w: usize,
    /// Merged tokens per temporal group.
    pub tokens: usize,
}

/// The reference `smart_resize`, in merged-token units: the grid of
/// `factor`-pixel cells (rows, columns) whose aspect ratio is closest to the
/// input's among the floor/ceil roundings of the ideal grid, under
/// `max_tokens` cells. The ideal grid is the input divided by `factor`,
/// shrunk by the square root of the excess when it is over the cap.
///
/// The reference builds its candidates as `list(set(product(...)))` and takes
/// the first one of minimal distortion; the set's iteration order, decided by
/// CPython's hash table, is reproduced here because near-square inputs have
/// two grids of identical distortion. `max_tokens / ratio` is raised to `0.5`
/// through the C library's `pow`, as the interpreter does.
pub(crate) fn smart_resize_grid(
    height: usize,
    width: usize,
    factor: usize,
    max_tokens: usize,
) -> (usize, usize) {
    let factor = factor.max(1) as f64;
    let mut ideal_h = height as f64 / factor;
    let mut ideal_w = width as f64 / factor;
    let ratio = if ideal_h > 0.0 {
        ideal_w / ideal_h
    } else {
        1.0
    };
    if ideal_h * ideal_w > max_tokens as f64 {
        ideal_h = (max_tokens as f64 / ratio).powf(0.5);
        ideal_w = ideal_h * ratio;
    }
    let product = [
        (ideal_h.floor() as usize, ideal_w.floor() as usize),
        (ideal_h.floor() as usize, ideal_w.ceil() as usize),
        (ideal_h.ceil() as usize, ideal_w.floor() as usize),
        (ideal_h.ceil() as usize, ideal_w.ceil() as usize),
    ];
    let aspect = height as f64 / width as f64;
    let mut best: Option<(f64, usize, usize)> = None;
    for (rows, cols) in cpython_set_order(&product) {
        if rows < 1 || cols < 1 || rows.saturating_mul(cols) > max_tokens {
            continue;
        }
        let distortion = (rows as f64 / cols as f64 - aspect).abs();
        if best.is_none_or(|(current, _, _)| distortion < current) {
            best = Some((distortion, rows, cols));
        }
    }
    match best {
        Some((_, rows, cols)) => (rows, cols),
        // The reference's fallback: the ideal grid rounded half to even, at
        // least one cell each way.
        None => (
            (python_round(ideal_h) as usize).max(1),
            (python_round(ideal_w) as usize).max(1),
        ),
    }
}

/// Python's `round(x)`: half to even.
fn python_round(x: f64) -> f64 {
    x.round_ties_even()
}

/// CPython's hash of a 2-tuple of small non-negative ints (3.8 and later:
/// the xxHash-style combine in `tuplehash`).
fn cpython_pair_hash(a: usize, b: usize) -> u64 {
    const XXPRIME_1: u64 = 11_400_714_785_074_694_791;
    const XXPRIME_2: u64 = 14_029_467_366_897_019_727;
    const XXPRIME_5: u64 = 2_870_177_450_012_600_261;
    let mut acc = XXPRIME_5;
    for lane in [a as u64, b as u64] {
        acc = acc
            .wrapping_add(lane.wrapping_mul(XXPRIME_2))
            .rotate_left(31)
            .wrapping_mul(XXPRIME_1);
    }
    acc = acc.wrapping_add(2 ^ (XXPRIME_5 ^ 3_527_539));
    if acc == u64::MAX {
        1_546_275_796
    } else {
        acc
    }
}

/// Iteration order of `set(items)` in CPython for at most four distinct
/// pairs: an 8-slot table, home slot `hash & 7`, on collision
/// `i = i * 5 + 1 + (perturb >>= 5)`, read back in slot order.
fn cpython_set_order(items: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut table: [Option<(usize, usize)>; 8] = [None; 8];
    for &item in items {
        if table.contains(&Some(item)) {
            continue;
        }
        let hash = cpython_pair_hash(item.0, item.1);
        let mut slot = (hash & 7) as usize;
        let mut perturb = hash;
        while table[slot].is_some() {
            perturb >>= 5;
            slot = ((slot as u64)
                .wrapping_mul(5)
                .wrapping_add(1)
                .wrapping_add(perturb)
                & 7) as usize;
        }
        table[slot] = Some(item);
    }
    table.iter().flatten().copied().collect()
}

/// A decoded frame as interleaved RGB bytes, the way the reference loader
/// hands the image to the processor (Pillow's `convert("RGB")`: an alpha
/// channel is dropped and every pixel keeps its stored colour, 16-bit
/// greyscale is clipped to 255).
fn pil_rgb_bytes(image: &DynamicImage) -> (usize, usize, std::borrow::Cow<'_, [u8]>) {
    match image {
        DynamicImage::ImageLuma16(wide) => {
            let (width, height) = wide.dimensions();
            let mut out = Vec::with_capacity(width as usize * height as usize * CHANNELS);
            // The container may be longer than the image's samples.
            for &sample in &wide.as_raw()[..width as usize * height as usize] {
                let value = sample.min(255) as u8;
                out.extend_from_slice(&[value, value, value]);
            }
            (
                width as usize,
                height as usize,
                std::borrow::Cow::Owned(out),
            )
        }
        other => rgb_bytes(other),
    }
}

/// One frame of `plan.width` x `plan.height` interleaved RGB bytes.
struct Frame<'a> {
    data: std::borrow::Cow<'a, [u8]>,
}

/// `data` (`width` x `height` interleaved RGB) at the plan's size: the
/// reference's Lanczos resample, or the bytes themselves when the size
/// already matches (the reference's resize is the identity then).
fn resized_frame<'a>(
    data: std::borrow::Cow<'a, [u8]>,
    width: usize,
    height: usize,
    plan: ResizePlan,
    do_resize: bool,
) -> Result<Frame<'a>, TransformError> {
    if width == plan.width && height == plan.height {
        return Ok(Frame { data });
    }
    if !do_resize {
        return Err(TransformError::ShapeError(format!(
            "Muse Spark needs {}x{} pixels for its patch grid, got {width}x{height} with resizing off",
            plan.width, plan.height
        )));
    }
    let resized = resize_lanczos_torch_aa_rgb_bytes(
        &data,
        width as u32,
        height as u32,
        plan.width as u32,
        plan.height as u32,
    )?;
    Ok(Frame {
        data: std::borrow::Cow::Owned(resized),
    })
}

/// Lay `frames` (one temporal group, up to `temporal_patch_size` frames of
/// `plan.width` x `plan.height` interleaved RGB; the last repeated for the
/// slots the group did not fill) out as patch rows into `out`, which must
/// hold `grid_h * grid_w * patch_features` bytes: for every patch its
/// temporal slots, each slot its channels, each channel the patch's rows.
/// Every patch line is written straight from the interleaved bytes of its
/// frame, with no channel plane in between; a frame that fills several slots
/// is written into the first and the row duplicated from there.
fn patchify_group(
    frames: &[&[u8]],
    plan: ResizePlan,
    settings: MuseSparkVisionSettings,
    out: &mut [u8],
) {
    let patch = settings.patch_size;
    let channel_block = patch * patch;
    let slot_block = CHANNELS * channel_block;
    let features = settings.patch_features();
    debug_assert_eq!(out.len(), plan.grid_h * plan.grid_w * features);
    debug_assert!(!frames.is_empty());
    debug_assert!(frames
        .iter()
        .all(|frame| frame.len() == plan.width * plan.height * CHANNELS));
    let width = plan.width;
    let splitter = RgbSplitter::detect();
    for (row_index, row) in out.chunks_exact_mut(features).enumerate() {
        let patch_row = row_index / plan.grid_w;
        let patch_col = row_index % plan.grid_w;
        let top = patch_row * patch;
        let left = patch_col * patch;
        for temporal in 0..settings.temporal_patch_size {
            let slot = &mut row[temporal * slot_block..(temporal + 1) * slot_block];
            match frames.get(temporal) {
                Some(frame) => {
                    let (red, rest) = slot.split_at_mut(channel_block);
                    let (green, blue) = rest.split_at_mut(channel_block);
                    let first = (top * width + left) * CHANNELS;
                    if (rgb_runs::SHORT_RUN..rgb_runs::WHOLE_RUN).contains(&patch) {
                        // Pass the rest of the frame so 14-pixel rows with 48 bytes
                        // remaining run a single 16-pixel vector step per row.
                        splitter.split_rows_short(&frame[first..], width, red, green, blue, patch);
                    } else if patch >= rgb_runs::WHOLE_RUN {
                        let end = ((top + patch - 1) * width + left + patch) * CHANNELS;
                        splitter.split_rows(&frame[first..end], width, red, green, blue, patch);
                    } else {
                        for (y, ((r, g), b)) in red
                            .chunks_exact_mut(patch)
                            .zip(green.chunks_exact_mut(patch))
                            .zip(blue.chunks_exact_mut(patch))
                            .enumerate()
                        {
                            let start = ((top + y) * width + left) * CHANNELS;
                            splitter.split(&frame[start..start + patch * CHANNELS], r, g, b);
                        }
                    }
                }
                None => {
                    // The last frame fills the remaining slots: the slot just
                    // written is the one to repeat.
                    let previous = temporal - 1;
                    let (before, rest) = row.split_at_mut(temporal * slot_block);
                    rest[..slot_block].copy_from_slice(
                        &before[previous * slot_block..(previous + 1) * slot_block],
                    );
                }
            }
        }
    }
}

/// Byte length of one resized RGB frame for `plan`.
fn frame_byte_len(plan: ResizePlan) -> Result<usize, TransformError> {
    plan.width
        .checked_mul(plan.height)
        .and_then(|pixels| pixels.checked_mul(CHANNELS))
        .ok_or_else(|| TransformError::ShapeError("Muse Spark resized frame size overflow".into()))
}

/// The request's error for a patch output that cannot be reserved.
fn refused(error: TryReserveError) -> TransformError {
    TransformError::ReserveRefused(format!("cannot reserve Muse Spark patch output: {error}"))
}

/// The request's error for a resized-frame buffer that cannot be reserved.
fn refused_frame(error: TryReserveError) -> TransformError {
    TransformError::ReserveRefused(format!("cannot reserve Muse Spark resized frame: {error}"))
}

/// Muse Spark image and video processor.
#[derive(Debug, Clone, Copy)]
pub struct MuseSparkVisionProcessor {
    image: MuseSparkVisionSettings,
    video: MuseSparkVisionSettings,
    do_resize: bool,
    norm: PixelNorm,
}

impl Default for MuseSparkVisionProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl MuseSparkVisionProcessor {
    /// The processor of the default preprocessor config.
    pub fn new() -> Self {
        Self::from_preprocessor_config(&PreProcessorConfig::default())
    }

    /// Resolve the image and video settings, the resize switch and the
    /// normalization of `config` once.
    pub(crate) fn from_preprocessor_config(config: &PreProcessorConfig) -> Self {
        let image = MuseSparkVisionSettings::for_images(config);
        Self {
            image,
            video: MuseSparkVisionSettings::for_video(config),
            do_resize: config.do_resize.unwrap_or(true),
            norm: Self::norm(config, &image),
        }
    }

    fn norm(config: &PreProcessorConfig, settings: &MuseSparkVisionSettings) -> PixelNorm {
        // Channel `c` owns the `c`-th block of `patch x patch` values of every
        // temporal slot: the blocks cycle through the channels along the row.
        pixel_norm(
            config,
            MUSE_SPARK_MEAN,
            MUSE_SPARK_STD,
            settings.patch_size * settings.patch_size,
        )
    }

    fn preprocess_frames<'a, I>(
        &self,
        frames: I,
        count: usize,
        uniform_sizes: bool,
    ) -> Result<PreprocessedEncoderInputs, TransformError>
    where
        I: Iterator<Item = (usize, usize, std::borrow::Cow<'a, [u8]>)>,
    {
        if count == 0 {
            return Err(TransformError::EmptyBatch);
        }
        let settings = self.video;
        let do_resize = self.do_resize;
        let features = settings.patch_features();
        let temporal = settings.temporal_patch_size;
        let groups = count.div_ceil(temporal);
        let mut plan: Option<ResizePlan> = None;
        let mut shared: Option<ClipBicubic> = None;
        let mut slot_bufs: Vec<Vec<u8>> = Vec::new();
        let mut slot_count = 0usize;
        let mut original = (0u32, 0u32);
        let mut rows_per_group = 0;
        let mut out: Vec<u8> = Vec::new();
        let mut group: Vec<std::borrow::Cow<'a, [u8]>> = Vec::new();
        let mut written = 0;
        for (index, (width, height, data)) in frames.enumerate() {
            let plan = match plan {
                Some(plan) => plan,
                None => {
                    let first = settings.plan(height, width)?;
                    original = (width as u32, height as u32);
                    rows_per_group = first.grid_h.saturating_mul(first.grid_w);
                    out = buffer_pool::try_take(
                        groups
                            .saturating_mul(rows_per_group)
                            .saturating_mul(features),
                    )
                    .map_err(refused)?;
                    if do_resize && !uniform_sizes {
                        return Err(TransformError::InconsistentShapes);
                    }
                    if do_resize && (width, height) != (first.width, first.height) {
                        shared = ClipBicubic::torch_aa_lanczos(
                            count,
                            original,
                            (first.width as u32, first.height as u32),
                        );
                        if shared.is_some() {
                            slot_bufs = Vec::with_capacity(temporal.min(count));
                        }
                    }
                    plan = Some(first);
                    first
                }
            };
            if (width as u32, height as u32) != original {
                return Err(TransformError::InconsistentShapes);
            }
            let last_of_group = if let Some(kernels) = shared.as_ref() {
                let frame_bytes = frame_byte_len(plan)?;
                if slot_count == slot_bufs.len() {
                    let mut buf = Vec::new();
                    buf.try_reserve_exact(frame_bytes).map_err(refused_frame)?;
                    buf.resize(frame_bytes, 0);
                    slot_bufs.push(buf);
                }
                if !kernels.resize_into(
                    width as u32,
                    height as u32,
                    &data,
                    &mut slot_bufs[slot_count],
                ) {
                    let fallback = resized_frame(data, width, height, plan, do_resize)?;
                    slot_bufs[slot_count].copy_from_slice(&fallback.data);
                }
                slot_count += 1;
                slot_count == temporal || index + 1 == count
            } else {
                let frame = resized_frame(data, width, height, plan, do_resize)?;
                group.push(frame.data);
                group.len() == temporal || index + 1 == count
            };
            if last_of_group {
                let refs: Vec<&[u8]> = if shared.is_some() {
                    slot_bufs[..slot_count].iter().map(Vec::as_slice).collect()
                } else {
                    group.iter().map(AsRef::as_ref).collect()
                };
                let slice =
                    &mut out[written * rows_per_group * features..][..rows_per_group * features];
                patchify_group(&refs, plan, settings, slice);
                written += 1;
                slot_count = 0;
                group.clear();
            }
        }
        let plan = plan.ok_or(TransformError::EmptyBatch)?;
        let num_rows = groups * rows_per_group;
        let encoder_input = Array2::from_shape_vec((num_rows, features), out).map_err(|error| {
            TransformError::ShapeError(format!(
                "Muse Spark video encoder_input [{num_rows}, {features}]: {error}"
            ))
        })?;
        Ok(PreprocessedEncoderInputs::new(
            EncoderInput::bytes(encoder_input, self.norm),
            vec![groups * plan.tokens],
            vec![original],
        )
        .with_extra(
            "video_grid_thw",
            ModelSpecificValue::int_2d(
                vec![groups as i64, plan.grid_h as i64, plan.grid_w as i64],
                1,
                3,
            ),
        )
        .with_extra(
            "patches_per_video",
            ModelSpecificValue::int_1d(vec![num_rows as i64]),
        ))
    }
}

impl VisionPreProcessor for MuseSparkVisionProcessor {
    fn supports_per_image_preprocessing(&self) -> bool {
        // Every image is planned, resized and laid out on its own.
        true
    }

    /// Image rows are independent; video preprocessing never enters this cache.
    fn supports_bf16_batch_cache(&self) -> bool {
        true
    }

    /// Count the rows produced by the image planner before allocating pixels.
    fn image_input_elements(&self, width: u32, height: u32) -> Option<usize> {
        let plan = self.image.plan(height as usize, width as usize).ok()?;
        plan.grid_h
            .checked_mul(plan.grid_w)?
            .checked_mul(self.image.patch_features())
    }

    /// Return BF16 wire storage so mixed-batch recomputation can cache misses.
    fn preprocess_wire(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        if dtype != EncoderDtype::BFloat16 {
            return None;
        }
        Some(self.preprocess(images).and_then(|mut output| {
            let dimensions = output.encoder_input.shape().to_vec();
            let bytes = output
                .encoder_input
                .into_bytes_as(dtype)
                .map_err(TransformError::ShapeError)?;
            output.encoder_input = EncoderInput::wire(bytes, dtype, dimensions, self.norm)
                .map_err(TransformError::ShapeError)?;
            Ok(output)
        }))
    }

    fn emits_pixel_bytes(&self) -> bool {
        true
    }

    /// The reference loader hands the processor the image as stored, after
    /// Pillow's `convert("RGB")`; the conversion happens here.
    fn keeps_alpha(&self) -> bool {
        true
    }

    fn default_mean(&self) -> [f64; 3] {
        MUSE_SPARK_MEAN
    }

    fn default_std(&self) -> [f64; 3] {
        MUSE_SPARK_STD
    }

    fn preprocess(
        &self,
        images: &[&DynamicImage],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        TransformError::if_empty(images)?;
        let settings = self.image;
        let do_resize = self.do_resize;
        let features = settings.patch_features();
        let mut plans = Vec::with_capacity(images.len());
        let mut total_rows = 0usize;
        for image in images {
            let (width, height) = (image.width() as usize, image.height() as usize);
            let plan = settings.plan(height, width)?;
            total_rows = total_rows.saturating_add(plan.grid_h.saturating_mul(plan.grid_w));
            plans.push(plan);
        }
        let mut out =
            buffer_pool::try_take(total_rows.saturating_mul(features)).map_err(refused)?;
        let mut tokens = Vec::with_capacity(images.len());
        let mut sizes = Vec::with_capacity(images.len());
        let mut grids = Vec::with_capacity(images.len() * 3);
        let mut rows = Vec::with_capacity(images.len());
        let mut written = 0;
        let shared = if do_resize && images.len() > 1 {
            let (w0, h0) = (images[0].width(), images[0].height());
            let same_size = images
                .iter()
                .filter(|img| img.width() == w0 && img.height() == h0)
                .count();
            ClipBicubic::torch_aa_lanczos(
                same_size,
                (w0, h0),
                (plans[0].width as u32, plans[0].height as u32),
            )
        } else {
            None
        };
        let mut reuse_buf: Vec<u8> = Vec::new();
        for (image, plan) in images.iter().zip(&plans) {
            let (width, height, data) = pil_rgb_bytes(image);
            let item_rows = plan.grid_h * plan.grid_w;
            let dst = &mut out[written * features..][..item_rows * features];
            let reused = match shared
                .as_ref()
                .filter(|k| k.takes(width as u32, height as u32))
            {
                Some(kernels) => {
                    let frame_bytes = frame_byte_len(*plan)?;
                    if reuse_buf.len() != frame_bytes {
                        reuse_buf.clear();
                        reuse_buf
                            .try_reserve_exact(frame_bytes)
                            .map_err(refused_frame)?;
                        reuse_buf.resize(frame_bytes, 0);
                    }
                    kernels.resize_into(width as u32, height as u32, &data, &mut reuse_buf)
                }
                None => false,
            };
            if reused {
                patchify_group(&[&reuse_buf], *plan, settings, dst);
            } else {
                let frame = resized_frame(data, width, height, *plan, do_resize)?;
                patchify_group(&[&frame.data], *plan, settings, dst);
            }
            written += item_rows;
            tokens.push(plan.tokens);
            sizes.push((width as u32, height as u32));
            grids.extend([1, plan.grid_h as i64, plan.grid_w as i64]);
            rows.push(item_rows as i64);
        }
        let encoder_input =
            Array2::from_shape_vec((total_rows, features), out).map_err(|error| {
                TransformError::ShapeError(format!(
                    "Muse Spark image encoder_input [{total_rows}, {features}]: {error}"
                ))
            })?;
        Ok(PreprocessedEncoderInputs::new(
            EncoderInput::bytes(encoder_input, self.norm),
            tokens,
            sizes,
        )
        .with_extra(
            "image_grid_thw",
            ModelSpecificValue::int_2d(grids, images.len(), 3),
        )
        .with_extra("patches_per_image", ModelSpecificValue::int_1d(rows)))
    }

    fn preprocess_video(
        &self,
        frames: &[DynamicImage],
        _clip: &VideoClipOptions,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        let uniform_sizes = frames.first().is_none_or(|first| {
            let size = (first.width(), first.height());
            frames
                .iter()
                .all(|frame| (frame.width(), frame.height()) == size)
        });
        self.preprocess_frames(
            frames.iter().map(pil_rgb_bytes),
            frames.len(),
            uniform_sizes,
        )
    }

    fn preprocess_video_rgb(
        &self,
        frames: &[RgbFrameRef<'_>],
        _clip: &VideoClipOptions,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        for frame in frames {
            let expected = (frame.width as usize)
                .checked_mul(frame.height as usize)
                .and_then(|pixels| pixels.checked_mul(CHANNELS));
            if expected != Some(frame.data.len()) {
                return Err(TransformError::ShapeError(format!(
                    "Muse Spark RGB frame holds {} bytes for {}x{}",
                    frame.data.len(),
                    frame.width,
                    frame.height
                )));
            }
        }
        let uniform_sizes = frames.first().is_none_or(|first| {
            let size = (first.width, first.height);
            frames
                .iter()
                .all(|frame| (frame.width, frame.height) == size)
        });
        self.preprocess_frames(
            frames.iter().map(|frame| {
                (
                    frame.width as usize,
                    frame.height as usize,
                    std::borrow::Cow::Borrowed(frame.data),
                )
            }),
            frames.len(),
            uniform_sizes,
        )
    }

    fn calculate_num_tokens(&self, width: u32, height: u32) -> Result<usize, TransformError> {
        Ok(self.image.plan(height as usize, width as usize)?.tokens)
    }

    fn model_name(&self) -> &'static str {
        "muse_spark"
    }

    fn get_processed_size(&self) -> Option<(u32, u32)> {
        None
    }
}

#[cfg(test)]
mod tests {
    /// Cached slices must be exactly the same pixels and metadata as a batch,
    /// including different image sizes, repeated images and custom normalization.
    #[test]
    fn independent_images_and_size_estimates_match_the_batch() {
        use std::collections::HashMap;

        use image::{Rgb, RgbImage};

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
            let processor = MuseSparkVisionProcessor::from_preprocessor_config(&config);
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
        }
    }

    use image::{Rgb, RgbImage};

    use super::*;
    use crate::encoder_inputs::EncoderDtype;

    /// The released checkpoints' `processor_config.json` sections.
    const IMAGE_CONFIG: &str = r#"{
        "do_convert_rgb": true, "do_normalize": true, "do_rescale": true, "do_resize": true,
        "image_mean": [0.5, 0.5, 0.5], "image_processor_type": "MuseGlimmerImageProcessor",
        "image_std": [0.5, 0.5, 0.5], "max_image_tokens": 4096, "merge_size": 2,
        "patch_size": 14, "resample": 1, "rescale_factor": 0.00392156862745098,
        "temporal_patch_size": 2
    }"#;
    const VIDEO_CONFIG: &str = r#"{
        "do_convert_rgb": true, "do_normalize": true, "do_rescale": true, "do_resize": true,
        "do_sample_frames": true, "fps": 2.0, "frame_timestamp_format": "Time: {timestamp:.2f}s",
        "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "max_video_frame_tokens": 256,
        "merge_size": 2, "num_frames": 600, "patch_size": 14, "resample": 1,
        "rescale_factor": 0.00392156862745098, "return_metadata": true, "temporal_patch_size": 2,
        "video_processor_type": "MuseGlimmerVideoProcessor"
    }"#;

    fn image_config() -> PreProcessorConfig {
        PreProcessorConfig::from_json(IMAGE_CONFIG).unwrap()
    }

    fn video_config() -> PreProcessorConfig {
        PreProcessorConfig::from_json(VIDEO_CONFIG).unwrap()
    }

    fn solid(width: u32, height: u32, color: Rgb<u8>) -> DynamicImage {
        DynamicImage::ImageRgb8(RgbImage::from_pixel(width, height, color))
    }

    #[test]
    fn settings_come_from_the_processor_config() {
        let images = MuseSparkVisionSettings::for_images(&image_config());
        assert_eq!(
            images,
            MuseSparkVisionSettings {
                patch_size: 14,
                merge_size: 2,
                temporal_patch_size: 2,
                max_tokens: 4096,
            }
        );
        let video = MuseSparkVisionSettings::for_video(&video_config());
        assert_eq!(video.max_tokens, 256);
        // An empty config takes the reference classes' defaults.
        let defaults = MuseSparkVisionSettings::for_video(&PreProcessorConfig::default());
        assert_eq!(defaults.max_tokens, DEFAULT_MAX_VIDEO_FRAME_TOKENS);
        assert_eq!(
            MuseSparkVisionSettings::for_images(&PreProcessorConfig::default()).max_tokens,
            DEFAULT_MAX_IMAGE_TOKENS
        );
    }

    /// The reference classes take a cap written as an integral float as the
    /// number. Their patch grids: a 1000 x 700 image under `256.0` gets 26 x 38
    /// as under `256` (50 x 72 under the default cap); a 640 x 480 frame under
    /// `64.0` gets 14 x 18 as under `64` (20 x 26 under the default cap).
    #[test]
    fn a_cap_written_as_an_integral_float_reads_as_the_number() {
        let config = PreProcessorConfig::from_json(
            r#"{"max_image_tokens": 256.0, "max_video_frame_tokens": 64.0}"#,
        )
        .unwrap();
        let images = MuseSparkVisionSettings::for_images(&config);
        assert_eq!(images.max_tokens, 256);
        let plan = images.plan(700, 1000).unwrap();
        assert_eq!((plan.grid_h, plan.grid_w, plan.tokens), (26, 38, 247));
        let video = MuseSparkVisionSettings::for_video(&config);
        assert_eq!(video.max_tokens, 64);
        let plan = video.plan(480, 640).unwrap();
        assert_eq!((plan.grid_h, plan.grid_w, plan.tokens), (14, 18, 63));
        // The processor a request builds from that config counts the same grid.
        let processor = MuseSparkVisionProcessor::from_preprocessor_config(&config);
        assert_eq!(processor.calculate_num_tokens(1000, 700).unwrap(), 247);
    }

    /// Where no rounding of the ideal grid fits the token cap, the reference
    /// falls back to the ideal grid with no cap; the plan refuses that grid.
    /// A one-row strip at the two sides of the image cap and of the video
    /// frame cap, by the plan alone (no resize is built).
    #[test]
    fn a_grid_past_the_token_cap_is_refused() {
        let images = MuseSparkVisionSettings {
            patch_size: 14,
            merge_size: 2,
            temporal_patch_size: 2,
            max_tokens: 4096,
        };
        let video = MuseSparkVisionSettings {
            patch_size: 14,
            merge_size: 2,
            temporal_patch_size: 2,
            max_tokens: DEFAULT_MAX_VIDEO_FRAME_TOKENS,
        };
        for (settings, served, refused) in [(&images, 114_715, 114_716), (&video, 4_059, 4_060)] {
            let cap = settings.max_tokens;
            assert_eq!(settings.plan(1, served).unwrap().tokens, cap);
            assert_eq!(smart_resize_grid(1, refused, 28, cap), (1, cap + 1));
            let error = settings.plan(1, refused).unwrap_err().to_string();
            let expected = format!(
                "a {refused}x1 input under its cap of {cap} merged tokens: its grid holds {}",
                cap + 1
            );
            assert!(error.contains(&expected), "{error}");
        }
    }

    /// A cap the rule cannot read keeps the class default, as an absent key
    /// does: a fractional float, a string, a negative, a null.
    #[test]
    fn a_cap_that_is_no_whole_number_keeps_the_class_default() {
        for value in ["256.5", r#""256""#, "-1", "null"] {
            let config = PreProcessorConfig::from_json(&format!(
                r#"{{"max_image_tokens": {value}, "max_video_frame_tokens": {value}}}"#
            ))
            .unwrap();
            assert_eq!(
                MuseSparkVisionSettings::for_images(&config).max_tokens,
                DEFAULT_MAX_IMAGE_TOKENS,
                "{value}"
            );
            assert_eq!(
                MuseSparkVisionSettings::for_video(&config).max_tokens,
                DEFAULT_MAX_VIDEO_FRAME_TOKENS,
                "{value}"
            );
        }
    }

    /// Grids from the reference `smart_resize` (patch 28, cap 4096): inputs
    /// under the cap round each axis independently; a near-square input has
    /// two grids of equal distortion and the set order decides.
    #[test]
    fn smart_resize_matches_the_reference_grids() {
        for (height, width, want) in [
            (480, 640, (17, 23)),
            (426, 640, (15, 23)),
            (64, 64, (3, 3)),
            (1, 1, (1, 1)),
            (720, 1280, (26, 46)),
            (100, 60, (3, 2)),
            (61, 99, (2, 3)),
            (300, 200, (11, 7)),
            (130, 137, (4, 4)),
            (469, 463, (17, 17)),
            (655, 648, (23, 23)),
            (688, 698, (25, 25)),
            // Over the cap: the ideal grid shrinks to the budget.
            (4000, 4000, (64, 64)),
            (2000, 8000, (32, 128)),
        ] {
            assert_eq!(
                smart_resize_grid(height, width, 28, 4096),
                want,
                "{height}x{width}"
            );
        }
        // The per-frame cap of the released video config.
        for (height, width, want) in [
            (480, 640, (14, 18)),
            (426, 640, (13, 19)),
            (720, 1280, (12, 21)),
            (469, 463, (16, 16)),
            (2000, 8000, (8, 32)),
        ] {
            assert_eq!(
                smart_resize_grid(height, width, 28, 256),
                want,
                "{height}x{width} at 256"
            );
        }
    }

    #[test]
    fn cpython_pair_hash_matches_the_interpreter() {
        // `hash((a, b)) & (2**64 - 1)` from CPython 3.12.
        assert_eq!(cpython_pair_hash(1, 2), 14_896_688_948_223_909_699);
        assert_eq!(cpython_pair_hash(10, 7), 3_571_329_324_243_458_413);
        assert_eq!(cpython_pair_hash(11, 7), 9_023_120_593_223_478_337);
        assert_eq!(cpython_pair_hash(4, 4), 3_883_364_387_212_965_600);
        assert_eq!(cpython_pair_hash(5, 5), 2_283_807_709_307_846_243);
        // `list(set([(10, 7), (10, 8), (11, 7), (11, 8)]))` in CPython 3.12:
        // (11, 7) comes before (10, 7), which is why 300x200 resolves to an
        // 11-row grid although both grids distort the aspect equally.
        assert_eq!(
            cpython_set_order(&[(10, 7), (10, 8), (11, 7), (11, 8)]),
            vec![(11, 7), (11, 8), (10, 7), (10, 8)]
        );
    }

    #[test]
    fn image_rows_are_temporal_channel_row_column_and_normalized_in_f32() {
        let image = solid(28, 28, Rgb([255, 128, 0]));
        let output = MuseSparkVisionProcessor::from_preprocessor_config(&image_config())
            .preprocess(&[&image])
            .unwrap();
        assert_eq!(output.encoder_input.shape(), &[4, 1176]);
        assert_eq!(output.feature_token_counts, vec![1]);
        assert_eq!(output.item_sizes, vec![(28, 28)]);
        let values = output.encoder_input.as_f32().into_owned();
        let row = values.index_axis(ndarray::Axis(0), 0);
        let norm = |byte: f32| (byte - 127.5) / 127.5;
        assert_eq!(row[0], norm(255.0));
        assert_eq!(row[196], norm(128.0));
        assert_eq!(row[392], norm(0.0));
        // The second temporal slot repeats the image.
        assert_eq!(row[588], row[0]);
        assert_eq!(row[784], row[196]);
        assert!(matches!(
            output.model_specific.get("image_grid_thw"),
            Some(ModelSpecificValue::IntTensor { data, shape }) if data == &[1, 2, 2] && shape == &[1, 3]
        ));
        assert!(matches!(
            output.model_specific.get("patches_per_image"),
            Some(ModelSpecificValue::IntTensor { data, .. }) if data == &[4]
        ));
        // The bfloat16 wire rounds the same f32 values to nearest even.
        let wire = output.encoder_input.write_as(EncoderDtype::BFloat16);
        assert_eq!(wire.len(), 4 * 1176 * 2);
    }

    #[test]
    fn patches_follow_the_image_in_reading_order() {
        // 56x28: two patch columns, the left half red and the right half blue.
        let mut image = RgbImage::from_pixel(56, 28, Rgb([200, 0, 0]));
        for y in 0..28 {
            for x in 28..56 {
                image.put_pixel(x, y, Rgb([0, 0, 200]));
            }
        }
        let output = MuseSparkVisionProcessor::from_preprocessor_config(&image_config())
            .preprocess(&[&DynamicImage::ImageRgb8(image)])
            .unwrap();
        assert_eq!(output.encoder_input.shape(), &[8, 1176]);
        let values = output.encoder_input.as_f32().into_owned();
        // Rows are row-major over the patch grid: columns 0, 1 red then
        // columns 2, 3 blue, for each of the two patch rows.
        for (index, red) in [true, true, false, false, true, true, false, false]
            .into_iter()
            .enumerate()
        {
            let row = values.index_axis(ndarray::Axis(0), index);
            let (r, b) = (row[0], row[392]);
            if red {
                assert!(r > 0.0 && b < 0.0, "row {index}");
            } else {
                assert!(r < 0.0 && b > 0.0, "row {index}");
            }
        }
    }

    #[test]
    fn another_patch_size_keeps_the_reading_order() {
        // Patch 16 is not the released size, so its lines take the plain copy.
        // 64x32: four patch columns, the left half red and the right half blue.
        let image = RgbImage::from_fn(64, 32, |x, _| {
            Rgb(if x < 32 { [200, 0, 0] } else { [0, 0, 200] })
        });
        let config = PreProcessorConfig::from_json(r#"{"patch_size": 16}"#).unwrap();
        let output = MuseSparkVisionProcessor::from_preprocessor_config(&config)
            .preprocess(&[&DynamicImage::ImageRgb8(image)])
            .unwrap();
        assert_eq!(output.encoder_input.shape(), &[8, 1536]);
        let values = output.encoder_input.as_f32().into_owned();
        for index in 0..8 {
            // The end of the last patch line of the red and of the blue plane.
            let (r, b) = (values[[index, 255]], values[[index, 767]]);
            let red = index % 4 < 2;
            assert_eq!((r > 0.0, b > 0.0), (red, !red), "row {index}");
        }
    }

    /// Every value of every row is the byte of its own pixel and channel, at
    /// the released patch size (the fixed line) and at another (the plain
    /// copy): no pixel of the image equals its neighbours, so a line, a
    /// column or a channel out of place changes a value.
    #[test]
    fn every_value_of_a_row_is_the_byte_of_its_own_pixel() {
        let norm = |byte: u8| (f32::from(byte) - 127.5) / 127.5;
        let pixel = |x: u32, y: u32| {
            Rgb([
                ((x * 7 + y * 3) % 256) as u8,
                ((x * 5 + y * 11) % 256) as u8,
                ((x + y * 2) % 256) as u8,
            ])
        };
        for patch in [14_usize, 16] {
            // Four patch columns by two patch rows: the image keeps its size.
            let side = patch as u32;
            let image = RgbImage::from_fn(4 * side, 2 * side, pixel);
            let config =
                PreProcessorConfig::from_json(&format!(r#"{{"patch_size": {patch}}}"#)).unwrap();
            let output = MuseSparkVisionProcessor::from_preprocessor_config(&config)
                .preprocess(&[&DynamicImage::ImageRgb8(image)])
                .unwrap();
            let block = patch * patch;
            let features = 2 * CHANNELS * block;
            assert_eq!(output.encoder_input.shape(), &[8, features]);
            let values = output.encoder_input.as_f32().into_owned();
            for row in 0..8 {
                for index in 0..features {
                    // A row is its temporal slots (the image fills both), each
                    // slot its channels, each channel the lines of the patch.
                    let channel = index / block % CHANNELS;
                    let x = (row % 4 * patch + index % patch) as u32;
                    let y = (row / 4 * patch + index / patch % patch) as u32;
                    assert_eq!(
                        values[[row, index]],
                        norm(pixel(x, y)[channel]),
                        "patch {patch} row {row} value {index}"
                    );
                }
            }
        }
    }

    /// A 16-bit grey image in a container longer than its samples gives the
    /// bytes of the exact image.
    #[test]
    fn a_longer_container_gives_the_bytes_of_its_sixteen_bit_image() {
        let grey = |samples: Vec<u16>| {
            DynamicImage::ImageLuma16(image::ImageBuffer::from_raw(2, 2, samples).unwrap())
        };
        let exact = grey(vec![0, 100, 255, 300]);
        let longer = grey(vec![0, 100, 255, 300, 7, 7, 7]);
        assert_eq!(pil_rgb_bytes(&longer), pil_rgb_bytes(&exact));
    }

    #[test]
    fn alpha_is_dropped_and_sixteen_bit_grey_is_clipped_like_the_reference_loader() {
        let rgba = image::RgbaImage::from_pixel(28, 28, image::Rgba([10, 20, 30, 0]));
        let output = MuseSparkVisionProcessor::from_preprocessor_config(&image_config())
            .preprocess(&[&DynamicImage::ImageRgba8(rgba)])
            .unwrap();
        let values = output.encoder_input.as_f32().into_owned();
        let row = values.index_axis(ndarray::Axis(0), 0);
        assert_eq!(row[0], (10.0 - 127.5) / 127.5);
        assert_eq!(row[196], (20.0 - 127.5) / 127.5);

        let grey = image::ImageBuffer::<image::Luma<u16>, Vec<u16>>::from_pixel(
            28,
            28,
            image::Luma([300u16]),
        );
        let output = MuseSparkVisionProcessor::from_preprocessor_config(&image_config())
            .preprocess(&[&DynamicImage::ImageLuma16(grey)])
            .unwrap();
        let values = output.encoder_input.as_f32().into_owned();
        assert_eq!(values[[0, 0]], 1.0);
        let grey = image::ImageBuffer::<image::Luma<u16>, Vec<u16>>::from_pixel(
            28,
            28,
            image::Luma([100u16]),
        );
        let output = MuseSparkVisionProcessor::from_preprocessor_config(&image_config())
            .preprocess(&[&DynamicImage::ImageLuma16(grey)])
            .unwrap();
        let values = output.encoder_input.as_f32().into_owned();
        assert_eq!(values[[0, 0]], (100.0 - 127.5) / 127.5);
    }

    #[test]
    fn batched_images_equal_their_single_preprocesses() {
        let processor = MuseSparkVisionProcessor::from_preprocessor_config(&image_config());
        let a = solid(100, 60, Rgb([1, 2, 3]));
        let b = solid(61, 99, Rgb([250, 100, 7]));
        let batched = processor.preprocess(&[&a, &b]).unwrap();
        let single_a = processor.preprocess(&[&a]).unwrap();
        let single_b = processor.preprocess(&[&b]).unwrap();
        let rows_a = single_a.encoder_input.shape()[0];
        let rows_b = single_b.encoder_input.shape()[0];
        assert_eq!(batched.encoder_input.shape()[0], rows_a + rows_b);
        assert_eq!(
            batched.encoder_input.slice_axis0(0, rows_a).unwrap(),
            single_a.encoder_input
        );
        assert_eq!(
            batched.encoder_input.slice_axis0(rows_a, rows_b).unwrap(),
            single_b.encoder_input
        );
        assert_eq!(
            batched.feature_token_counts,
            vec![
                single_a.feature_token_counts[0],
                single_b.feature_token_counts[0]
            ]
        );
        assert_eq!(
            processor.calculate_num_tokens(100, 60).unwrap(),
            single_a.feature_token_counts[0]
        );
    }

    #[test]
    fn video_frames_pair_up_and_the_last_frame_fills_an_odd_group() {
        let processor = MuseSparkVisionProcessor::from_preprocessor_config(&video_config());
        let clip = VideoClipOptions::sampled_at(2.0);
        let frames: Vec<DynamicImage> = (0..3u8)
            .map(|value| solid(56, 28, Rgb([value * 50, 0, 0])))
            .collect();
        let output = processor.preprocess_video(&frames, &clip).unwrap();
        // 56x28 at patch 14 is a 2x4 grid: 8 rows per group, two groups.
        assert_eq!(output.encoder_input.shape(), &[16, 1176]);
        assert_eq!(output.feature_token_counts, vec![4]);
        assert!(matches!(
            output.model_specific.get("video_grid_thw"),
            Some(ModelSpecificValue::IntTensor { data, shape }) if data == &[2, 2, 4] && shape == &[1, 3]
        ));
        assert!(matches!(
            output.model_specific.get("patches_per_video"),
            Some(ModelSpecificValue::IntTensor { data, .. }) if data == &[16]
        ));
        let values = output.encoder_input.as_f32().into_owned();
        let norm = |byte: f32| (byte - 127.5) / 127.5;
        // Group 0: frames 0 and 1 in the two temporal slots.
        assert_eq!(values[[0, 0]], norm(0.0));
        assert_eq!(values[[0, 588]], norm(50.0));
        // Group 1: frame 2 repeated.
        assert_eq!(values[[8, 0]], norm(100.0));
        assert_eq!(values[[8, 588]], norm(100.0));

        let rgb: Vec<RgbImage> = frames.iter().map(DynamicImage::to_rgb8).collect();
        let refs: Vec<RgbFrameRef<'_>> = rgb
            .iter()
            .map(|frame| RgbFrameRef {
                width: frame.width(),
                height: frame.height(),
                data: frame.as_raw(),
            })
            .collect();
        let from_rgb = processor.preprocess_video_rgb(&refs, &clip).unwrap();
        assert_eq!(from_rgb.encoder_input, output.encoder_input);
        assert_eq!(from_rgb.feature_token_counts, output.feature_token_counts);
    }

    #[test]
    fn video_frames_resize_under_the_per_frame_cap() {
        let config = video_config();
        // 1280x720 under 256 tokens per frame: the reference grid is 12x21.
        let plan = MuseSparkVisionSettings::for_video(&config)
            .plan(720, 1280)
            .unwrap();
        assert_eq!((plan.grid_h, plan.grid_w, plan.tokens), (24, 42, 252));
        assert_eq!((plan.width, plan.height), (588, 336));
        // The same frame as an image gets the image cap instead.
        let plan = MuseSparkVisionSettings::for_images(&image_config())
            .plan(720, 1280)
            .unwrap();
        assert_eq!((plan.grid_h, plan.grid_w, plan.tokens), (52, 92, 1196));
    }

    /// A batch's and a clip's patch rows are buffers of the pool, and the only
    /// ones a run takes from it: with the rows written out, the pool holds
    /// their classes and nothing more, and the next run writes the same bytes
    /// into them.
    #[test]
    fn a_batch_and_a_clip_take_their_rows_alone_from_the_pool() {
        use crate::buffer_pool::{self, BufferPool};

        static BATCH: BufferPool = BufferPool::new();
        static CLIP: BufferPool = BufferPool::new();
        let frame = DynamicImage::ImageRgb8(RgbImage::from_fn(700, 700, |x, y| {
            Rgb([x as u8, y as u8, (x ^ y) as u8])
        }));
        let frames = [frame.clone(), frame.clone()];
        let image = MuseSparkVisionProcessor::from_preprocessor_config(&image_config());
        let video = MuseSparkVisionProcessor::from_preprocessor_config(&video_config());
        let clip = VideoClipOptions::sampled_at(2.0);
        let bytes = |output: Result<PreprocessedEncoderInputs, TransformError>| {
            output
                .unwrap()
                .encoder_input
                .into_bytes_as(EncoderDtype::Uint8)
                .unwrap()
        };
        let reused = |pool: &'static BufferPool, kept: usize, run: &dyn Fn() -> Vec<u8>| {
            buffer_pool::with_pool(pool, || {
                let first = run();
                assert_eq!(pool.held(), kept, "the buffers went back to their classes");
                assert!(run() == first, "the bytes differ on the reused buffers");
            });
        };
        // 700x700 keeps its size as an image: 2,940,000 bytes of rows, and no
        // channel plane of 490,000 bytes beside them.
        reused(&BATCH, 4 << 20, &|| bytes(image.preprocess(&[&frame])));
        // A clip's frame shrinks to 448x448: 1,204,224 bytes of rows.
        reused(&CLIP, 2 << 20, &|| {
            bytes(video.preprocess_video(&frames, &clip))
        });
    }

    #[test]
    fn empty_and_ragged_inputs_are_errors() {
        let images = MuseSparkVisionProcessor::from_preprocessor_config(&image_config());
        let videos = MuseSparkVisionProcessor::from_preprocessor_config(&video_config());
        let clip = VideoClipOptions::sampled_at(2.0);
        assert!(matches!(
            images.preprocess(&[]),
            Err(TransformError::EmptyBatch)
        ));
        assert!(matches!(
            videos.preprocess_video(&[], &clip),
            Err(TransformError::EmptyBatch)
        ));
        let frames = [solid(56, 28, Rgb([0; 3])), solid(28, 28, Rgb([0; 3]))];
        assert!(matches!(
            videos.preprocess_video(&frames, &clip),
            Err(TransformError::InconsistentShapes)
        ));
    }

    /// A patch row no allocation holds, then sizes `usize` cannot count (the
    /// patch grid of an image, the rows of a batch, the patch grid of a clip
    /// whose temporal width no frame list holds): each reads the refused
    /// reserve.
    #[test]
    fn a_patch_output_that_cannot_be_reserved_is_an_error() {
        let processor = |patch_size, merge_size| {
            let mut processor = MuseSparkVisionProcessor::new();
            processor.image.patch_size = patch_size;
            processor.image.merge_size = merge_size;
            processor.video = processor.image;
            processor.do_resize = false;
            processor
        };
        let half = usize::BITS / 2;
        let image = solid(1, 1, Rgb([0; 3]));
        let clip = VideoClipOptions::sampled_at(2.0);
        let mut long_groups = processor(1, 1 << half);
        long_groups.video.temporal_patch_size = 1 << (usize::BITS - 2);

        for result in [
            processor(1 << 30, 1).preprocess(&[&image]),
            processor(1, 1 << half).preprocess(&[&image]),
            processor(1, (1 << half) - 1).preprocess(&[&image; 2]),
            long_groups.preprocess_video(std::slice::from_ref(&image), &clip),
        ] {
            assert!(
                matches!(&result, Err(TransformError::ReserveRefused(message))
                    if message.starts_with("cannot reserve Muse Spark patch output: ")),
                "{result:?}"
            );
        }
    }

    fn reference_patchify(
        frames: &[&[u8]],
        plan: ResizePlan,
        settings: MuseSparkVisionSettings,
    ) -> Vec<u8> {
        let patch = settings.patch_size;
        let channel_block = patch * patch;
        let slot_block = CHANNELS * channel_block;
        let features = settings.patch_features();
        let mut out = vec![0u8; plan.grid_h * plan.grid_w * features];
        for (row_index, row) in out.chunks_exact_mut(features).enumerate() {
            let top = (row_index / plan.grid_w) * patch;
            let left = (row_index % plan.grid_w) * patch;
            for temporal in 0..settings.temporal_patch_size {
                let frame = frames[temporal.min(frames.len() - 1)];
                let slot = &mut row[temporal * slot_block..(temporal + 1) * slot_block];
                for y in 0..patch {
                    for x in 0..patch {
                        let base = ((top + y) * plan.width + left + x) * CHANNELS;
                        let offset = y * patch + x;
                        slot[offset] = frame[base];
                        slot[channel_block + offset] = frame[base + 1];
                        slot[2 * channel_block + offset] = frame[base + 2];
                    }
                }
            }
        }
        out
    }

    fn pattern_rgb(width: usize, height: usize, seed: u8) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(width * height * CHANNELS);
        for y in 0..height {
            for x in 0..width {
                bytes.push(((x * 7 + y * 3 + seed as usize * 19) & 0xff) as u8);
                bytes.push(((x * 5 + y * 11 + seed as usize * 31) & 0xff) as u8);
                bytes.push(((x * 13 + y * 2 + seed as usize * 43) & 0xff) as u8);
            }
        }
        bytes
    }

    /// Vectorized patch layout matches a scalar reference across patch widths
    /// and temporal groups, overwriting every byte of a poisoned output buffer.
    #[test]
    fn patchify_group_matches_scalar_reference_across_patch_sizes() {
        for patch in [1, 7, 8, 14, 15, 16, 20] {
            let grid_h = 2;
            let grid_w = 3;
            let plan = ResizePlan {
                width: grid_w * patch,
                height: grid_h * patch,
                grid_h,
                grid_w,
                tokens: grid_h * grid_w,
            };
            let f0 = pattern_rgb(plan.width, plan.height, 1);
            let f1 = pattern_rgb(plan.width, plan.height, 2);
            for temporal in [1, 2, 3] {
                let settings = MuseSparkVisionSettings {
                    patch_size: patch,
                    merge_size: 1,
                    temporal_patch_size: temporal,
                    max_tokens: 1024,
                };
                for frames in [&[f0.as_slice()][..], &[f0.as_slice(), f1.as_slice()][..]] {
                    let expected = reference_patchify(frames, plan, settings);
                    let mut actual = vec![0xA5u8; expected.len()];
                    let before = rgb_runs::split_counts();
                    patchify_group(frames, plan, settings, &mut actual);
                    let after = rgb_runs::split_counts();
                    let slots = grid_h * grid_w * frames.len().min(temporal);
                    let want_counts = if (rgb_runs::SHORT_RUN..rgb_runs::WHOLE_RUN).contains(&patch)
                    {
                        (slots, 0)
                    } else if patch >= rgb_runs::WHOLE_RUN {
                        (0, slots)
                    } else {
                        (0, 0)
                    };
                    assert_eq!(
                        (after.short - before.short, after.whole - before.whole),
                        want_counts,
                        "patch={patch} temporal={temporal} frames={}",
                        frames.len()
                    );
                    assert_eq!(
                        actual,
                        expected,
                        "patch={patch} temporal={temporal} frames={}",
                        frames.len()
                    );
                }
            }
        }
    }

    /// Shared clip kernels and reused frame buffers produce the same bytes as
    /// resizing each frame independently across odd and even frame counts.
    #[test]
    fn video_clip_shared_lanczos_and_reused_slots_match_per_frame_reference() {
        let processor = MuseSparkVisionProcessor::from_preprocessor_config(&video_config());
        let clip = VideoClipOptions::sampled_at(2.0);
        for (width, height) in [(640usize, 360usize), (317, 211)] {
            let plan = processor.video.plan(height, width).unwrap();
            for count in [1usize, 2, 3, 5, 6] {
                let raw: Vec<Vec<u8>> = (0..count)
                    .map(|i| pattern_rgb(width, height, i as u8 + 1))
                    .collect();
                let frames: Vec<RgbFrameRef<'_>> = raw
                    .iter()
                    .map(|data| RgbFrameRef {
                        width: width as u32,
                        height: height as u32,
                        data,
                    })
                    .collect();
                let actual = processor
                    .preprocess_video_rgb(&frames, &clip)
                    .unwrap()
                    .encoder_input
                    .into_bytes_as(EncoderDtype::Uint8)
                    .unwrap();
                let resized: Vec<Vec<u8>> = raw
                    .iter()
                    .map(|data| {
                        resize_lanczos_torch_aa_rgb_bytes(
                            data,
                            width as u32,
                            height as u32,
                            plan.width as u32,
                            plan.height as u32,
                        )
                        .unwrap()
                    })
                    .collect();
                let mut expected = Vec::with_capacity(actual.len());
                for chunk in resized.chunks(processor.video.temporal_patch_size) {
                    let refs: Vec<&[u8]> = chunk.iter().map(Vec::as_slice).collect();
                    expected.extend_from_slice(&reference_patchify(&refs, plan, processor.video));
                }
                assert_eq!(actual, expected, "{width}x{height} count={count}");
            }
        }
    }

    /// Same-size, mixed-size and identity-size image batches match calling
    /// `preprocess` on each image alone, byte for byte.
    #[test]
    fn still_image_batch_same_and_mixed_sizes_match_single_image() {
        let processor = MuseSparkVisionProcessor::from_preprocessor_config(&image_config());
        let make = |w: u32, h: u32, seed: u8| {
            let bytes = pattern_rgb(w as usize, h as usize, seed);
            DynamicImage::ImageRgb8(RgbImage::from_raw(w, h, bytes).unwrap())
        };
        let same = [make(640, 360, 1), make(640, 360, 2), make(640, 360, 3)];
        let mixed = [make(640, 360, 4), make(320, 240, 5), make(640, 360, 6)];
        let identity = [make(448, 448, 7), make(448, 448, 8)];
        for batch in [&same[..], &mixed[..], &identity[..]] {
            let refs: Vec<&DynamicImage> = batch.iter().collect();
            let got = processor
                .preprocess(&refs)
                .unwrap()
                .encoder_input
                .into_bytes_as(EncoderDtype::Uint8)
                .unwrap();
            let mut expected = Vec::new();
            for img in batch {
                let one = processor
                    .preprocess(&[img])
                    .unwrap()
                    .encoder_input
                    .into_bytes_as(EncoderDtype::Uint8)
                    .unwrap();
                expected.extend_from_slice(&one);
            }
            assert_eq!(got, expected);
        }
    }

    /// `ClipBicubic::torch_aa_lanczos` overwrites poisoned buffers completely
    /// and rejects mismatched frame sizes or slice lengths.
    #[test]
    fn clip_lanczos_resize_into_overwrites_poisoned_output_and_rejects_mismatches() {
        assert!(ClipBicubic::torch_aa_lanczos(1, (64, 48), (28, 28)).is_none());
        assert!(ClipBicubic::torch_aa_lanczos(3, (0, 48), (28, 28)).is_none());
        assert!(ClipBicubic::torch_aa_lanczos(3, (28, 28), (28, 28)).is_none());

        let kernels = ClipBicubic::torch_aa_lanczos(3, (64, 48), (28, 28));
        assert_eq!(kernels.is_some(), cfg!(target_arch = "x86_64"));
        let Some(kernels) = kernels else {
            return;
        };
        let src = pattern_rgb(64, 48, 9);
        let expected = resize_lanczos_torch_aa_rgb_bytes(&src, 64, 48, 28, 28).unwrap();
        let mut out = vec![0xA5u8; expected.len()];
        assert!(kernels.resize_into(64, 48, &src, &mut out));
        assert_eq!(out, expected);

        let mut untouched = vec![0x5Au8; expected.len()];
        assert!(!kernels.resize_into(32, 48, &src, &mut untouched));
        assert!(!kernels.resize_into(64, 48, &src[..src.len() - 3], &mut untouched));
        assert!(!kernels.resize_into(64, 48, &src, &mut untouched[..expected.len() - 1]));
        assert!(untouched.iter().all(|&b| b == 0x5A));
    }

    /// Ragged frame sizes and malformed byte slices still return errors when
    /// shared clip kernels are active.
    #[test]
    fn mixed_size_and_short_video_frames_fail_with_shared_kernels() {
        let processor = MuseSparkVisionProcessor::from_preprocessor_config(&video_config());
        let clip = VideoClipOptions::sampled_at(2.0);
        let a = pattern_rgb(640, 360, 1);
        let b = pattern_rgb(320, 240, 2);
        let ragged = [
            RgbFrameRef {
                width: 640,
                height: 360,
                data: &a,
            },
            RgbFrameRef {
                width: 640,
                height: 360,
                data: &a,
            },
            RgbFrameRef {
                width: 320,
                height: 240,
                data: &b,
            },
        ];
        assert!(matches!(
            processor.preprocess_video_rgb(&ragged, &clip),
            Err(TransformError::InconsistentShapes)
        ));
        let short = [
            RgbFrameRef {
                width: 640,
                height: 360,
                data: &a,
            },
            RgbFrameRef {
                width: 640,
                height: 360,
                data: &a[..a.len() - 3],
            },
        ];
        assert!(matches!(
            processor.preprocess_video_rgb(&short, &clip),
            Err(TransformError::ShapeError(_))
        ));
    }
    /// Pins that shared Lanczos kernels reject transposed `(h, w)` sources and
    /// match one-off resizing on transposed source and target pairs.
    #[test]
    fn transposed_source_and_target_pairs_match_one_off_lanczos() {
        // Direct kernel check: transposed (h, w) has equal area to (w, h) and must be rejected.
        if let Some(kernels) = ClipBicubic::torch_aa_lanczos(2, (64, 32), (28, 28)) {
            let src_t = pattern_rgb(32, 64, 17);
            let mut out = vec![0x5Au8; 28 * 28 * 3];
            assert!(!kernels.resize_into(32, 64, &src_t, &mut out));
            assert!(out.iter().all(|&b| b == 0x5A));
        }

        // Same source resized to transposed targets matches one-off resizing and stays distinct.
        let src = pattern_rgb(64, 48, 23);
        if let (Some(k_wide), Some(k_tall)) = (
            ClipBicubic::torch_aa_lanczos(2, (64, 48), (28, 14)),
            ClipBicubic::torch_aa_lanczos(2, (64, 48), (14, 28)),
        ) {
            let want_wide = resize_lanczos_torch_aa_rgb_bytes(&src, 64, 48, 28, 14).unwrap();
            let want_tall = resize_lanczos_torch_aa_rgb_bytes(&src, 64, 48, 14, 28).unwrap();
            let (mut got_wide, mut got_tall) =
                (vec![0xA5u8; want_wide.len()], vec![0xA5u8; want_tall.len()]);
            assert!(k_wide.resize_into(64, 48, &src, &mut got_wide));
            assert!(k_tall.resize_into(64, 48, &src, &mut got_tall));
            assert_eq!(got_wide, want_wide);
            assert_eq!(got_tall, want_tall);
            assert_ne!(got_wide, got_tall);
        }

        // Still-image batch: two (64, 32) images activate shared kernels; transposed (32, 64)
        // shares the same area and same square target, so it must fall back to one-off resizing.
        let processor = MuseSparkVisionProcessor::from_preprocessor_config(&video_config());
        let batch = [
            DynamicImage::ImageRgb8(RgbImage::from_raw(64, 32, pattern_rgb(64, 32, 3)).unwrap()),
            DynamicImage::ImageRgb8(RgbImage::from_raw(64, 32, pattern_rgb(64, 32, 5)).unwrap()),
            DynamicImage::ImageRgb8(RgbImage::from_raw(32, 64, pattern_rgb(32, 64, 7)).unwrap()),
        ];
        let refs: Vec<&DynamicImage> = batch.iter().collect();
        let got = processor
            .preprocess(&refs)
            .unwrap()
            .encoder_input
            .into_bytes_as(EncoderDtype::Uint8)
            .unwrap();
        let mut expected = Vec::new();
        for img in &batch {
            expected.extend_from_slice(
                &processor
                    .preprocess(&[img])
                    .unwrap()
                    .encoder_input
                    .into_bytes_as(EncoderDtype::Uint8)
                    .unwrap(),
            );
        }
        assert_eq!(got, expected);
    }

    /// Ragged clips refuse with `InconsistentShapes` while preserving `main`'s
    /// refusal order for empty, malformed, and zero-sided frames.
    #[test]
    fn ragged_video_clips_preserve_refusal_order() {
        let processor = MuseSparkVisionProcessor::from_preprocessor_config(&video_config());
        let clip = VideoClipOptions::sampled_at(2.0);
        let alt = pattern_rgb(321, 241, 1);

        // 2nd, 3rd, and last frame mismatched across both video entries.
        for (src, prefix_len) in [((643u32, 361u32), 1usize), ((645, 361), 2), ((647, 361), 4)] {
            let main_rgb = pattern_rgb(src.0 as usize, src.1 as usize, 3);
            let mut rgb_frames: Vec<RgbFrameRef<'_>> = (0..prefix_len)
                .map(|_| RgbFrameRef {
                    width: src.0,
                    height: src.1,
                    data: &main_rgb,
                })
                .collect();
            rgb_frames.push(RgbFrameRef {
                width: 321,
                height: 241,
                data: &alt,
            });
            assert!(matches!(
                processor.preprocess_video_rgb(&rgb_frames, &clip),
                Err(TransformError::InconsistentShapes)
            ));
            let mut dyn_frames: Vec<DynamicImage> = (0..prefix_len)
                .map(|_| {
                    DynamicImage::ImageRgb8(
                        RgbImage::from_raw(src.0, src.1, main_rgb.clone()).unwrap(),
                    )
                })
                .collect();
            dyn_frames.push(DynamicImage::ImageRgb8(
                RgbImage::from_raw(321, 241, alt.clone()).unwrap(),
            ));
            assert!(matches!(
                processor.preprocess_video(&dyn_frames, &clip),
                Err(TransformError::InconsistentShapes)
            ));
        }

        // Refusal order matches main: malformed frame 0 / zero side beat InconsistentShapes.
        let zero_and_alt = [
            RgbFrameRef {
                width: 0,
                height: 0,
                data: &[],
            },
            RgbFrameRef {
                width: 321,
                height: 241,
                data: &alt,
            },
        ];
        assert!(matches!(
            processor.preprocess_video_rgb(&zero_and_alt, &clip),
            Err(TransformError::ShapeError(_))
        ));
        let ragged_short = [
            RgbFrameRef {
                width: 643,
                height: 361,
                data: &alt,
            },
            RgbFrameRef {
                width: 321,
                height: 241,
                data: &alt,
            },
        ];
        assert!(matches!(
            processor.preprocess_video_rgb(&ragged_short, &clip),
            Err(TransformError::ShapeError(_))
        ));
        assert!(matches!(
            processor.preprocess_video_rgb(&[], &clip),
            Err(TransformError::EmptyBatch)
        ));
    }
    /// Wrapped `width * height * 3` dimensions must refuse with `ShapeError` before kernels.
    #[test]
    fn wrapped_rgb_dimensions_refuse_before_building_kernels() {
        let processor = MuseSparkVisionProcessor::from_preprocessor_config(&video_config());
        let clip = VideoClipOptions::sampled_at(2.0);
        // 3070130189 * 2002818875 * 3 wraps mod 2^64 to 509 in release builds.
        let payload = vec![0u8; 509];
        let wrapped = [
            RgbFrameRef {
                width: 3_070_130_189,
                height: 2_002_818_875,
                data: &payload,
            },
            RgbFrameRef {
                width: 3_070_130_189,
                height: 2_002_818_875,
                data: &payload,
            },
        ];
        let err = processor
            .preprocess_video_rgb(&wrapped, &clip)
            .expect_err("wrapped dimensions must fail");
        assert!(
            matches!(err, TransformError::ShapeError(ref msg) if msg.contains("509 bytes")),
            "expected ShapeError, got {err:?}"
        );
    }

    /// With `do_resize: false`, uniform off-grid and ragged clips keep `ShapeError`.
    #[test]
    fn resize_disabled_preserves_shape_error_for_uniform_and_ragged_inputs() {
        let config = PreProcessorConfig::from_json(r#"{"do_resize":false}"#).unwrap();
        let processor = MuseSparkVisionProcessor::from_preprocessor_config(&config);
        let clip = VideoClipOptions::sampled_at(2.0);
        let rgb_640 = pattern_rgb(640, 360, 1);
        let rgb_320 = pattern_rgb(320, 240, 2);
        let rgb_27 = pattern_rgb(27, 28, 3);
        let rgb_28 = pattern_rgb(28, 28, 4);
        let img_640 =
            DynamicImage::ImageRgb8(RgbImage::from_raw(640, 360, rgb_640.clone()).unwrap());
        let img_320 =
            DynamicImage::ImageRgb8(RgbImage::from_raw(320, 240, rgb_320.clone()).unwrap());
        let img_27 = DynamicImage::ImageRgb8(RgbImage::from_raw(27, 28, rgb_27.clone()).unwrap());
        let img_28 = DynamicImage::ImageRgb8(RgbImage::from_raw(28, 28, rgb_28.clone()).unwrap());

        let check_shape = |label: &str, res: Result<PreprocessedEncoderInputs, TransformError>| {
            let err = res.expect_err(label);
            assert!(
                matches!(err, TransformError::ShapeError(ref m) if m.contains("with resizing off")),
                "{label}: expected resize-off ShapeError, got {err:?}"
            );
        };

        check_shape(
            "image batch uniform off-grid",
            processor.preprocess(&[&img_640, &img_640]),
        );
        check_shape(
            "video dynamic uniform off-grid",
            processor.preprocess_video(&[img_640.clone(), img_640.clone()], &clip),
        );
        check_shape(
            "video rgb uniform off-grid",
            processor.preprocess_video_rgb(
                &[
                    RgbFrameRef {
                        width: 640,
                        height: 360,
                        data: &rgb_640,
                    },
                    RgbFrameRef {
                        width: 640,
                        height: 360,
                        data: &rgb_640,
                    },
                ],
                &clip,
            ),
        );
        check_shape(
            "video dynamic ragged 640x360 + 320x240",
            processor.preprocess_video(&[img_640, img_320], &clip),
        );
        check_shape(
            "video rgb ragged 640x360 + 320x240",
            processor.preprocess_video_rgb(
                &[
                    RgbFrameRef {
                        width: 640,
                        height: 360,
                        data: &rgb_640,
                    },
                    RgbFrameRef {
                        width: 320,
                        height: 240,
                        data: &rgb_320,
                    },
                ],
                &clip,
            ),
        );
        check_shape(
            "video dynamic ragged 27x28 + 28x28",
            processor.preprocess_video(&[img_27, img_28], &clip),
        );
        check_shape(
            "video rgb ragged 27x28 + 28x28",
            processor.preprocess_video_rgb(
                &[
                    RgbFrameRef {
                        width: 27,
                        height: 28,
                        data: &rgb_27,
                    },
                    RgbFrameRef {
                        width: 28,
                        height: 28,
                        data: &rgb_28,
                    },
                ],
                &clip,
            ),
        );
    }
}
