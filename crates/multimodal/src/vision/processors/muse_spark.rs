//! Muse Spark image and video preprocessing, matching the family's reference processors
//! (`smart_resize` grid, torchvision antialiased Lanczos, paired temporal patches).

use std::collections::TryReserveError;

use image::DynamicImage;
use ndarray::Array2;

use super::qwen_vl_base::pixel_norm;
use crate::{
    buffer_pool::{self, PooledFrame},
    encoder_inputs::{
        EncoderDtype, EncoderInput, ModelSpecificValue, PixelNorm, PreprocessedEncoderInputs,
    },
    pixel_convert::WireWriter,
    types::RgbFrameRef,
    vision::{
        execution,
        preprocessor_config::PreProcessorConfig,
        processor::{VideoClipOptions, VisionPreProcessor},
        rgb_runs::{self, RgbSplitter},
        transforms::{self, rgb_bytes, ClipBicubic, ClipResizeScratch, TransformError},
    },
};

/// One-pass `bfloat16` wire floor: below one pool class (`256 KiB`) that road measured about a
/// fifth slower in wall time on one thread despite fewer instructions, so a batch with a
/// smaller resized frame stays on `preprocess_with_plans`.
const ONE_PASS_WIRE_MIN_FRAME_BYTES: usize = buffer_pool::SMALLEST;

fn takes_one_pass_wire(plan: ResizePlan) -> bool {
    frame_byte_len(plan).is_ok_and(|bytes| bytes >= ONE_PASS_WIRE_MIN_FRAME_BYTES)
}

const STACK_PATCH_PIXELS: usize = 256;
/// Measured wire crossover: square images through 600 px (3.96 MiB) stay serial;
/// 640 px (4.75 MiB, level) and up split at grain 32.
pub(in crate::vision) const WIRE_PATCHES_SPLIT_MIN_BYTES: usize = 4 << 20;
/// Fine grain above the byte gate so >= 256 patches fill all 8 threads without a two-task valley.
pub(in crate::vision) const WIRE_PATCHES_GRAIN: usize = 32;

fn wire_split_tasks(wire_bytes: usize, rows: usize) -> usize {
    execution::task_count_above(
        WIRE_PATCHES_SPLIT_MIN_BYTES,
        wire_bytes,
        rows,
        WIRE_PATCHES_GRAIN,
    )
}

#[inline(always)]
fn split_patch(
    splitter: RgbSplitter,
    frame: &[u8],
    width: usize,
    (top, left): (usize, usize),
    patch: usize,
    [r_buf, g_buf, b_buf]: [&mut [u8]; 3],
) {
    let first = (top * width + left) * CHANNELS;
    if (rgb_runs::SHORT_RUN..rgb_runs::WHOLE_RUN).contains(&patch) {
        // Pass the rest of the frame so 14-pixel rows with 48 bytes
        // remaining run a single 16-pixel vector step per row.
        splitter.split_rows_short(&frame[first..], width, r_buf, g_buf, b_buf, patch);
    } else if patch >= rgb_runs::WHOLE_RUN {
        let end = ((top + patch - 1) * width + left + patch) * CHANNELS;
        splitter.split_rows(&frame[first..end], width, r_buf, g_buf, b_buf, patch);
    } else {
        for (y, ((r, g), b)) in r_buf
            .chunks_exact_mut(patch)
            .zip(g_buf.chunks_exact_mut(patch))
            .zip(b_buf.chunks_exact_mut(patch))
            .enumerate()
        {
            let start = ((top + y) * width + left) * CHANNELS;
            splitter.split(&frame[start..start + patch * CHANNELS], r, g, b);
        }
    }
}

fn reserve_patch_planes(channel_block: usize, tasks: usize) -> Result<Vec<u8>, TransformError> {
    if channel_block <= STACK_PATCH_PIXELS {
        return Ok(Vec::new());
    }
    let scratch_len = channel_block
        .checked_mul(CHANNELS)
        .and_then(|n| n.checked_mul(tasks.max(1)))
        .ok_or_else(|| {
            TransformError::ShapeError("Muse Spark patch planes size overflow".into())
        })?;
    let mut planes = Vec::new();
    planes.try_reserve_exact(scratch_len).map_err(|error| {
        TransformError::ReserveRefused(format!("cannot reserve Muse Spark patch planes: {error}"))
    })?;
    planes.resize(scratch_len, 0);
    Ok(planes)
}

fn patchify_image_wire(
    frame: &[u8],
    plan: ResizePlan,
    settings: MuseSparkVisionSettings,
    writer: &WireWriter,
    heap_rgb: &mut [u8],
    out: &mut [u8],
    tasks: usize,
) {
    let (patch, temporal, width) = (
        settings.patch_size,
        settings.temporal_patch_size,
        plan.width,
    );
    let channel_block = patch * patch;
    let chan_bytes = channel_block * writer.element_size();
    let slot_bytes = CHANNELS * chan_bytes;
    let row_bytes = temporal * slot_bytes;
    let rows = plan.grid_h * plan.grid_w;
    let wire_bytes = out.len();
    debug_assert_eq!(wire_bytes, rows * row_bytes);
    debug_assert_eq!(frame.len(), width * plan.height * CHANNELS);

    let splitter = RgbSplitter::detect();
    let scratch = if heap_rgb.is_empty() {
        heap_rgb
    } else {
        &mut heap_rgb[..CHANNELS * channel_block * tasks.max(1)]
    };
    execution::for_each_row_band(
        out,
        scratch,
        rows,
        row_bytes,
        tasks,
        |first_row, band, buf| {
            let mut stack = [0u8; CHANNELS * STACK_PATCH_PIXELS];
            let planes = if channel_block <= STACK_PATCH_PIXELS {
                &mut stack[..CHANNELS * channel_block]
            } else {
                buf
            };
            let (r_buf, rest) = planes.split_at_mut(channel_block);
            let (g_buf, b_buf) = rest.split_at_mut(channel_block);
            for (offset, row) in band.chunks_exact_mut(row_bytes).enumerate() {
                let row_index = first_row + offset;
                let origin = (
                    (row_index / plan.grid_w) * patch,
                    (row_index % plan.grid_w) * patch,
                );
                split_patch(splitter, frame, width, origin, patch, [r_buf, g_buf, b_buf]);
                let (slot0, rest_slots) = row.split_at_mut(slot_bytes);
                let (r0, rest0) = slot0.split_at_mut(chan_bytes);
                let (g0, b0) = rest0.split_at_mut(chan_bytes);
                if writer.uses_bf16_affine_twin(patch, temporal, wire_bytes) {
                    let (r1, rest1) = rest_slots.split_at_mut(chan_bytes);
                    let (g1, b1) = rest1.split_at_mut(chan_bytes);
                    writer.write_run_twin(r0, r1, r_buf, 0);
                    writer.write_run_twin(g0, g1, g_buf, 1);
                    writer.write_run_twin(b0, b1, b_buf, 2);
                } else {
                    writer.write_run(r0, r_buf, 0);
                    writer.write_run(g0, g_buf, 1);
                    writer.write_run(b0, b_buf, 2);
                    for slot in rest_slots.chunks_exact_mut(slot_bytes) {
                        slot.copy_from_slice(slot0);
                    }
                }
            }
        },
    );
}

pub(crate) const DEFAULT_PATCH_SIZE: usize = 14;
pub(crate) const DEFAULT_MERGE_SIZE: usize = 2;
pub(crate) const DEFAULT_TEMPORAL_PATCH_SIZE: usize = 2;
pub(crate) const DEFAULT_MAX_IMAGE_TOKENS: usize = 4096;
/// The reference video processor class's merged-token cap per frame; the
/// released checkpoints raise it in their processor config.
pub(crate) const DEFAULT_MAX_VIDEO_FRAME_TOKENS: usize = 144;
pub(crate) const MUSE_SPARK_MEAN: [f64; 3] = [0.5, 0.5, 0.5];
pub(crate) const MUSE_SPARK_STD: [f64; 3] = [0.5, 0.5, 0.5];

const CHANNELS: usize = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MuseSparkVisionSettings {
    pub patch_size: usize,
    pub merge_size: usize,
    pub temporal_patch_size: usize,
    /// Merged-token cap: per image for an image config, per frame for a video config.
    pub max_tokens: usize,
}

impl MuseSparkVisionSettings {
    pub(crate) fn for_images(config: &PreProcessorConfig) -> Self {
        Self::read(
            config,
            Self::cap(config, "max_image_tokens").unwrap_or(DEFAULT_MAX_IMAGE_TOKENS),
        )
    }

    pub(crate) fn for_video(config: &PreProcessorConfig) -> Self {
        Self::read(
            config,
            Self::cap(config, "max_video_frame_tokens").unwrap_or(DEFAULT_MAX_VIDEO_FRAME_TOKENS),
        )
    }

    /// A value `PreProcessorConfig::extra_usize` cannot read (it accepts an integral float like
    /// `256.0`) reads as an absent key: the class default applies.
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

    fn factor(&self) -> usize {
        self.patch_size * self.merge_size
    }

    fn patch_features(&self) -> usize {
        self.temporal_patch_size * CHANNELS * self.patch_size * self.patch_size
    }

    /// A grid past the token cap is refused: the reference falls back to the uncapped ideal grid
    /// where no rounding of it fits the cap.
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ResizePlan {
    pub height: usize,
    pub width: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    pub tokens: usize,
}

/// Reproduces CPython's `set` iteration order because near-square inputs have two grids of equal
/// distortion; `max_tokens / ratio` is raised to `0.5` through the C library's `pow`.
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

/// CPython `set` order for at most four pairs: an 8-slot table, home slot `hash & 7`, on collision
/// `i = i * 5 + 1 + (perturb >>= 5)`.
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

/// Matches Pillow's `convert("RGB")`: alpha is dropped and 16-bit greyscale is clipped to 255.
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

enum ResizedFrame<'a> {
    Plain(std::borrow::Cow<'a, [u8]>),
    #[cfg(target_arch = "x86_64")]
    Pooled(PooledFrame),
}

impl ResizedFrame<'_> {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Plain(data) => data,
            #[cfg(target_arch = "x86_64")]
            Self::Pooled(frame) => &frame.0,
        }
    }
}

fn resized_frame<'a>(
    data: std::borrow::Cow<'a, [u8]>,
    width: usize,
    height: usize,
    plan: ResizePlan,
    do_resize: bool,
    pooled: bool,
) -> Result<ResizedFrame<'a>, TransformError> {
    if width == plan.width && height == plan.height {
        return Ok(ResizedFrame::Plain(data));
    }
    if !do_resize {
        return Err(TransformError::ShapeError(format!(
            "Muse Spark needs {}x{} pixels for its patch grid, got {width}x{height} with resizing off",
            plan.width, plan.height
        )));
    }
    if pooled {
        #[cfg(target_arch = "x86_64")]
        {
            let _ = frame_byte_len(plan)?;
            return Ok(ResizedFrame::Pooled(
                transforms::resize_lanczos_torch_aa_rgb_pooled(
                    &data,
                    width as u32,
                    height as u32,
                    plan.width as u32,
                    plan.height as u32,
                )?,
            ));
        }
    }
    #[cfg(target_arch = "x86_64")]
    let resized = {
        let mut out = frame_buffer(plan)?;
        transforms::resize_lanczos_torch_aa_rgb_into(
            &data,
            width as u32,
            height as u32,
            plan.width as u32,
            plan.height as u32,
            &mut out,
        )?;
        out
    };
    #[cfg(not(target_arch = "x86_64"))]
    let resized = transforms::resize_lanczos_torch_aa_rgb_bytes(
        &data,
        width as u32,
        height as u32,
        plan.width as u32,
        plan.height as u32,
    )?;
    Ok(ResizedFrame::Plain(std::borrow::Cow::Owned(resized)))
}

/// `out` must hold `grid_h * grid_w * patch_features` bytes: for every patch its temporal slots,
/// each slot its channels, each channel the patch's rows.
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
                    split_patch(
                        splitter,
                        frame,
                        width,
                        (top, left),
                        patch,
                        [red, green, blue],
                    );
                }
                None => {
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

fn frame_byte_len(plan: ResizePlan) -> Result<usize, TransformError> {
    plan.width
        .checked_mul(plan.height)
        .and_then(|pixels| pixels.checked_mul(CHANNELS))
        .ok_or_else(|| TransformError::ShapeError("Muse Spark resized frame size overflow".into()))
}

/// A zero-filled frame for `plan`, reserved fallibly so a refused frame errs instead of aborting.
fn frame_buffer(plan: ResizePlan) -> Result<Vec<u8>, TransformError> {
    let frame_bytes = frame_byte_len(plan)?;
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(frame_bytes)
        .map_err(refused_frame)?;
    buffer.resize(frame_bytes, 0);
    Ok(buffer)
}

fn refused(error: TryReserveError) -> TransformError {
    TransformError::ReserveRefused(format!("cannot reserve Muse Spark patch output: {error}"))
}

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
        let mut resize_scratch = ClipResizeScratch::default();
        let mut slot_bufs: Vec<Vec<u8>> = Vec::new();
        let mut slot_count = 0usize;
        let mut original = (0u32, 0u32);
        let mut rows_per_group = 0;
        let mut out = PooledFrame(Vec::new());
        let mut group: Vec<ResizedFrame<'a>> = Vec::new();
        let mut written = 0;
        for (index, (width, height, data)) in frames.enumerate() {
            let plan = match plan {
                Some(plan) => plan,
                None => {
                    let first = settings.plan(height, width)?;
                    original = (width as u32, height as u32);
                    rows_per_group = first.grid_h.saturating_mul(first.grid_w);
                    out = PooledFrame(
                        buffer_pool::try_take(
                            groups
                                .saturating_mul(rows_per_group)
                                .saturating_mul(features),
                        )
                        .map_err(refused)?,
                    );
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
                if slot_count == slot_bufs.len() {
                    slot_bufs.push(frame_buffer(plan)?);
                }
                if !resize_scratch.resize_into(
                    kernels,
                    width as u32,
                    height as u32,
                    &data,
                    &mut slot_bufs[slot_count],
                    false,
                )? {
                    let fallback = resized_frame(data, width, height, plan, do_resize, false)?;
                    slot_bufs[slot_count].copy_from_slice(fallback.as_slice());
                }
                slot_count += 1;
                slot_count == temporal || index + 1 == count
            } else {
                let frame = resized_frame(data, width, height, plan, do_resize, false)?;
                group.push(frame);
                group.len() == temporal || index + 1 == count
            };
            if last_of_group {
                let refs: Vec<&[u8]> = if shared.is_some() {
                    slot_bufs[..slot_count].iter().map(Vec::as_slice).collect()
                } else {
                    group.iter().map(ResizedFrame::as_slice).collect()
                };
                let slice =
                    &mut out.0[written * rows_per_group * features..][..rows_per_group * features];
                patchify_group(&refs, plan, settings, slice);
                written += 1;
                slot_count = 0;
                group.clear();
            }
        }
        let plan = plan.ok_or(TransformError::EmptyBatch)?;
        let num_rows = groups * rows_per_group;
        let encoder_input =
            Array2::from_shape_vec((num_rows, features), out.take()).map_err(|error| {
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

    fn plan_images(&self, images: &[&DynamicImage]) -> Result<Vec<ResizePlan>, TransformError> {
        TransformError::if_empty(images)?;
        let mut plans = Vec::with_capacity(images.len());
        for image in images {
            plans.push(
                self.image
                    .plan(image.height() as usize, image.width() as usize)?,
            );
        }
        Ok(plans)
    }

    /// `plans` holds one plan per image, in order; each image is written whole by its own plan.
    fn preprocess_with_plans(
        &self,
        images: &[&DynamicImage],
        plans: &[ResizePlan],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        self.preprocess_images_with_plans(images, plans, None)
    }

    fn preprocess_images_with_plans(
        &self,
        images: &[&DynamicImage],
        plans: &[ResizePlan],
        wire: Option<(EncoderDtype, &WireWriter)>,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        debug_assert_eq!(
            plans.len(),
            images.len(),
            "Muse Spark plans ({}) must match images ({})",
            plans.len(),
            images.len(),
        );
        let settings = self.image;
        let do_resize = self.do_resize;
        let features = settings.patch_features();
        let plans = &plans[..plans.len().min(images.len())];
        let (row_bytes, max_tasks, mut heap_rgb) = match wire {
            Some((_, writer)) => {
                #[cfg(test)]
                tests::one_pass_wire_probe::record();
                let row_bytes = features.saturating_mul(writer.element_size());
                let max_tasks = plans
                    .iter()
                    .map(|p| {
                        let r = p.grid_h * p.grid_w;
                        wire_split_tasks(r.saturating_mul(row_bytes), r)
                    })
                    .max()
                    .unwrap_or(1);
                let planes =
                    reserve_patch_planes(settings.patch_size * settings.patch_size, max_tasks)?;
                (row_bytes, max_tasks, planes)
            }
            None => (features, 1, Vec::new()),
        };
        // Invariant: within a request, no infallible allocation follows a pooled resize take.
        // Pool only when every image is ImageRgb8 (pil_rgb_bytes borrows) and all images share
        // one source size and plan (one kernel set resolved before taking any pooled frame).
        let pooled = wire.is_some()
            && images
                .iter()
                .all(|img| matches!(img, DynamicImage::ImageRgb8(_)))
            && images
                .first()
                .zip(plans.first())
                .is_some_and(|(first, fp)| {
                    let sz = (first.width(), first.height());
                    images
                        .iter()
                        .zip(plans)
                        .all(|(img, p)| (img.width(), img.height()) == sz && p == fp)
                });
        let total_rows = plans.iter().fold(0usize, |rows, plan| {
            rows.saturating_add(plan.grid_h.saturating_mul(plan.grid_w))
        });
        let mut out = PooledFrame(
            buffer_pool::try_take(total_rows.saturating_mul(row_bytes)).map_err(refused)?,
        );
        let mut write_frame = |frame: &[u8], plan: ResizePlan, dst: &mut [u8]| match wire {
            Some((_, writer)) => {
                let tasks = wire_split_tasks(dst.len(), plan.grid_h * plan.grid_w).min(max_tasks);
                #[cfg(test)]
                tests::one_pass_wire_probe::record_tasks(max_tasks, tasks);
                patchify_image_wire(frame, plan, settings, writer, &mut heap_rgb, dst, tasks);
            }
            None => patchify_group(&[frame], plan, settings, dst),
        };
        let mut tokens = Vec::with_capacity(plans.len());
        let mut sizes = Vec::with_capacity(plans.len());
        let mut grids = Vec::with_capacity(plans.len() * 3);
        let mut rows = Vec::with_capacity(plans.len());
        let mut written = 0;
        #[derive(Default)]
        enum ReuseBuf {
            #[default]
            Empty,
            Fresh(Vec<u8>),
            Pooled(PooledFrame),
        }
        impl ReuseBuf {
            fn len(&self) -> usize {
                match self {
                    Self::Empty => 0,
                    Self::Fresh(buf) => buf.len(),
                    Self::Pooled(buf) => buf.0.len(),
                }
            }
            fn as_slice(&self) -> &[u8] {
                match self {
                    Self::Empty => &[],
                    Self::Fresh(buf) => buf,
                    Self::Pooled(buf) => &buf.0,
                }
            }
            fn as_mut_slice(&mut self) -> &mut [u8] {
                match self {
                    Self::Empty => &mut [],
                    Self::Fresh(buf) => buf,
                    Self::Pooled(buf) => &mut buf.0,
                }
            }
        }
        #[derive(Default)]
        struct RunScratch {
            shared: Option<ClipBicubic>,
            resize_scratch: ClipResizeScratch,
            reuse_buf: ReuseBuf,
        }
        impl RunScratch {
            fn clear(&mut self) {
                *self = Self::default();
            }
        }
        let mut run = RunScratch::default();
        for (idx, (image, plan)) in images.iter().zip(plans).enumerate() {
            let (width, height, data) = pil_rgb_bytes(image);
            let source = (width as u32, height as u32);
            let target = (plan.width as u32, plan.height as u32);
            let next_same = images
                .get(idx + 1)
                .is_some_and(|next| (next.width(), next.height()) == source)
                && plans.get(idx + 1) == Some(plan);
            if do_resize && run.shared.is_none() && next_same {
                run.shared = ClipBicubic::torch_aa_lanczos(2, source, target);
            }
            let item_rows = plan.grid_h * plan.grid_w;
            let dst = &mut out.0[written * row_bytes..][..item_rows * row_bytes];
            let reused = match run.shared.as_ref() {
                Some(kernels) => {
                    let need = frame_byte_len(*plan)?;
                    if run.reuse_buf.len() != need {
                        run.reuse_buf = if pooled {
                            ReuseBuf::Pooled(PooledFrame(
                                buffer_pool::try_take(need).map_err(refused_frame)?,
                            ))
                        } else {
                            ReuseBuf::Fresh(frame_buffer(*plan)?)
                        };
                    }
                    let resized = run.resize_scratch.resize_into(
                        kernels,
                        source.0,
                        source.1,
                        &data,
                        run.reuse_buf.as_mut_slice(),
                        pooled,
                    )?;
                    debug_assert!(resized, "a run's kernel takes every image of the run");
                    resized
                }
                None => false,
            };
            if reused {
                write_frame(run.reuse_buf.as_slice(), *plan, dst);
                if !next_same {
                    run.clear();
                }
            } else {
                if run.shared.is_some() {
                    run.clear();
                }
                let frame = resized_frame(data, width, height, *plan, do_resize, pooled)?;
                write_frame(frame.as_slice(), *plan, dst);
            }
            written += item_rows;
            tokens.push(plan.tokens);
            sizes.push((width as u32, height as u32));
            grids.extend([1, plan.grid_h as i64, plan.grid_w as i64]);
            rows.push(item_rows as i64);
        }
        debug_assert_eq!(
            written, total_rows,
            "Muse Spark written rows ({written}) must match planned rows ({total_rows})",
        );
        let raw = out.take();
        let encoder_input = if let Some((dtype, _)) = wire {
            EncoderInput::wire(raw, dtype, vec![total_rows, features], self.norm)
                .map_err(TransformError::ShapeError)?
        } else {
            let encoder_input =
                Array2::from_shape_vec((total_rows, features), raw).map_err(|error| {
                    TransformError::ShapeError(format!(
                        "Muse Spark image encoder_input [{total_rows}, {features}]: {error}"
                    ))
                })?;
            EncoderInput::bytes(encoder_input, self.norm)
        };
        Ok(PreprocessedEncoderInputs::new(encoder_input, tokens, sizes)
            .with_extra(
                "image_grid_thw",
                ModelSpecificValue::int_2d(grids, plans.len(), 3),
            )
            .with_extra("patches_per_image", ModelSpecificValue::int_1d(rows)))
    }
}

impl VisionPreProcessor for MuseSparkVisionProcessor {
    fn supports_per_image_preprocessing(&self) -> bool {
        true
    }

    fn supports_bf16_batch_cache(&self) -> bool {
        true
    }

    fn image_input_elements(&self, width: u32, height: u32) -> Option<usize> {
        let plan = self.image.plan(height as usize, width as usize).ok()?;
        plan.grid_h
            .checked_mul(plan.grid_w)?
            .checked_mul(self.image.patch_features())
    }

    fn preprocess_wire(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        if dtype != EncoderDtype::BFloat16 {
            return None;
        }
        Some((|| {
            let plans = self.plan_images(images)?;
            if plans.iter().all(|&plan| takes_one_pass_wire(plan)) {
                if let Some(writer) = WireWriter::new(&self.norm, dtype) {
                    return self.preprocess_images_with_plans(
                        images,
                        &plans,
                        Some((dtype, &writer)),
                    );
                }
            }
            let mut output = self.preprocess_with_plans(images, &plans)?;
            let dimensions = output.encoder_input.shape().to_vec();
            let bytes = output
                .encoder_input
                .into_bytes_as(dtype)
                .map_err(TransformError::ShapeError)?;
            output.encoder_input = EncoderInput::wire(bytes, dtype, dimensions, self.norm)
                .map_err(TransformError::ShapeError)?;
            Ok(output)
        })())
    }

    fn emits_pixel_bytes(&self) -> bool {
        true
    }

    /// Pillow's `convert("RGB")` happens in this processor, so alpha must reach it.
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
        let plans = self.plan_images(images)?;
        self.preprocess_with_plans(images, &plans)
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
    pub(super) mod one_pass_wire_probe {
        use std::{
            cell::{Cell, RefCell},
            mem,
        };

        thread_local! {
            static CALLS: Cell<usize> = const { Cell::new(0) };
            static TASKS: RefCell<Vec<(usize, usize)>> = const { RefCell::new(Vec::new()) };
        }

        pub(crate) fn record() {
            CALLS.with(|c| c.set(c.get() + 1));
        }

        pub(crate) fn count() -> usize {
            CALLS.with(Cell::get)
        }

        pub(crate) fn clear_tasks() {
            TASKS.with(|t| t.borrow_mut().clear());
        }

        pub(crate) fn record_tasks(reserved: usize, used: usize) {
            TASKS.with(|t| t.borrow_mut().push((reserved, used)));
        }

        pub(crate) fn take_tasks() -> Vec<(usize, usize)> {
            TASKS.with(|t| mem::take(&mut *t.borrow_mut()))
        }
    }

    use super::transforms::resize_lanczos_torch_aa_rgb_bytes;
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
        let defaults = MuseSparkVisionSettings::for_video(&PreProcessorConfig::default());
        assert_eq!(defaults.max_tokens, DEFAULT_MAX_VIDEO_FRAME_TOKENS);
        assert_eq!(
            MuseSparkVisionSettings::for_images(&PreProcessorConfig::default()).max_tokens,
            DEFAULT_MAX_IMAGE_TOKENS
        );
    }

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
        let processor = MuseSparkVisionProcessor::from_preprocessor_config(&config);
        assert_eq!(processor.calculate_num_tokens(1000, 700).unwrap(), 247);
    }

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
            (4000, 4000, (64, 64)),
            (2000, 8000, (32, 128)),
        ] {
            assert_eq!(
                smart_resize_grid(height, width, 28, 4096),
                want,
                "{height}x{width}"
            );
        }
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
        // CPython 3.12 puts (11, 7) before (10, 7), which is why 300x200 resolves to an 11-row grid
        // although both grids distort the aspect equally.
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
        let wire = output.encoder_input.write_as(EncoderDtype::BFloat16);
        assert_eq!(wire.len(), 4 * 1176 * 2);
    }

    #[test]
    fn patches_follow_the_image_in_reading_order() {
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
            let (r, b) = (values[[index, 255]], values[[index, 767]]);
            let red = index % 4 < 2;
            assert_eq!((r > 0.0, b > 0.0), (red, !red), "row {index}");
        }
    }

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
        assert_eq!(values[[0, 0]], norm(0.0));
        assert_eq!(values[[0, 588]], norm(50.0));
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
        let plan = MuseSparkVisionSettings::for_video(&config)
            .plan(720, 1280)
            .unwrap();
        assert_eq!((plan.grid_h, plan.grid_w, plan.tokens), (24, 42, 252));
        assert_eq!((plan.width, plan.height), (588, 336));
        let plan = MuseSparkVisionSettings::for_images(&image_config())
            .plan(720, 1280)
            .unwrap();
        assert_eq!((plan.grid_h, plan.grid_w, plan.tokens), (52, 92, 1196));
    }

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
        let reused =
            |label: &str, pool: &'static BufferPool, kept: usize, run: &dyn Fn() -> Vec<u8>| {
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
                    assert_eq!(
                        pool.held(),
                        kept,
                        "{label}: the buffers went back to their classes"
                    );
                    let second = run();
                    assert_eq!(
                        second.as_ptr(),
                        address,
                        "{label}: the second run took the first run's buffer"
                    );
                    assert!(
                        second == reference,
                        "{label}: the bytes differ on the reused buffers"
                    );
                    buffer_pool::recycle(second);
                    assert_eq!(
                        pool.held(),
                        kept,
                        "{label}: second buffers went back to their classes"
                    );
                });
            };
        reused("batch", &BATCH, 4 << 20, &|| {
            bytes(image.preprocess(&[&frame]))
        });
        reused("clip", &CLIP, 2 << 20, &|| {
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
        let mut scratch = ClipResizeScratch::default();
        let mut out = vec![0xA5u8; expected.len()];
        assert!(scratch
            .resize_into(&kernels, 64, 48, &src, &mut out, false)
            .unwrap());
        assert_eq!(out, expected);

        let src2 = pattern_rgb(64, 48, 13);
        let expected2 = resize_lanczos_torch_aa_rgb_bytes(&src2, 64, 48, 28, 28).unwrap();
        assert!(scratch
            .resize_into(&kernels, 64, 48, &src2, &mut out, false)
            .unwrap());
        assert_eq!(out, expected2);

        let mut untouched = vec![0x5Au8; expected.len()];
        assert!(!scratch
            .resize_into(&kernels, 32, 48, &src, &mut untouched, false)
            .unwrap());
        assert!(!scratch
            .resize_into(
                &kernels,
                64,
                48,
                &src[..src.len() - 3],
                &mut untouched,
                false
            )
            .unwrap());
        assert!(!scratch
            .resize_into(
                &kernels,
                64,
                48,
                &src,
                &mut untouched[..expected.len() - 1],
                false
            )
            .unwrap());
        assert!(untouched.iter().all(|&b| b == 0x5A));
    }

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
    #[test]
    fn transposed_source_and_target_pairs_match_one_off_lanczos() {
        let mut scratch = ClipResizeScratch::default();
        if let Some(kernels) = ClipBicubic::torch_aa_lanczos(2, (64, 32), (28, 28)) {
            let src_t = pattern_rgb(32, 64, 17);
            let mut out = vec![0x5Au8; 28 * 28 * 3];
            assert!(!scratch
                .resize_into(&kernels, 32, 64, &src_t, &mut out, false)
                .unwrap());
            assert!(out.iter().all(|&b| b == 0x5A));
        }

        let src = pattern_rgb(64, 48, 23);
        if let (Some(k_wide), Some(k_tall)) = (
            ClipBicubic::torch_aa_lanczos(2, (64, 48), (28, 14)),
            ClipBicubic::torch_aa_lanczos(2, (64, 48), (14, 28)),
        ) {
            let want_wide = resize_lanczos_torch_aa_rgb_bytes(&src, 64, 48, 28, 14).unwrap();
            let want_tall = resize_lanczos_torch_aa_rgb_bytes(&src, 64, 48, 14, 28).unwrap();
            let (mut got_wide, mut got_tall) =
                (vec![0xA5u8; want_wide.len()], vec![0xA5u8; want_tall.len()]);
            assert!(scratch
                .resize_into(&k_wide, 64, 48, &src, &mut got_wide, false)
                .unwrap());
            assert!(scratch
                .resize_into(&k_tall, 64, 48, &src, &mut got_tall, false)
                .unwrap());
            assert_eq!(got_wide, want_wide);
            assert_eq!(got_tall, want_tall);
            assert_ne!(got_wide, got_tall);
        }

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

    #[test]
    fn ragged_video_clips_preserve_refusal_order() {
        let processor = MuseSparkVisionProcessor::from_preprocessor_config(&video_config());
        let clip = VideoClipOptions::sampled_at(2.0);
        let alt = pattern_rgb(321, 241, 1);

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
    #[test]
    fn preprocess_mid_batch_error_recycles_pooled_output_once() {
        static ERR_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        let cfg = PreProcessorConfig::from_json(
            r#"{"do_resize":false,"patch_size":14,"merge_size":2,"temporal_patch_size":2}"#,
        )
        .unwrap();
        let proc = MuseSparkVisionProcessor::from_preprocessor_config(&cfg);
        let aligned = DynamicImage::ImageRgb8(RgbImage::from_fn(308, 308, |x, y| {
            Rgb([x as u8, y as u8, (x ^ y) as u8])
        }));
        let unaligned = DynamicImage::ImageRgb8(RgbImage::from_fn(315, 300, |x, y| {
            Rgb([x as u8, y as u8, (x ^ y) as u8])
        }));
        let plans = proc.plan_images(&[&aligned, &unaligned]).unwrap();
        let total_rows: usize = plans.iter().map(|plan| plan.grid_h * plan.grid_w).sum();
        let out_bytes = total_rows * proc.image.patch_features();
        let expected_cap = buffer_pool::allocation_capacity(out_bytes);
        assert_eq!(plans.len(), 2);

        buffer_pool::with_pool(&ERR_POOL, || {
            let _ = ERR_POOL.trim_if_quiet();
            let _ = ERR_POOL.trim_if_quiet();
            assert_eq!(ERR_POOL.held(), 0);

            let err = proc.preprocess(&[&aligned, &unaligned]).unwrap_err();
            assert!(
                matches!(err, TransformError::ShapeError(_)),
                "second unaligned image with do_resize=false must fail after output take, got {err:?}"
            );
            assert_eq!(
                ERR_POOL.held(),
                expected_cap,
                "mid-batch error must recycle pooled U8 output exactly once"
            );

            let _ = ERR_POOL.trim_if_quiet();
            let _ = ERR_POOL.trim_if_quiet();
            assert_eq!(ERR_POOL.trim_if_quiet(), 0);
            assert_eq!(ERR_POOL.held(), 0);
        });
    }

    #[test]
    fn preprocess_video_error_after_take_recycles_pooled_output_once() {
        static VIDEO_ERR_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        let aligned = DynamicImage::ImageRgb8(RgbImage::from_fn(308, 308, |x, y| {
            Rgb([x as u8, y as u8, (x ^ y) as u8])
        }));
        let wider = DynamicImage::ImageRgb8(RgbImage::from_fn(336, 308, |x, y| {
            Rgb([x as u8, y as u8, (x ^ y) as u8])
        }));
        let unaligned = DynamicImage::ImageRgb8(RgbImage::from_fn(315, 300, |x, y| {
            Rgb([x as u8, y as u8, (x ^ y) as u8])
        }));

        let resize_proc = MuseSparkVisionProcessor::new();
        let plan_a = resize_proc.video.plan(308, 308).unwrap();
        let cap_a = buffer_pool::allocation_capacity(
            plan_a.grid_h * plan_a.grid_w * resize_proc.video.patch_features(),
        );
        assert!(cap_a >= buffer_pool::SMALLEST);

        let no_resize_cfg = PreProcessorConfig::from_json(
            r#"{"do_resize":false,"patch_size":14,"merge_size":2,"temporal_patch_size":2,"max_video_frame_tokens":4096}"#,
        )
        .unwrap();
        let no_resize_proc = MuseSparkVisionProcessor::from_preprocessor_config(&no_resize_cfg);
        let plan_u = no_resize_proc.video.plan(300, 315).unwrap();
        let cap_u = buffer_pool::allocation_capacity(
            plan_u.grid_h * plan_u.grid_w * no_resize_proc.video.patch_features(),
        );
        assert!(cap_u >= buffer_pool::SMALLEST);

        buffer_pool::with_pool(&VIDEO_ERR_POOL, || {
            let _ = VIDEO_ERR_POOL.trim_if_quiet() + VIDEO_ERR_POOL.trim_if_quiet();
            assert_eq!(VIDEO_ERR_POOL.held(), 0);

            let err = resize_proc
                .preprocess_video(
                    &[aligned.clone(), wider.clone()],
                    &VideoClipOptions::sampled_at(2.0),
                )
                .unwrap_err();
            assert!(
                matches!(err, TransformError::InconsistentShapes),
                "mismatched video frames must return InconsistentShapes, got {err:?}"
            );
            assert_eq!(
                VIDEO_ERR_POOL.held(),
                cap_a,
                "video InconsistentShapes error must recycle pooled output once"
            );

            let _ = VIDEO_ERR_POOL.trim_if_quiet() + VIDEO_ERR_POOL.trim_if_quiet();
            assert_eq!(VIDEO_ERR_POOL.held(), 0);

            let err = no_resize_proc
                .preprocess_video(
                    &[unaligned.clone(), unaligned.clone()],
                    &VideoClipOptions::sampled_at(2.0),
                )
                .unwrap_err();
            assert!(
                matches!(err, TransformError::ShapeError(_)),
                "unaligned video frames with do_resize=false must return ShapeError, got {err:?}"
            );
            assert_eq!(
                VIDEO_ERR_POOL.held(),
                cap_u,
                "video resize error must recycle pooled output once"
            );

            let _ = VIDEO_ERR_POOL.trim_if_quiet() + VIDEO_ERR_POOL.trim_if_quiet();
            assert_eq!(VIDEO_ERR_POOL.trim_if_quiet(), 0);
            assert_eq!(VIDEO_ERR_POOL.held(), 0);
        });
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "Muse Spark plans")]
    fn preprocess_with_plans_rejects_fewer_plans_than_images() {
        let proc = MuseSparkVisionProcessor::new();
        let img_a = DynamicImage::ImageRgb8(RgbImage::from_fn(28, 28, |_, _| Rgb([1, 2, 3])));
        let img_b = DynamicImage::ImageRgb8(RgbImage::from_fn(56, 28, |_, _| Rgb([4, 5, 6])));
        let plans = proc.plan_images(&[&img_a, &img_b]).unwrap();
        let _ = proc.preprocess_with_plans(&[&img_a, &img_b], &plans[..1]);
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "Muse Spark plans")]
    fn preprocess_with_plans_rejects_more_plans_than_images() {
        let proc = MuseSparkVisionProcessor::new();
        let img_a = DynamicImage::ImageRgb8(RgbImage::from_fn(28, 28, |_, _| Rgb([1, 2, 3])));
        let img_b = DynamicImage::ImageRgb8(RgbImage::from_fn(56, 28, |_, _| Rgb([4, 5, 6])));
        let plans = proc.plan_images(&[&img_a, &img_b]).unwrap();
        let _ = proc.preprocess_with_plans(&[&img_a], &plans);
    }

    #[test]
    fn preprocess_with_plans_writes_each_equal_sized_image_with_its_own_plan() {
        static DIFF_PLAN_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        let proc = MuseSparkVisionProcessor::new();
        let compact_cfg = PreProcessorConfig::from_json(r#"{"max_image_tokens":64}"#).unwrap();
        let compact = MuseSparkVisionProcessor::from_preprocessor_config(&compact_cfg);
        let img_a = DynamicImage::ImageRgb8(RgbImage::from_fn(640, 480, |x, y| {
            Rgb([(10 + (x % 20)) as u8, (20 + (y % 20)) as u8, 30])
        }));
        let img_b = DynamicImage::ImageRgb8(RgbImage::from_fn(640, 480, |x, y| {
            Rgb([(40 + (x % 20)) as u8, (50 + (y % 20)) as u8, 60])
        }));
        let plan_large = proc.image.plan(480, 640).unwrap();
        let plan_small = compact.image.plan(480, 640).unwrap();
        assert_ne!(plan_large, plan_small);
        let plan_transposed = proc.image.plan(640, 480).unwrap();
        assert_eq!(
            (plan_transposed.width, plan_transposed.height),
            (plan_large.height, plan_large.width)
        );
        let features = proc.image.patch_features();

        for (imgs, plans) in [
            ([&img_a, &img_b], [plan_small, plan_large]),
            ([&img_a, &img_b], [plan_large, plan_small]),
            ([&img_a, &img_b], [plan_large, plan_transposed]),
        ] {
            let first_bytes = plans[0].grid_h * plans[0].grid_w * features;
            let total_bytes = first_bytes + plans[1].grid_h * plans[1].grid_w * features;
            let cap = buffer_pool::allocation_capacity(total_bytes);
            assert!(cap >= buffer_pool::SMALLEST);
            let single_0 = proc
                .preprocess_with_plans(&[imgs[0]], &[plans[0]])
                .unwrap()
                .encoder_input
                .into_bytes_as(EncoderDtype::Uint8)
                .unwrap();
            let single_1 = proc
                .preprocess_with_plans(&[imgs[1]], &[plans[1]])
                .unwrap()
                .encoder_input
                .into_bytes_as(EncoderDtype::Uint8)
                .unwrap();

            buffer_pool::with_pool(&DIFF_PLAN_POOL, || {
                let _ = DIFF_PLAN_POOL.trim_if_quiet() + DIFF_PLAN_POOL.trim_if_quiet();
                let mut poisoned = Vec::with_capacity(cap);
                poisoned.resize(cap, 0xA5);
                let poisoned_ptr = poisoned.as_ptr() as usize;
                buffer_pool::recycle(poisoned);
                assert_eq!(DIFF_PLAN_POOL.held(), cap);

                let out = proc
                    .preprocess_with_plans(&imgs, &plans)
                    .unwrap()
                    .encoder_input
                    .into_bytes_as(EncoderDtype::Uint8)
                    .unwrap();
                assert_eq!(DIFF_PLAN_POOL.held(), 0);
                assert_eq!(out.as_ptr() as usize, poisoned_ptr);
                assert!(out.iter().all(|&b| b != 0xA5));
                assert_eq!(out.len(), total_bytes);
                assert_eq!(&out[..first_bytes], single_0.as_slice());
                assert_eq!(&out[first_bytes..], single_1.as_slice());
                drop(out);
                let _ = DIFF_PLAN_POOL.trim_if_quiet() + DIFF_PLAN_POOL.trim_if_quiet();
                assert_eq!(DIFF_PLAN_POOL.held(), 0);
            });
        }
    }

    fn synth_pattern(w: u32, h: u32, seed: u32) -> DynamicImage {
        let mut raw = vec![0u8; w as usize * h as usize * 3];
        let mut s = seed ^ 0x9E37_79B9;
        for px in raw.as_chunks_mut::<3>().0 {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            px[0] = (s & 0xFF) as u8;
            px[1] = ((s >> 8) & 0xFF) as u8;
            px[2] = ((s >> 16) & 0xFF) as u8;
        }
        DynamicImage::ImageRgb8(RgbImage::from_raw(w, h, raw).unwrap())
    }

    fn assert_same_model_specific(
        got: &std::collections::HashMap<String, ModelSpecificValue>,
        want: &std::collections::HashMap<String, ModelSpecificValue>,
        label: &str,
    ) {
        assert_eq!(got.len(), want.len(), "{label}: model_specific key count");
        for (key, value) in want {
            let actual = got
                .get(key)
                .unwrap_or_else(|| panic!("{label}: missing model_specific key {key}"));
            assert_eq!(
                format!("{actual:?}"),
                format!("{value:?}"),
                "{label}: model_specific[{key}]"
            );
        }
    }

    #[test]
    fn one_pass_bf16_wire_threshold_gates_and_non_bf16_declines() {
        use crate::{pixel_convert::twin14_probe, test_support::assert_same_bytes};

        let proc = MuseSparkVisionProcessor::new();
        let img_256 = synth_pattern(256, 256, 1);
        let img_below = synth_pattern(280, 308, 2);
        let img_above = synth_pattern(308, 308, 3);
        let img_wide = synth_pattern(336, 308, 4);
        let img_unaligned = synth_pattern(315, 300, 12);

        let cases: &[(&str, &[&DynamicImage], usize)] = &[
            ("256x256_below", &[&img_256], 0),
            ("280x308_just_below_256k", &[&img_below], 0),
            ("308x308_just_above_256k", &[&img_above], 1),
            ("315x300_unaligned_just_above_256k", &[&img_unaligned], 1),
            ("mixed_batch_below_declines", &[&img_above, &img_256], 0),
            ("equal_batch_above_accepts", &[&img_above, &img_above], 1),
            ("distinct_batch_above_accepts", &[&img_above, &img_wide], 1),
        ];
        for &(label, batch, want_calls) in cases {
            let before = one_pass_wire_probe::count();
            let wire = proc
                .preprocess_wire(batch, EncoderDtype::BFloat16)
                .unwrap()
                .unwrap();
            let calls = one_pass_wire_probe::count() - before;
            assert_eq!(calls, want_calls, "{label}: one-pass call count");
            let two_pass = proc.preprocess(batch).unwrap();
            assert_eq!(wire.encoder_input.shape(), two_pass.encoder_input.shape());
            assert_eq!(wire.feature_token_counts, two_pass.feature_token_counts);
            assert_eq!(wire.item_sizes, two_pass.item_sizes);
            assert_same_model_specific(&wire.model_specific, &two_pass.model_specific, label);
            if label == "315x300_unaligned_just_above_256k" {
                assert_eq!(
                    format!("{:?}", wire.model_specific["image_grid_thw"]),
                    format!("{:?}", ModelSpecificValue::int_2d(vec![1, 22, 24], 1, 3)),
                    "{label}: literal [t, grid_h=22, grid_w=24]"
                );
            }
            if label == "distinct_batch_above_accepts" {
                assert_eq!(
                    format!("{:?}", wire.model_specific["patches_per_image"]),
                    format!("{:?}", ModelSpecificValue::int_1d(vec![484, 528])),
                    "{label}: literal patches_per_image for both images"
                );
            }
            assert_same_bytes(
                &wire.encoder_input.write_as(EncoderDtype::BFloat16),
                &two_pass.encoder_input.write_as(EncoderDtype::BFloat16),
                label,
            );
        }

        let exact_cfg = PreProcessorConfig::from_json(
            r#"{"do_resize":false,"patch_size":1,"merge_size":1,"temporal_patch_size":2,"max_image_tokens":100000}"#,
        )
        .unwrap();
        let exact_proc = MuseSparkVisionProcessor::from_preprocessor_config(&exact_cfg);
        let below_1b = synth_pattern(63, 1387, 5);
        let above_2b = synth_pattern(29, 3014, 6);
        for (label, img, want_calls) in [
            ("262143B_below", &below_1b, 0usize),
            ("262218B_above", &above_2b, 1usize),
        ] {
            let before = one_pass_wire_probe::count();
            let wire = exact_proc
                .preprocess_wire(&[img], EncoderDtype::BFloat16)
                .unwrap()
                .unwrap();
            assert_eq!(
                one_pass_wire_probe::count() - before,
                want_calls,
                "{label}: exact boundary count"
            );
            let two_pass = exact_proc.preprocess(&[img]).unwrap();
            assert_same_bytes(
                &wire.encoder_input.write_as(EncoderDtype::BFloat16),
                &two_pass.encoder_input.write_as(EncoderDtype::BFloat16),
                label,
            );
        }

        for dtype in [
            EncoderDtype::Uint8,
            EncoderDtype::Float32,
            EncoderDtype::Float16,
        ] {
            let before = one_pass_wire_probe::count();
            assert!(
                proc.preprocess_wire(&[&img_above], dtype).is_none(),
                "{dtype:?} must decline preprocess_wire"
            );
            assert_eq!(
                one_pass_wire_probe::count() - before,
                0,
                "{dtype:?} must not enter one-pass wire"
            );
        }

        let variant_cases = [
            (
                "t1_p15_stack",
                r#"{"temporal_patch_size":1,"patch_size":15,"merge_size":2}"#,
                synth_pattern(300, 300, 13),
            ),
            (
                "t1_p16_stack_edge",
                r#"{"temporal_patch_size":1,"patch_size":16,"merge_size":2}"#,
                synth_pattern(320, 320, 7),
            ),
            (
                "t2_p16_stack_edge",
                r#"{"temporal_patch_size":2,"patch_size":16,"merge_size":2}"#,
                synth_pattern(320, 320, 14),
            ),
            (
                "t2_p17_heap_edge",
                r#"{"temporal_patch_size":2,"patch_size":17,"merge_size":2}"#,
                synth_pattern(306, 306, 15),
            ),
            (
                "t2_p18_heap",
                r#"{"temporal_patch_size":2,"patch_size":18,"merge_size":2}"#,
                synth_pattern(324, 324, 16),
            ),
            (
                "t2_p14_custom_norm_twin",
                r#"{"temporal_patch_size":2,"patch_size":14,"merge_size":2,"image_mean":[0.25,0.5,0.75],"image_std":[0.25,0.5,1.0]}"#,
                synth_pattern(308, 308, 17),
            ),
            (
                "t3_custom_norm",
                r#"{"temporal_patch_size":3,"patch_size":14,"merge_size":2,"image_mean":[0.1,0.2,0.3],"image_std":[0.2,0.4,0.8]}"#,
                synth_pattern(308, 308, 8),
            ),
            (
                "p7_scalar",
                r#"{"patch_size":7,"merge_size":2,"temporal_patch_size":2}"#,
                synth_pattern(308, 308, 9),
            ),
            (
                "p20_heap_buf",
                r#"{"patch_size":20,"merge_size":2,"temporal_patch_size":2}"#,
                synth_pattern(320, 320, 10),
            ),
            (
                "do_normalize_false",
                r#"{"do_normalize":false,"patch_size":14,"merge_size":2,"temporal_patch_size":2}"#,
                synth_pattern(308, 308, 11),
            ),
        ];
        for (label, json, img) in variant_cases {
            let cfg = PreProcessorConfig::from_json(json).unwrap();
            let vp = MuseSparkVisionProcessor::from_preprocessor_config(&cfg);
            let before = one_pass_wire_probe::count();
            let (twin_calls, wire) = execution::on_caller(|| {
                let twin_before = twin14_probe::count();
                let out = vp
                    .preprocess_wire(&[&img], EncoderDtype::BFloat16)
                    .unwrap()
                    .unwrap();
                (twin14_probe::count() - twin_before, out)
            });
            assert_eq!(
                one_pass_wire_probe::count() - before,
                1,
                "{label}: expected one-pass"
            );
            if label == "t2_p14_custom_norm_twin" {
                let writer = WireWriter::new(&vp.norm, EncoderDtype::BFloat16).unwrap();
                assert_eq!(
                    twin_calls,
                    usize::from(writer.has_bf16_affine_twin()) * 484 * 3,
                    "{label}: expected twin14 road"
                );
            }
            let two_pass = vp.preprocess(&[&img]).unwrap();
            assert_same_model_specific(&wire.model_specific, &two_pass.model_specific, label);
            assert_same_bytes(
                &wire.encoder_input.write_as(EncoderDtype::BFloat16),
                &two_pass.encoder_input.write_as(EncoderDtype::BFloat16),
                label,
            );
        }
    }

    #[test]
    fn one_pass_bf16_wire_overwrites_poisoned_pool_buffers_across_sizes() {
        use crate::test_support::assert_same_bytes;

        static TEST_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        let proc = MuseSparkVisionProcessor::new();
        let img_a = synth_pattern(308, 308, 21);
        let img_b = synth_pattern(336, 308, 22);
        let img_c = synth_pattern(560, 336, 23);
        let img_just_above = synth_pattern(315, 300, 24);
        let img_landscape = synth_pattern(600, 350, 25);
        let img_portrait = synth_pattern(350, 600, 26);
        let img_pair_a = synth_pattern(350, 315, 27);
        let img_pair_b = synth_pattern(350, 315, 28);
        let img_pair_c = synth_pattern(350, 315, 29);
        let img_640 = synth_pattern(640, 640, 30);

        let seed_poison = |byte: u8| {
            for len in [256 << 10, 512 << 10, 1 << 20, 2 << 20, 4 << 20, 8 << 20] {
                let mut bufs = Vec::with_capacity(3);
                for _ in 0..3 {
                    let mut buf = buffer_pool::take(len);
                    buf.fill(byte);
                    bufs.push(buf);
                }
                for buf in bufs {
                    buffer_pool::recycle(buf);
                }
            }
        };

        buffer_pool::with_pool(&TEST_POOL, || {
            let cases: [(&str, Vec<&DynamicImage>); 12] = [
                ("poison_308x308_aligned", vec![&img_a]),
                ("poison_336x308_aligned", vec![&img_b]),
                ("poison_560x336_aligned", vec![&img_c]),
                ("poison_315x300_just_above_resize", vec![&img_just_above]),
                ("poison_600x350_landscape_resize", vec![&img_landscape]),
                ("poison_350x600_portrait_resize", vec![&img_portrait]),
                ("poison_640x640_split", vec![&img_640]),
                ("poison_batch2_same_aligned", vec![&img_a, &img_a]),
                ("poison_batch2_mixed_aligned", vec![&img_a, &img_b]),
                (
                    "poison_batch3_same_resize_distinct_seeds",
                    vec![&img_pair_a, &img_pair_b, &img_pair_c],
                ),
                (
                    "poison_batch_run_then_other_size",
                    vec![&img_pair_a, &img_pair_b, &img_landscape],
                ),
                (
                    "poison_batch2_mixed_resize",
                    vec![&img_just_above, &img_landscape],
                ),
            ];
            for (idx, (label, batch)) in cases.into_iter().enumerate() {
                seed_poison(if idx & 1 == 0 { 0xA5 } else { 0x5A });
                let before = one_pass_wire_probe::count();
                let wire = proc
                    .preprocess_wire(&batch, EncoderDtype::BFloat16)
                    .unwrap()
                    .unwrap();
                assert_eq!(one_pass_wire_probe::count() - before, 1, "{label}");
                let two_pass = proc.preprocess(&batch).unwrap();
                assert_same_model_specific(&wire.model_specific, &two_pass.model_specific, label);
                let got = wire
                    .encoder_input
                    .into_bytes_as(EncoderDtype::BFloat16)
                    .unwrap();
                // Independent Vec filled with 0x11 via `view().write_into` bypasses `buffer_pool`
                // so neither dev SENTINEL nor release pool poison can mask a missed write.
                let view = two_pass.encoder_input.view();
                let mut want = vec![0x11_u8; view.len() * EncoderDtype::BFloat16.element_size()];
                view.write_into(EncoderDtype::BFloat16, &mut want).unwrap();
                assert_same_bytes(&got, &want, label);
                buffer_pool::recycle(got);
            }

            let _ = TEST_POOL.trim_if_quiet();
            let _ = TEST_POOL.trim_if_quiet();
            assert_eq!(
                TEST_POOL.held(),
                0,
                "pool must be empty before recycle pins"
            );

            let plan_315 = proc.image.plan(300, 315).unwrap();
            let plan_308 = proc.image.plan(308, 308).unwrap();
            assert_eq!((plan_315.width, plan_315.height), (336, 308));
            let frame_len_315 = frame_byte_len(plan_315).unwrap();
            assert_eq!(frame_len_315, 336 * 308 * 3);
            let row_bytes = proc.image.patch_features() * 2;
            let wire_len_315 = plan_315.grid_h * plan_315.grid_w * row_bytes;
            let wire_len_308 = plan_308.grid_h * plan_308.grid_w * row_bytes;
            assert_eq!(wire_len_315, 1_241_856);
            assert_eq!(wire_len_308, 1_138_368);

            let frame_cap = buffer_pool::allocation_capacity(frame_len_315);
            let wire_cap_1 = buffer_pool::allocation_capacity(wire_len_315);
            assert_eq!(frame_cap, 512 << 10);
            let resize_held = if cfg!(target_arch = "x86_64") {
                2 * frame_cap
            } else {
                0
            };
            // Empty-pool check: x86-64 populates exact frame + band classes; non-x86 leaves 0.
            let cold_wire = proc
                .preprocess_wire(&[&img_just_above], EncoderDtype::BFloat16)
                .unwrap()
                .unwrap();
            assert_eq!(
                TEST_POOL.held(),
                resize_held,
                "empty-pool call must leave exactly the recycled frame and Lanczos band"
            );
            drop(cold_wire);
            let _ = TEST_POOL.trim_if_quiet();
            let _ = TEST_POOL.trim_if_quiet();
            assert_eq!(TEST_POOL.held(), 0);

            #[cfg(target_arch = "x86_64")]
            let seeded_ptrs = {
                let b1 = buffer_pool::take(frame_len_315);
                let b2 = buffer_pool::take(frame_len_315);
                let ptrs = [b1.as_ptr(), b2.as_ptr()];
                buffer_pool::recycle(b1);
                buffer_pool::recycle(b2);
                // Move seeded buffers to `aside`: an unpooled revert leaves them there to be freed.
                assert_eq!(TEST_POOL.trim_if_quiet(), 0);
                ptrs
            };
            let ok_wire = proc
                .preprocess_wire(&[&img_just_above], EncoderDtype::BFloat16)
                .unwrap()
                .unwrap();
            assert_eq!(
                TEST_POOL.trim_if_quiet(),
                0,
                "seeded frame and band buffers must be popped from aside and recycled to classes"
            );
            assert_eq!(
                TEST_POOL.held(),
                resize_held,
                "success road must hold exactly the recycled resized frame and Lanczos band"
            );
            #[cfg(target_arch = "x86_64")]
            {
                let p1 = buffer_pool::take(frame_len_315);
                let p2 = buffer_pool::take(frame_len_315);
                let got_ptrs = [p1.as_ptr(), p2.as_ptr()];
                assert!(
                    got_ptrs == seeded_ptrs || got_ptrs == [seeded_ptrs[1], seeded_ptrs[0]],
                    "pooled resize must reuse the exact seeded frame and band buffers"
                );
                buffer_pool::recycle(p1);
                buffer_pool::recycle(p2);
            }
            let ok_bytes = ok_wire
                .encoder_input
                .into_bytes_as(EncoderDtype::BFloat16)
                .unwrap();
            assert_eq!(ok_bytes.len(), wire_len_315, "single bf16 wire length");
            buffer_pool::recycle(ok_bytes);
            assert_eq!(
                TEST_POOL.held(),
                resize_held + wire_cap_1,
                "recycling the returned wire must add exactly one 2 MiB class buffer"
            );

            // Same-size run uses ReuseBuf::Pooled on x86-64 only (`torch_aa_lanczos` is x86-64).
            let _ = TEST_POOL.trim_if_quiet();
            let _ = TEST_POOL.trim_if_quiet();
            let plan_pair = proc.image.plan(315, 350).unwrap();
            let pair_frame_len = frame_byte_len(plan_pair).unwrap();
            let pair_frame_cap = buffer_pool::allocation_capacity(pair_frame_len);
            assert_eq!(pair_frame_cap, 512 << 10);
            #[cfg(target_arch = "x86_64")]
            {
                let cold_pair = proc
                    .preprocess_wire(&[&img_pair_a, &img_pair_b], EncoderDtype::BFloat16)
                    .unwrap()
                    .unwrap();
                assert_eq!(
                    TEST_POOL.held(),
                    pair_frame_cap,
                    "empty-pool same-size run must recycle exactly one 512 KiB reuse_buf"
                );
                drop(cold_pair);
                let _ = TEST_POOL.trim_if_quiet();
                let _ = TEST_POOL.trim_if_quiet();

                let seeded_reuse = buffer_pool::take(pair_frame_len);
                let reuse_ptr = seeded_reuse.as_ptr();
                buffer_pool::recycle(seeded_reuse);
                assert_eq!(TEST_POOL.trim_if_quiet(), 0);
                let pair_wire = proc
                    .preprocess_wire(&[&img_pair_a, &img_pair_b], EncoderDtype::BFloat16)
                    .unwrap()
                    .unwrap();
                assert_eq!(
                    TEST_POOL.trim_if_quiet(),
                    0,
                    "seeded reuse_buf must be popped from aside and recycled to classes"
                );
                assert_eq!(
                    TEST_POOL.held(),
                    pair_frame_cap,
                    "same-size batch run must recycle exactly its pooled reuse_buf"
                );
                let popped_reuse = buffer_pool::take(pair_frame_len);
                assert_eq!(
                    popped_reuse.as_ptr(),
                    reuse_ptr,
                    "same-size batch run must reuse the seeded pool buffer"
                );
                buffer_pool::recycle(popped_reuse);
                buffer_pool::recycle(
                    pair_wire
                        .encoder_input
                        .into_bytes_as(EncoderDtype::BFloat16)
                        .unwrap(),
                );
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let pair_wire = proc
                    .preprocess_wire(&[&img_pair_a, &img_pair_b], EncoderDtype::BFloat16)
                    .unwrap()
                    .unwrap();
                assert_eq!(
                    TEST_POOL.held(),
                    0,
                    "non-x86 same-size run must not pool resize or reuse buffers"
                );
                drop(pair_wire);
            }

            // Unpooled road (`preprocess`, used by u8/f32/f16 wires) must leave pool untouched.
            let _ = TEST_POOL.trim_if_quiet();
            let _ = TEST_POOL.trim_if_quiet();
            let unpooled_out = proc.preprocess(&[&img_just_above]).unwrap();
            assert_eq!(
                TEST_POOL.held(),
                0,
                "preprocess (u8/f32/f16 road) must not pool resize or band buffers"
            );
            drop(unpooled_out);

            let _ = TEST_POOL.trim_if_quiet();
            let _ = TEST_POOL.trim_if_quiet();
            assert_eq!(TEST_POOL.held(), 0, "pool must be empty before error check");

            let no_resize_cfg = PreProcessorConfig::from_json(
                r#"{"do_resize":false,"patch_size":14,"merge_size":2,"temporal_patch_size":2}"#,
            )
            .unwrap();
            let no_resize = MuseSparkVisionProcessor::from_preprocessor_config(&no_resize_cfg);
            let err = no_resize
                .preprocess_wire(&[&img_just_above], EncoderDtype::BFloat16)
                .unwrap()
                .unwrap_err();
            assert!(
                matches!(err, TransformError::ShapeError(_)),
                "unaligned do_resize=false must return ShapeError, got {err:?}"
            );
            assert_eq!(
                TEST_POOL.held(),
                wire_cap_1,
                "single-image early error must recycle exactly one 2 MiB wire buffer"
            );

            let _ = TEST_POOL.trim_if_quiet();
            let _ = TEST_POOL.trim_if_quiet();
            assert_eq!(TEST_POOL.held(), 0, "pool must be empty before batch error");

            let wire_cap_2 = buffer_pool::allocation_capacity(wire_len_308 + wire_len_315);
            let batch_err = no_resize
                .preprocess_wire(&[&img_a, &img_just_above], EncoderDtype::BFloat16)
                .unwrap()
                .unwrap_err();
            assert!(
                matches!(batch_err, TransformError::ShapeError(_)),
                "second-image batch error must return ShapeError, got {batch_err:?}"
            );
            assert_eq!(
                TEST_POOL.held(),
                wire_cap_2,
                "second-image batch error must recycle exactly one 4 MiB wire buffer"
            );

            let _ = TEST_POOL.trim_if_quiet();
            let _ = TEST_POOL.trim_if_quiet();
            assert_eq!(TEST_POOL.trim_if_quiet(), 0, "pool must trim to 0");
            assert_eq!(TEST_POOL.held(), 0, "isolated pool must drain to 0");
        });
    }

    #[test]
    fn patchify_image_wire_s2_matches_across_task_counts_1_to_8() {
        use crate::test_support::assert_same_bytes;
        let proc = MuseSparkVisionProcessor::new();
        let img = synth_pattern(560, 336, 41);
        let plan = proc.image.plan(336, 560).unwrap();
        let writer = WireWriter::new(&proc.norm, EncoderDtype::BFloat16).unwrap();
        let rgb = img.to_rgb8().into_raw();
        let out_bytes = plan.grid_h * plan.grid_w * proc.image.patch_features() * 2;
        let mut ref_out = vec![0xA5u8; out_bytes];
        patchify_image_wire(&rgb, plan, proc.image, &writer, &mut [], &mut ref_out, 1);
        for tasks in 2..=8 {
            let mut got = vec![0x5Au8; out_bytes];
            patchify_image_wire(&rgb, plan, proc.image, &writer, &mut [], &mut got, tasks);
            assert_same_bytes(&got, &ref_out, &format!("tasks={tasks}"));
        }

        let cfg_17 = PreProcessorConfig::from_json(
            r#"{"do_resize":false,"patch_size":17,"merge_size":2,"temporal_patch_size":2}"#,
        )
        .unwrap();
        let proc_17 = MuseSparkVisionProcessor::from_preprocessor_config(&cfg_17);
        let img_17 = synth_pattern(306, 306, 42);
        let plan_17 = proc_17.image.plan(306, 306).unwrap();
        let writer_17 = WireWriter::new(&proc_17.norm, EncoderDtype::BFloat16).unwrap();
        let rgb_17 = img_17.to_rgb8().into_raw();
        let want_17 = proc_17
            .preprocess(&[&img_17])
            .unwrap()
            .encoder_input
            .write_as(EncoderDtype::BFloat16);
        let mut heap_17 = reserve_patch_planes(17 * 17, 8).unwrap();
        for tasks in 1..=8 {
            heap_17.fill(0xA5);
            let mut got = vec![0x5Au8; want_17.len()];
            patchify_image_wire(
                &rgb_17,
                plan_17,
                proc_17.image,
                &writer_17,
                &mut heap_17,
                &mut got,
                tasks,
            );
            assert_same_bytes(&got, &want_17, &format!("p17_heap tasks={tasks}"));
        }
        let img_17_split = synth_pattern(612, 612, 43);
        let want_17_split = proc_17
            .preprocess(&[&img_17_split])
            .unwrap()
            .encoder_input
            .write_as(EncoderDtype::BFloat16);
        assert_eq!(want_17_split.len(), 4_494_528);
        assert!(
            want_17_split.len() >= WIRE_PATCHES_SPLIT_MIN_BYTES,
            "patch-17 preprocess_wire case must reach the 4 MiB split gate: {}",
            want_17_split.len()
        );
        assert_wire_split_batch(
            &proc_17,
            &[&img_17_split],
            &want_17_split,
            &[true],
            "p17_heap preprocess_wire",
        );
    }

    /// Runs `preprocess_wire` and checks every invariant on every attempt before any retry
    /// (bytes, worker caps, sub-gate serial, single batch reserve); retries only worker shortages.
    fn assert_wire_split_batch(
        proc: &MuseSparkVisionProcessor,
        batch: &[&DynamicImage],
        want: &[u8],
        expect_split: &[bool],
        label: &str,
    ) {
        use std::{
            thread,
            time::{Duration, Instant},
        };

        use crate::test_support::assert_same_bytes;

        assert_eq!(batch.len(), expect_split.len());
        let any_split = expect_split.iter().any(|&s| s);
        let max_workers = match execution::parallelism() {
            execution::Parallelism::Pool(threads) => threads.get().min(8),
            execution::Parallelism::Inline => 1,
        };
        let _pool_guard = execution::POOL_TESTS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let attempts = if max_workers > 1 { 20 } else { 1 };
        let mut got = Vec::new();
        let mut saw_free = max_workers == 1;
        let mut last_free = max_workers;
        for attempt in 1..=attempts {
            let attempt_free = if max_workers > 1 {
                let deadline = Instant::now() + Duration::from_secs(5);
                loop {
                    last_free = execution::free_workers();
                    if last_free >= 2 {
                        break true;
                    }
                    if Instant::now() >= deadline {
                        break false;
                    }
                    thread::sleep(Duration::from_millis(1));
                }
            } else {
                true
            };
            saw_free |= attempt_free;
            let before = one_pass_wire_probe::count();
            one_pass_wire_probe::clear_tasks();
            let out = proc
                .preprocess_wire(batch, EncoderDtype::BFloat16)
                .unwrap()
                .unwrap();
            assert_eq!(one_pass_wire_probe::count() - before, 1, "{label}");
            got = one_pass_wire_probe::take_tasks();
            assert_eq!(got.len(), batch.len(), "{label} attempt {attempt}: {got:?}");
            for (&(reserved, used), &should_split) in got.iter().zip(expect_split) {
                assert_eq!(
                    reserved, got[0].0,
                    "{label} attempt {attempt}: one reserve: {got:?}"
                );
                assert!(
                    1 <= used && used <= reserved && reserved <= max_workers,
                    "{label} attempt {attempt}: cap {max_workers}: {got:?}"
                );
                if !should_split {
                    assert_eq!(used, 1, "{label} attempt {attempt}: sub-gate: {got:?}");
                }
                if !any_split {
                    assert_eq!(reserved, 1, "{label} attempt {attempt}: serial: {got:?}");
                }
            }
            let ctx = format!("{label} attempt {attempt} tasks={got:?}");
            assert_same_bytes(
                &out.encoder_input.write_as(EncoderDtype::BFloat16),
                want,
                &ctx,
            );
            let done = if any_split {
                max_workers == 1
                    || (got[0].0 > 1
                        && got
                            .iter()
                            .zip(expect_split)
                            .all(|(&(_, used), &s)| !s || used > 1))
            } else {
                attempt_free
            };
            if done {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }
        if any_split && max_workers > 1 {
            assert!(got[0].0 > 1, "{label}: batch must reserve split: {got:?}");
            for (&(reserved, used), &should_split) in got.iter().zip(expect_split) {
                if should_split {
                    assert!(
                        (2..=reserved).contains(&used),
                        "{label}: large frame must split: {got:?}"
                    );
                }
            }
        } else {
            assert!(
                saw_free,
                "{label}: <2 free workers after {attempts} attempts (last free={last_free})"
            );
            for &entry in &got {
                assert_eq!(entry, (1, 1), "{label}: serial/single-worker: {got:?}");
            }
        }
    }

    #[test]
    fn one_pass_bf16_wire_split_gate_4_mib_boundary() {
        assert_eq!(WIRE_PATCHES_SPLIT_MIN_BYTES, 4 << 20);
        let cfg = PreProcessorConfig::from_json(concat!(
            r#"{"do_resize":false,"patch_size":14,"merge_size":2,"#,
            r#""temporal_patch_size":2,"max_image_tokens":1024}"#,
        ))
        .unwrap();
        let proc = MuseSparkVisionProcessor::from_preprocessor_config(&cfg);
        let under = synth_pattern(140, 2_492, 71);
        let over = synth_pattern(56, 6_244, 73);
        let want_under = proc
            .preprocess(&[&under])
            .unwrap()
            .encoder_input
            .write_as(EncoderDtype::BFloat16);
        let want_over = proc
            .preprocess(&[&over])
            .unwrap()
            .encoder_input
            .write_as(EncoderDtype::BFloat16);
        assert_eq!(want_under.len(), 4_186_560);
        assert_eq!(want_over.len(), 4_195_968);
        assert!(want_under.len() < WIRE_PATCHES_SPLIT_MIN_BYTES);
        assert!(want_over.len() >= WIRE_PATCHES_SPLIT_MIN_BYTES);

        assert_wire_split_batch(&proc, &[&under], &want_under, &[false], "under_4mib");
        assert_wire_split_batch(&proc, &[&over], &want_over, &[true], "over_4mib");
    }

    /// Each probe entry is `(reserved, used)`: the first number is the batch's `max_tasks`
    /// reservation and the second is that frame's per-frame split count.
    #[test]
    fn one_pass_bf16_wire_mixed_batches_gate_per_frame() {
        let proc = MuseSparkVisionProcessor::new();
        let img_420 = synth_pattern(420, 420, 81);
        let img_512 = synth_pattern(512, 512, 82);
        let img_600 = synth_pattern(600, 600, 83);
        let img_640 = synth_pattern(640, 640, 84);
        let img_1080 = synth_pattern(1920, 1080, 85);

        let batch_600x4 = [&img_600, &img_600, &img_600, &img_600];
        let want_600x4 = proc
            .preprocess(&batch_600x4)
            .unwrap()
            .encoder_input
            .write_as(EncoderDtype::BFloat16);
        assert_wire_split_batch(&proc, &batch_600x4, &want_600x4, &[false; 4], "600x4");

        let mixed_cases: [(&str, [&DynamicImage; 2], [bool; 2]); 4] = [
            ("512+1080p", [&img_512, &img_1080], [false, true]),
            ("1080p+512", [&img_1080, &img_512], [true, false]),
            ("640+420", [&img_640, &img_420], [true, false]),
            ("420+640", [&img_420, &img_640], [false, true]),
        ];
        for (label, batch, expect_split) in mixed_cases {
            let want = proc
                .preprocess(&batch)
                .unwrap()
                .encoder_input
                .write_as(EncoderDtype::BFloat16);
            assert_wire_split_batch(&proc, &batch, &want, &expect_split, label);
        }
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "Muse Spark plans")]
    fn preprocess_images_with_plans_wire_rejects_mismatched_plan_count() {
        let proc = MuseSparkVisionProcessor::new();
        let img_a = synth_pattern(308, 308, 51);
        let img_b = synth_pattern(336, 308, 52);
        let plans = proc.plan_images(&[&img_a, &img_b]).unwrap();
        let writer = WireWriter::new(&proc.norm, EncoderDtype::BFloat16).unwrap();
        let _ = proc.preprocess_images_with_plans(
            &[&img_a, &img_b],
            &plans[..1],
            Some((EncoderDtype::BFloat16, &writer)),
        );
    }

    #[test]
    fn one_pass_bf16_wire_mixed_and_transposed_plans_match_two_pass() {
        use crate::test_support::assert_same_bytes;
        let proc = MuseSparkVisionProcessor::new();
        let compact_cfg = PreProcessorConfig::from_json(r#"{"max_image_tokens":64}"#).unwrap();
        let compact = MuseSparkVisionProcessor::from_preprocessor_config(&compact_cfg);
        let img_a = synth_pattern(640, 480, 61);
        let img_b = synth_pattern(640, 480, 62);
        let plan_large = proc.image.plan(480, 640).unwrap();
        let plan_small = compact.image.plan(480, 640).unwrap();
        let plan_transposed = proc.image.plan(640, 480).unwrap();
        let writer = WireWriter::new(&proc.norm, EncoderDtype::BFloat16).unwrap();
        for (label, plans) in [
            ("small_then_large", [plan_small, plan_large]),
            ("large_then_small", [plan_large, plan_small]),
            ("large_then_transposed", [plan_large, plan_transposed]),
        ] {
            let wire = proc
                .preprocess_images_with_plans(
                    &[&img_a, &img_b],
                    &plans,
                    Some((EncoderDtype::BFloat16, &writer)),
                )
                .unwrap();
            let two_pass = proc
                .preprocess_with_plans(&[&img_a, &img_b], &plans)
                .unwrap();
            assert_same_model_specific(&wire.model_specific, &two_pass.model_specific, label);
            assert_same_bytes(
                &wire.encoder_input.write_as(EncoderDtype::BFloat16),
                &two_pass.encoder_input.write_as(EncoderDtype::BFloat16),
                label,
            );
        }
    }

    #[test]
    fn one_pass_bf16_wire_twin_cap_gates_16_mib_boundary() {
        use crate::{pixel_convert::twin14_probe, test_support::assert_same_bytes};

        const TWIN_MAX_WIRE_BYTES: usize = 16 << 20;
        const BLOCK_BYTES: usize = 4 * 2 * 3 * 14 * 14 * 2;
        assert_eq!(
            WireWriter::BF16_AFFINE_TWIN_MAX_WIRE_BYTES,
            TWIN_MAX_WIRE_BYTES
        );
        let cfg = PreProcessorConfig::from_json(
            r#"{"do_resize":false,"patch_size":14,"merge_size":2,"temporal_patch_size":2,"max_image_tokens":4096}"#,
        )
        .unwrap();
        let proc = MuseSparkVisionProcessor::from_preprocessor_config(&cfg);
        let writer = WireWriter::new(&proc.norm, EncoderDtype::BFloat16).unwrap();
        let has_twin = writer.has_bf16_affine_twin();
        let max_blocks = TWIN_MAX_WIRE_BYTES / BLOCK_BYTES;
        assert_eq!(max_blocks, 1_783);
        let under = crate::test_support::lcg_rgb_image(28, (max_blocks * 28) as u32, 11);
        let over = crate::test_support::lcg_rgb_image(224, ((max_blocks + 1) / 8 * 28) as u32, 23);

        for (label, img, expect_bytes, expect_twin) in [
            (
                "muse_spark_largest_le_16mib",
                &under,
                max_blocks * BLOCK_BYTES,
                usize::from(has_twin) * max_blocks * 4 * 3,
            ),
            (
                "muse_spark_smallest_gt_16mib",
                &over,
                (max_blocks + 1) * BLOCK_BYTES,
                0,
            ),
        ] {
            let two_pass = proc.preprocess(&[img]).unwrap();
            let want = two_pass.encoder_input.write_as(EncoderDtype::BFloat16);
            assert_eq!(want.len(), expect_bytes, "{label}");
            let one_pass_before = one_pass_wire_probe::count();
            let (calls, wire) = execution::on_caller(|| {
                let before = twin14_probe::count();
                let out = proc
                    .preprocess_wire(&[img], EncoderDtype::BFloat16)
                    .unwrap()
                    .unwrap();
                (twin14_probe::count() - before, out)
            });
            assert_eq!(
                one_pass_wire_probe::count() - one_pass_before,
                1,
                "{label}: one-pass road"
            );
            assert_eq!(calls, expect_twin, "{label}: twin14 call count");
            assert_same_model_specific(&wire.model_specific, &two_pass.model_specific, label);
            assert_same_bytes(
                &wire.encoder_input.write_as(EncoderDtype::BFloat16),
                &want,
                label,
            );
        }

        let default_proc = MuseSparkVisionProcessor::new();
        let hd = crate::test_support::lcg_rgb_image(1920, 1080, 37);
        let hd_two = default_proc.preprocess(&[&hd]).unwrap();
        let one_pass_before = one_pass_wire_probe::count();
        let hd_wire = default_proc
            .preprocess_wire(&[&hd], EncoderDtype::BFloat16)
            .unwrap()
            .unwrap();
        assert_eq!(
            one_pass_wire_probe::count() - one_pass_before,
            1,
            "hd_1080p: one-pass road"
        );
        let hd_want = hd_two.encoder_input.write_as(EncoderDtype::BFloat16);
        assert!(hd_want.len() > TWIN_MAX_WIRE_BYTES);
        assert_eq!(hd_wire.encoder_input.shape(), hd_two.encoder_input.shape());
        assert_eq!(hd_wire.feature_token_counts, hd_two.feature_token_counts);
        assert_eq!(hd_wire.item_sizes, hd_two.item_sizes);
        assert_same_model_specific(&hd_wire.model_specific, &hd_two.model_specific, "hd_1080p");
        assert_same_bytes(
            &hd_wire.encoder_input.write_as(EncoderDtype::BFloat16),
            &hd_want,
            "hd_1080p",
        );
    }

    #[test]
    fn one_pass_bf16_wire_seeded_shape_and_batch_sweep() {
        use crate::test_support::assert_same_bytes;

        const SEED: u64 = 0x5EED_CAFE_1484_0002;
        static TEST_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        let proc = MuseSparkVisionProcessor::new();
        let writer = WireWriter::new(&proc.norm, EncoderDtype::BFloat16).unwrap();

        let mut rng = SEED;
        let mut next = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        // 64 seeded shapes & batches (1..=8) spanning 1:1..40:1, sides 1..=4096, around the
        // 256 KiB floor and 4 MiB split gate, plus forced task counts 1..=8 on a split shape.
        let fixed: [(u32, u32); 16] = [
            (1, 1),
            (4096, 102),
            (102, 4096),
            (256, 256),
            (280, 308),
            (307, 307),
            (308, 308),
            (315, 300),
            (420, 420),
            (599, 599),
            (600, 600),
            (640, 640),
            (1024, 768),
            (1920, 1080),
            (320, 20),
            (20, 320),
        ];
        let ratios: [(u32, u32); 7] = [(1, 1), (16, 9), (9, 16), (1, 8), (8, 1), (1, 40), (40, 1)];
        let mut pool_imgs: Vec<DynamicImage> = fixed
            .iter()
            .enumerate()
            .map(|(i, &(w, h))| synth_pattern(w, h, (i as u32).wrapping_mul(17).wrapping_add(3)))
            .collect();
        for i in fixed.len()..48 {
            let (rw, rh) = ratios[i % ratios.len()];
            let max_base = ((262_144 / (rw * rh)).isqrt()).clamp(1, 400);
            let base = 1 + (next() as u32 % max_base);
            let w = (base * rw).clamp(1, 4096);
            let h = (base * rh).clamp(1, 4096);
            pool_imgs.push(synth_pattern(w, h, (next() & 0xff) as u32));
        }

        buffer_pool::with_pool(&TEST_POOL, || {
            let unpooled_bf16 = |inputs: &PreprocessedEncoderInputs| -> Vec<u8> {
                let view = inputs.encoder_input.view();
                let mut buf = vec![0x11_u8; view.len() * EncoderDtype::BFloat16.element_size()];
                view.write_into(EncoderDtype::BFloat16, &mut buf).unwrap();
                buf
            };
            let mut pooled_singles = 0usize;
            for (i, img) in pool_imgs.iter().enumerate() {
                let plan = proc
                    .image
                    .plan(img.height() as usize, img.width() as usize)
                    .unwrap();
                let expect_one_pass = usize::from(takes_one_pass_wire(plan));
                let before = one_pass_wire_probe::count();
                let wire = proc
                    .preprocess_wire(&[img], EncoderDtype::BFloat16)
                    .unwrap()
                    .unwrap();
                let delta = one_pass_wire_probe::count() - before;
                assert_eq!(
                    delta,
                    expect_one_pass,
                    "seed={SEED:#x} single={i} {}x{} one-pass probe mismatch",
                    img.width(),
                    img.height()
                );
                pooled_singles += delta;
                let two = proc.preprocess(&[img]).unwrap();
                let ctx = format!("seed={SEED:#x} single={i} {}x{}", img.width(), img.height());
                assert_same_model_specific(&wire.model_specific, &two.model_specific, &ctx);
                let got = wire
                    .encoder_input
                    .into_bytes_as(EncoderDtype::BFloat16)
                    .unwrap();
                let want = unpooled_bf16(&two);
                assert_same_bytes(&got, &want, &ctx);
                buffer_pool::recycle(got);
            }
            assert_eq!(pooled_singles, 20, "seed={SEED:#x} eligible singles count");

            // 8 same-size RGB8 batches (lengths 1..=8, every len >= 2 builds ReuseBuf::Pooled)
            // + 8 mixed-size above-floor batches (lengths 2..=8, one-pass with unpooled resize).
            const ABOVE_FLOOR: [usize; 8] = [1, 2, 6, 7, 8, 9, 10, 11];
            const RESIZED_ABOVE: [usize; 5] = [7, 1, 9, 10, 11];
            for idx in RESIZED_ABOVE {
                let img = &pool_imgs[idx];
                let plan = proc
                    .image
                    .plan(img.height() as usize, img.width() as usize)
                    .unwrap();
                assert!(takes_one_pass_wire(plan), "idx {idx} must clear 256 KiB");
                assert_ne!(
                    (plan.width, plan.height),
                    (img.width() as usize, img.height() as usize),
                    "idx {idx} must require resize so ReuseBuf::Pooled is built"
                );
            }
            for b in 0..16_usize {
                let same_size = b < 8;
                let count = if same_size { 1 + b } else { 2 + (b % 7) };
                let mut batch: Vec<&DynamicImage> = Vec::with_capacity(count);
                if same_size {
                    let pick = RESIZED_ABOVE[b % RESIZED_ABOVE.len()];
                    batch.resize(count, &pool_imgs[pick]);
                } else {
                    let first = RESIZED_ABOVE[b % RESIZED_ABOVE.len()];
                    let other = RESIZED_ABOVE[(b + 1) % RESIZED_ABOVE.len()];
                    batch.push(&pool_imgs[first]);
                    batch.push(&pool_imgs[other]);
                    while batch.len() < count {
                        let pick =
                            ABOVE_FLOOR[((next() as usize) + b + batch.len()) % ABOVE_FLOOR.len()];
                        batch.push(&pool_imgs[pick]);
                    }
                }
                let _ = TEST_POOL.trim_if_quiet();
                let _ = TEST_POOL.trim_if_quiet();
                assert_eq!(TEST_POOL.held(), 0);
                let before = one_pass_wire_probe::count();
                let wire = proc
                    .preprocess_wire(&batch, EncoderDtype::BFloat16)
                    .unwrap()
                    .unwrap();
                assert_eq!(
                    one_pass_wire_probe::count() - before,
                    1,
                    "seed={SEED:#x} eligible batch={b} len={count} must take one-pass road"
                );
                #[cfg(target_arch = "x86_64")]
                if same_size && count >= 2 {
                    let p_plan = proc
                        .image
                        .plan(batch[0].height() as usize, batch[0].width() as usize)
                        .unwrap();
                    let pair_cap =
                        buffer_pool::allocation_capacity(frame_byte_len(p_plan).unwrap());
                    assert!(
                        TEST_POOL.held() >= pair_cap,
                        "seed={SEED:#x} batch={b} len={count} must recycle ReuseBuf::Pooled"
                    );
                } else if !same_size {
                    assert_eq!(
                        TEST_POOL.held(),
                        0,
                        "seed={SEED:#x} mixed-size batch={b} must stay unpooled"
                    );
                }
                let two = proc.preprocess(&batch).unwrap();
                let ctx = format!("seed={SEED:#x} eligible_batch={b} len={count}");
                assert_same_model_specific(&wire.model_specific, &two.model_specific, &ctx);
                let got = wire
                    .encoder_input
                    .into_bytes_as(EncoderDtype::BFloat16)
                    .unwrap();
                let want = unpooled_bf16(&two);
                assert_same_bytes(&got, &want, &ctx);
                buffer_pool::recycle(got);
            }

            // 4 explicit fallback-control mixed batches containing a below-floor frame.
            let controls: [[usize; 2]; 4] = [[7, 0], [8, 3], [9, 4], [10, 5]];
            for (c, [hi, lo]) in controls.into_iter().enumerate() {
                let batch = [&pool_imgs[hi], &pool_imgs[lo]];
                let before = one_pass_wire_probe::count();
                let wire = proc
                    .preprocess_wire(&batch, EncoderDtype::BFloat16)
                    .unwrap()
                    .unwrap();
                assert_eq!(
                    one_pass_wire_probe::count() - before,
                    0,
                    "seed={SEED:#x} fallback control={c} must stay on two-pass road"
                );
                let two = proc.preprocess(&batch).unwrap();
                let ctx = format!("seed={SEED:#x} fallback_control={c}");
                assert_same_model_specific(&wire.model_specific, &two.model_specific, &ctx);
                let got = wire
                    .encoder_input
                    .into_bytes_as(EncoderDtype::BFloat16)
                    .unwrap();
                let want = unpooled_bf16(&two);
                assert_same_bytes(&got, &want, &ctx);
                buffer_pool::recycle(got);
            }

            // Forced task counts 1..=8 on a pooled resized split-eligible frame.
            let split_img = &pool_imgs[11];
            let plan = proc
                .image
                .plan(split_img.height() as usize, split_img.width() as usize)
                .unwrap();
            let (w, h, rgb) = pil_rgb_bytes(split_img);
            let frame = resized_frame(rgb, w, h, plan, true, true).unwrap();
            let out_bytes = plan.grid_h * plan.grid_w * proc.image.patch_features() * 2;
            let mut ref_out = vec![0xA5u8; out_bytes];
            patchify_image_wire(
                frame.as_slice(),
                plan,
                proc.image,
                &writer,
                &mut [],
                &mut ref_out,
                1,
            );
            for tasks in 2..=8 {
                let mut got = vec![0x5Au8; out_bytes];
                patchify_image_wire(
                    frame.as_slice(),
                    plan,
                    proc.image,
                    &writer,
                    &mut [],
                    &mut got,
                    tasks,
                );
                assert_same_bytes(&got, &ref_out, &format!("seed={SEED:#x} tasks={tasks}"));
            }
            drop(frame);

            let _ = TEST_POOL.trim_if_quiet();
            let _ = TEST_POOL.trim_if_quiet();
            assert_eq!(TEST_POOL.held(), 0, "private sweep pool must drain to 0");
        });
    }

    #[test]
    fn one_pass_bf16_wire_every_fallible_point_returns_pooled_buffers() {
        static TEST_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        const FALLIBLE_POINTS: usize =
            if cfg!(all(target_arch = "x86_64", target_pointer_width = "64")) {
                5
            } else {
                2
            };
        let no_resize_cfg = PreProcessorConfig::from_json(
            r#"{"do_resize":false,"patch_size":14,"merge_size":2,"temporal_patch_size":2}"#,
        )
        .unwrap();
        let no_resize = MuseSparkVisionProcessor::from_preprocessor_config(&no_resize_cfg);

        let img_aligned = synth_pattern(308, 308, 91);
        let img_unaligned = synth_pattern(315, 300, 92);
        #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
        let (proc, writer, img_pair_a, img_pair_b, plan_315, overflow_plan) = {
            let proc = MuseSparkVisionProcessor::new();
            let writer = WireWriter::new(&proc.norm, EncoderDtype::BFloat16).unwrap();
            let plan_315 = proc.image.plan(300, 315).unwrap();
            let overflow_plan = ResizePlan {
                width: (1usize << 60) + 364,
                height: (1usize << 32) + 308,
                grid_h: plan_315.grid_h,
                grid_w: plan_315.grid_w,
                tokens: plan_315.tokens,
            };
            (
                proc,
                writer,
                synth_pattern(350, 315, 93),
                synth_pattern(350, 315, 94),
                plan_315,
                overflow_plan,
            )
        };

        let seed_classes = || {
            for len in [512 << 10, 2 << 20, 4 << 20] {
                let b = buffer_pool::take(len);
                buffer_pool::recycle(b);
            }
        };

        buffer_pool::with_pool(&TEST_POOL, || {
            let mut checked = 0usize;

            // Point 1: single-image `!do_resize` error after wire `out` is taken.
            seed_classes();
            let before = TEST_POOL.held();
            let err = no_resize
                .preprocess_wire(&[&img_unaligned], EncoderDtype::BFloat16)
                .unwrap()
                .unwrap_err();
            assert!(matches!(err, TransformError::ShapeError(_)));
            assert_eq!(TEST_POOL.held(), before, "point 1: single !do_resize");
            checked += 1;

            // Point 2: mid-batch `!do_resize` error on image 2 after wire `out` is taken.
            let before = TEST_POOL.held();
            let err = no_resize
                .preprocess_wire(&[&img_aligned, &img_unaligned], EncoderDtype::BFloat16)
                .unwrap()
                .unwrap_err();
            assert!(matches!(err, TransformError::ShapeError(_)));
            assert_eq!(TEST_POOL.held(), before, "point 2: mid-batch !do_resize");
            checked += 1;

            #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
            {
                // Point 3: `frame_byte_len` overflow inside same-size `run.shared` branch.
                let before = TEST_POOL.held();
                let err = proc
                    .preprocess_images_with_plans(
                        &[&img_pair_a, &img_pair_b],
                        &[overflow_plan, overflow_plan],
                        Some((EncoderDtype::BFloat16, &writer)),
                    )
                    .unwrap_err();
                assert!(matches!(err, TransformError::ShapeError(_)));
                assert_eq!(TEST_POOL.held(), before, "point 3: run.shared len overflow");
                checked += 1;

                // Point 4: `frame_byte_len` overflow inside `resized_frame(..., pooled = true)`.
                let before = TEST_POOL.held();
                let err = proc
                    .preprocess_images_with_plans(
                        &[&img_unaligned],
                        &[overflow_plan],
                        Some((EncoderDtype::BFloat16, &writer)),
                    )
                    .unwrap_err();
                assert!(matches!(err, TransformError::ShapeError(_)));
                assert_eq!(TEST_POOL.held(), before, "point 4: resized_frame overflow");
                checked += 1;

                // Point 5: `resize_lanczos_torch_aa_rgb_into_pooled` error AFTER take.
                let before = TEST_POOL.held();
                let err = resized_frame(
                    std::borrow::Cow::Borrowed(&[0u8; 3]),
                    315,
                    300,
                    plan_315,
                    true,
                    true,
                )
                .err()
                .expect("short RGB source must fail Lanczos resize after PooledFrame take");
                assert!(matches!(err, TransformError::ShapeError(_)));
                assert_eq!(
                    TEST_POOL.held(),
                    before,
                    "point 5: Lanczos resize error must return PooledFrame"
                );
                checked += 1;
            }

            assert_eq!(checked, FALLIBLE_POINTS);
            let _ = TEST_POOL.trim_if_quiet();
            let _ = TEST_POOL.trim_if_quiet();
            assert_eq!(TEST_POOL.held(), 0);
        });
    }

    #[test]
    fn one_pass_bf16_wire_non_rgb_color_types_match_two_pass() {
        use image::{ImageBuffer, Luma, LumaA, Rgb, Rgba};

        use crate::test_support::assert_same_bytes;

        static TEST_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        let proc = MuseSparkVisionProcessor::new();
        let (w, h) = (315_u32, 300_u32);
        let imgs: [(&str, DynamicImage); 10] = [
            (
                "luma8",
                DynamicImage::ImageLuma8(ImageBuffer::from_fn(w, h, |x, y| {
                    Luma([((x * 7 + y * 13) & 0xff) as u8])
                })),
            ),
            (
                "lumaa8",
                DynamicImage::ImageLumaA8(ImageBuffer::from_fn(w, h, |x, y| {
                    LumaA([((x * 5 + y * 11) & 0xff) as u8, ((x ^ y) & 0xff) as u8])
                })),
            ),
            ("rgb8", synth_pattern(w, h, 101)),
            (
                "rgba8",
                DynamicImage::ImageRgba8(ImageBuffer::from_fn(w, h, |x, y| {
                    Rgba([
                        (x * 3) as u8,
                        (y * 5) as u8,
                        ((x + y) * 7) as u8,
                        ((x ^ y) & 0xff) as u8,
                    ])
                })),
            ),
            (
                "luma16",
                DynamicImage::ImageLuma16(ImageBuffer::from_fn(w, h, |x, y| {
                    Luma([((x * 9 + y * 17) % 320) as u16])
                })),
            ),
            (
                "lumaa16",
                DynamicImage::ImageLumaA16(ImageBuffer::from_fn(w, h, |x, y| {
                    LumaA([((x * 11 + y * 19) % 320) as u16, u16::MAX])
                })),
            ),
            (
                "rgb16",
                DynamicImage::ImageRgb16(ImageBuffer::from_fn(w, h, |x, y| {
                    Rgb([(x * 257) as u16, (y * 257) as u16, ((x ^ y) * 257) as u16])
                })),
            ),
            (
                "rgba16",
                DynamicImage::ImageRgba16(ImageBuffer::from_fn(w, h, |x, y| {
                    Rgba([
                        (x * 257) as u16,
                        (y * 257) as u16,
                        ((x + y) * 257) as u16,
                        u16::MAX,
                    ])
                })),
            ),
            (
                "rgb32f",
                DynamicImage::ImageRgb32F(ImageBuffer::from_fn(w, h, |x, y| {
                    Rgb([
                        (x % 256) as f32 / 255.0,
                        (y % 256) as f32 / 255.0,
                        ((x + y) % 256) as f32 / 255.0,
                    ])
                })),
            ),
            (
                "rgba32f",
                DynamicImage::ImageRgba32F(ImageBuffer::from_fn(w, h, |x, y| {
                    Rgba([
                        (x % 256) as f32 / 255.0,
                        (y % 256) as f32 / 255.0,
                        ((x ^ y) % 256) as f32 / 255.0,
                        1.0,
                    ])
                })),
            ),
        ];

        buffer_pool::with_pool(&TEST_POOL, || {
            for (name, img) in &imgs {
                for (kind, batch) in [("single", vec![img]), ("pair", vec![img, img])] {
                    let _ = TEST_POOL.trim_if_quiet();
                    let _ = TEST_POOL.trim_if_quiet();
                    let wire = proc
                        .preprocess_wire(&batch, EncoderDtype::BFloat16)
                        .unwrap()
                        .unwrap();
                    if *name != "rgb8" {
                        assert_eq!(
                            TEST_POOL.held(),
                            0,
                            "non-RGB8 ({name} {kind}) must keep resize buffers unpooled"
                        );
                    }
                    let two = proc.preprocess(&batch).unwrap();
                    let view = two.encoder_input.view();
                    let mut want =
                        vec![0x11_u8; view.len() * EncoderDtype::BFloat16.element_size()];
                    view.write_into(EncoderDtype::BFloat16, &mut want).unwrap();
                    let got = wire
                        .encoder_input
                        .into_bytes_as(EncoderDtype::BFloat16)
                        .unwrap();
                    assert_same_bytes(&got, &want, &format!("{name}_{kind}"));
                    buffer_pool::recycle(got);
                }
            }
            let _ = TEST_POOL.trim_if_quiet();
            let _ = TEST_POOL.trim_if_quiet();
            assert_eq!(TEST_POOL.held(), 0);
        });
    }
}
