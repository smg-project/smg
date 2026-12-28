use std::{borrow::Cow, collections::TryReserveError};

use image::{imageops::FilterType, DynamicImage, GenericImageView};
use ndarray::Array2;
#[cfg(test)]
use ndarray::Array3;

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
use crate::pixel_convert::{F32Formula, VerifiedBf16Affine};
use crate::{
    buffer_pool,
    encoder_inputs::{EncoderDtype, EncoderInput, PixelNorm},
    pixel_convert::{F16Formula, F16FormulaVerdict, StripWriter, WireWriter},
    types::RgbFrameRef,
    vision::{
        execution::{scope as parallel_scope, task_count},
        preprocessor_config::PreProcessorConfig,
        processor::{
            reserve_video_buffer, ModelSpecificValue, PreprocessedEncoderInputs, VideoBuffer,
            VideoClipOptions, VisionPreProcessor,
        },
        rgb_runs,
        transforms::{
            buffer_over_decoder_limit, par_threads, pil_to_filter, resize, resize_bicubic_torch_aa,
            resize_bicubic_torch_aa_pooled, resize_bicubic_torch_aa_rgb, resize_rgb_bytes,
            rgb_bytes, round_half_to_even, ClipBicubic, ClipResizeScratch, TransformError,
            TENSOR_PIXEL_BYTES,
        },
    },
};

#[derive(Debug, Clone)]
pub(crate) struct QwenVLConfig {
    pub patch_size: usize,
    pub merge_size: usize,
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub video_min_pixels: usize,
    pub video_max_pixels: usize,
    pub video_resize_mode: QwenVideoResizeMode,
    pub temporal_patch_size: usize,
    pub mean: [f64; 3],
    pub std: [f64; 3],
    pub model_name: &'static str,
}

impl QwenVLConfig {
    #[inline]
    fn channel_block(&self) -> usize {
        self.temporal_patch_size * self.patch_size * self.patch_size
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum QwenVideoResizeMode {
    TotalVolume,
    PerFrame,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum QwenVideoTiming {
    SampledRate,
    FixedRate(f64),
}

#[derive(Clone)]
struct VideoFrameRgb<'a> {
    width: usize,
    height: usize,
    data: Cow<'a, [u8]>,
}

struct QwenImagePlan {
    target_width: u32,
    target_height: u32,
    needs_resize: bool,
    grid_t: usize,
    grid_h: usize,
    grid_w: usize,
    num_patches: usize,
    patch_values: usize,
    tokens: usize,
}

impl QwenImagePlan {
    /// On x86-64 BICUBIC resizes into a pooled buffer the caller offers back via
    /// [`buffer_pool::recycle_image`] once the patches are laid out.
    fn resized(&self, image: &DynamicImage, filter: FilterType) -> Option<DynamicImage> {
        self.needs_resize.then(|| {
            if filter == FilterType::CatmullRom {
                resize_bicubic_torch_aa_pooled(image, self.target_width, self.target_height)
            } else {
                resize(image, self.target_width, self.target_height, filter)
            }
        })
    }
}

struct QwenVideoPlan {
    original_size: (u32, u32),
    target_width: u32,
    target_height: u32,
    grid_t: usize,
    grid_h: usize,
    grid_w: usize,
    patch_features: usize,
    num_patches: usize,
    output_values: usize,
    tokens: usize,
    second_per_grid: f32,
    filter: FilterType,
    do_resize: bool,
    norm: PixelNorm,
}

impl QwenVideoPlan {
    fn shared_resize(&self, frames: usize, width: u32, height: u32) -> Option<ClipBicubic> {
        if self.do_resize && self.filter == FilterType::CatmullRom {
            let target = (self.target_width, self.target_height);
            ClipBicubic::torch_aa(frames, (width, height), target)
        } else {
            None
        }
    }
}

/// Rescale then normalize, each only when its flag is on; with both on, mean and std are scaled
/// into byte units in `f32`, which rounds differently from scaling the byte first.
pub(super) fn pixel_norm(
    config: &PreProcessorConfig,
    default_mean: [f64; 3],
    default_std: [f64; 3],
    channel_block: usize,
) -> PixelNorm {
    let mean = config
        .image_mean
        .as_ref()
        .filter(|values| values.len() >= 3)
        .map(|values| [values[0], values[1], values[2]])
        .unwrap_or(default_mean);
    let std = config
        .image_std
        .as_ref()
        .filter(|values| values.len() >= 3)
        .map(|values| [values[0], values[1], values[2]])
        .unwrap_or(default_std);
    let do_normalize = config.do_normalize.unwrap_or(true);
    let do_rescale = config.do_rescale.unwrap_or(true);
    let rescale_factor = config.get_rescale_factor();
    let (scale, offset, divisor) = match (do_rescale, do_normalize) {
        (true, true) => {
            let into_bytes = (1.0 / rescale_factor) as f32;
            (
                1.0,
                std::array::from_fn(|channel| mean[channel] as f32 * into_bytes),
                std::array::from_fn(|channel| std[channel] as f32 * into_bytes),
            )
        }
        (true, false) => (rescale_factor as f32, [0.0; 3], [1.0; 3]),
        (false, true) => (
            1.0,
            std::array::from_fn(|channel| mean[channel] as f32),
            std::array::from_fn(|channel| std[channel] as f32),
        ),
        (false, false) => (1.0, [0.0; 3], [1.0; 3]),
    };
    PixelNorm {
        scale,
        offset,
        divisor,
        channel_block,
    }
}

const PLANES_SCRATCH: usize = 3 * 32 * 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SubPatchSplit {
    Rows,
    Short,
    Whole,
}

impl SubPatchSplit {
    fn for_image(patch_size: usize) -> Self {
        match patch_size {
            0..rgb_runs::SHORT_RUN => Self::Rows,
            rgb_runs::SHORT_RUN..rgb_runs::WHOLE_RUN => Self::Short,
            _ => Self::Whole,
        }
    }

    fn for_video(patch_size: usize) -> Self {
        if (rgb_runs::SHORT_RUN..rgb_runs::WHOLE_RUN).contains(&patch_size) {
            Self::Short
        } else {
            Self::Whole
        }
    }
}

trait SplitSubPatch {
    fn split(
        splitter: rgb_runs::RgbSplitter,
        raw: &[u8],
        width: usize,
        first: usize,
        patch_size: usize,
        planes: [&mut [u8]; 3],
    );

    #[inline(always)]
    fn split_copies(
        splitter: rgb_runs::RgbSplitter,
        raw: &[u8],
        width: usize,
        first: usize,
        patch_size: usize,
        copies: usize,
        [red, green, blue]: [&mut [u8]; 3],
    ) {
        let plane = patch_size * patch_size;
        for tp in 0..copies {
            let at = tp * plane..(tp + 1) * plane;
            Self::split(
                splitter,
                raw,
                width,
                first,
                patch_size,
                [&mut red[at.clone()], &mut green[at.clone()], &mut blue[at]],
            );
        }
    }
}

struct SplitByRows;
struct SplitShortRows;
struct SplitWholeRows;

impl SplitSubPatch for SplitByRows {
    #[inline(always)]
    fn split(
        splitter: rgb_runs::RgbSplitter,
        raw: &[u8],
        width: usize,
        first: usize,
        patch_size: usize,
        [red, green, blue]: [&mut [u8]; 3],
    ) {
        for py in 0..patch_size {
            let row = first + py * width;
            let at = py * patch_size;
            splitter.split(
                &raw[row * 3..(row + patch_size) * 3],
                &mut red[at..at + patch_size],
                &mut green[at..at + patch_size],
                &mut blue[at..at + patch_size],
            );
        }
    }

    #[inline(always)]
    fn split_copies(
        splitter: rgb_runs::RgbSplitter,
        raw: &[u8],
        width: usize,
        first: usize,
        patch_size: usize,
        copies: usize,
        [red, green, blue]: [&mut [u8]; 3],
    ) {
        for py in 0..patch_size {
            let row = first + py * width;
            let pixels = &raw[row * 3..(row + patch_size) * 3];
            for tp in 0..copies {
                let at = tp * patch_size * patch_size + py * patch_size;
                splitter.split(
                    pixels,
                    &mut red[at..at + patch_size],
                    &mut green[at..at + patch_size],
                    &mut blue[at..at + patch_size],
                );
            }
        }
    }
}

#[inline]
fn sub_patch_rows(raw: &[u8], width: usize, first: usize, patch_size: usize) -> &[u8] {
    debug_assert!(
        patch_size > 0,
        "a sub-patch has rows: a zero patch size is refused before any band is laid out"
    );
    let end = first + (patch_size - 1) * width + patch_size;
    &raw[first * 3..end * 3]
}

impl SplitSubPatch for SplitShortRows {
    #[inline(always)]
    fn split(
        splitter: rgb_runs::RgbSplitter,
        raw: &[u8],
        width: usize,
        first: usize,
        patch_size: usize,
        [red, green, blue]: [&mut [u8]; 3],
    ) {
        splitter.split_rows_short(&raw[first * 3..], width, red, green, blue, patch_size);
    }
}

impl SplitSubPatch for SplitWholeRows {
    #[inline(always)]
    fn split(
        splitter: rgb_runs::RgbSplitter,
        raw: &[u8],
        width: usize,
        first: usize,
        patch_size: usize,
        [red, green, blue]: [&mut [u8]; 3],
    ) {
        splitter.split_rows(
            sub_patch_rows(raw, width, first, patch_size),
            width,
            red,
            green,
            blue,
            patch_size,
        );
    }
}

macro_rules! with_split {
    ($split:expr, $S:ident => $body:expr) => {
        match $split {
            SubPatchSplit::Rows => {
                type $S = SplitByRows;
                $body
            }
            SubPatchSplit::Short => {
                type $S = SplitShortRows;
                $body
            }
            SubPatchSplit::Whole => {
                type $S = SplitWholeRows;
                $body
            }
        }
    };
}

fn dispatch_patch_blocks<T: Send + Sync>(
    region: &mut [T],
    n_blocks: usize,
    block_out: usize,
    write_blocks: impl Fn(usize, &mut [T]) + Sync,
) {
    let nthreads = par_threads(size_of_val(region), n_blocks);
    dispatch_patch_blocks_with_threads(region, n_blocks, block_out, nthreads, write_blocks);
}

#[inline(always)]
fn dispatch_patch_blocks_with_threads<T: Send + Sync>(
    region: &mut [T],
    n_blocks: usize,
    block_out: usize,
    nthreads: usize,
    write_blocks: impl Fn(usize, &mut [T]) + Sync,
) {
    if nthreads <= 1 {
        write_blocks(0, region);
        return;
    }

    let chunk_blocks = n_blocks.div_ceil(nthreads);
    parallel_scope(|scope| {
        let write_blocks = &write_blocks;
        let mut rest = region;
        let mut block_start = 0usize;
        while block_start < n_blocks {
            let blocks = chunk_blocks.min(n_blocks - block_start);
            let (band, tail) = rest.split_at_mut(blocks * block_out);
            rest = tail;
            let start = block_start;
            scope.spawn(move |_| write_blocks(start, band));
            block_start += blocks;
        }
    });
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
fn dispatch_fused_patch_grid(
    output: &mut [u8],
    n_blocks: usize,
    block_bytes: usize,
    write_band: impl Fn(usize, &mut [u8]) -> bool + Sync,
) -> bool {
    let nthreads = par_threads(output.len(), n_blocks);
    dispatch_fused_patch_grid_with_threads(output, n_blocks, block_bytes, nthreads, write_band)
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[inline(always)]
fn dispatch_fused_patch_grid_with_threads(
    output: &mut [u8],
    n_blocks: usize,
    block_bytes: usize,
    nthreads: usize,
    write_band: impl Fn(usize, &mut [u8]) -> bool + Sync,
) -> bool {
    use std::sync::atomic::{AtomicBool, Ordering};

    use crate::pixel_convert::avx2;

    if !avx2::detected() {
        return false;
    }
    let all_wrote = AtomicBool::new(true);
    dispatch_patch_blocks_with_threads(
        output,
        n_blocks,
        block_bytes,
        nthreads,
        |block_start, band| {
            if !write_band(block_start, band) {
                all_wrote.store(false, Ordering::Relaxed);
            }
        },
    );
    all_wrote.load(Ordering::Relaxed)
}

fn resize_rgb_frame_to_raw(
    frame: RgbFrameRef<'_>,
    target_width: u32,
    target_height: u32,
    filter: FilterType,
) -> Result<Vec<u8>, TransformError> {
    let resized = if filter == FilterType::CatmullRom {
        resize_bicubic_torch_aa_rgb(
            frame.data,
            frame.width,
            frame.height,
            target_width,
            target_height,
        )?
    } else {
        resize_rgb_bytes(
            frame.data,
            frame.width,
            frame.height,
            target_width,
            target_height,
            filter,
        )?
    };
    Ok(resized.into_raw())
}

#[derive(Clone)]
enum ChunkFrame<'a> {
    Slot(usize),
    Bytes(Cow<'a, [u8]>),
}

fn prepare_video_rgb_chunk<'a>(
    frames: &[RgbFrameRef<'a>],
    (temporal_index, temporal_patch_size): (usize, usize),
    plan: &QwenVideoPlan,
    shared: Option<&ClipBicubic>,
    scratch: &'a mut ClipResizeScratch,
    refused: impl Fn(TryReserveError) -> TransformError,
) -> Result<Vec<VideoFrameRgb<'a>>, TransformError> {
    let mut entries = Vec::with_capacity(temporal_patch_size);
    let mut next_slot = 0_usize;
    prepare_video_frame_chunk(
        frames.len(),
        temporal_index,
        temporal_patch_size,
        &mut entries,
        |frame_index| {
            let frame = frames[frame_index];
            let kind = if plan.do_resize
                && (frame.width != plan.target_width || frame.height != plan.target_height)
            {
                if shared
                    .map(|k| {
                        scratch.resize_slot(k, frame.width, frame.height, frame.data, next_slot)
                    })
                    .transpose()
                    .map_err(&refused)?
                    .unwrap_or(false)
                {
                    let slot = next_slot;
                    next_slot += 1;
                    ChunkFrame::Slot(slot)
                } else {
                    scratch.drop_slots_from(next_slot);
                    ChunkFrame::Bytes(Cow::Owned(resize_rgb_frame_to_raw(
                        frame,
                        plan.target_width,
                        plan.target_height,
                        plan.filter,
                    )?))
                }
            } else {
                ChunkFrame::Bytes(Cow::Borrowed(frame.data))
            };
            let (w, h) = match kind {
                ChunkFrame::Bytes(Cow::Borrowed(_)) => {
                    (frame.width as usize, frame.height as usize)
                }
                _ => (plan.target_width as usize, plan.target_height as usize),
            };
            Ok((w, h, kind))
        },
    )?;
    Ok(entries
        .into_iter()
        .map(|(width, height, kind)| VideoFrameRgb {
            width,
            height,
            data: match kind {
                ChunkFrame::Slot(slot) => Cow::Borrowed(scratch.slot(slot)),
                ChunkFrame::Bytes(data) => data,
            },
        })
        .collect())
}

impl QwenVideoPlan {
    fn reserve_buffers(&self) -> Result<(), TransformError> {
        reserve_video_buffer(VideoBuffer::OutputElements(self.output_values))?;
        if self.do_resize && self.original_size != (self.target_width, self.target_height) {
            // Parallel temporal groups can hold resized RGB frames together. The
            // patch count includes every padded RGB frame, bounding their bytes.
            reserve_video_buffer(VideoBuffer::ScratchBytes(self.output_values))?;
        }
        Ok(())
    }
}

fn prepare_video_frame_chunk<T: Clone>(
    frame_count: usize,
    temporal_index: usize,
    temporal_patch_size: usize,
    prepared: &mut Vec<T>,
    mut prepare_frame: impl FnMut(usize) -> Result<T, TransformError>,
) -> Result<(), TransformError> {
    prepared.clear();
    let mut previous_frame_index = None;
    for temporal_offset in 0..temporal_patch_size {
        let frame_index =
            (temporal_index * temporal_patch_size + temporal_offset).min(frame_count - 1);
        if previous_frame_index == Some(frame_index) {
            if let Some(previous) = prepared.last().cloned() {
                prepared.push(previous);
                continue;
            }
        }
        prepared.push(prepare_frame(frame_index)?);
        previous_frame_index = Some(frame_index);
    }
    Ok(())
}

fn resize_dynamic_frame_to_raw(
    frame: &DynamicImage,
    target_width: u32,
    target_height: u32,
    filter: FilterType,
    shared: Option<&ClipBicubic>,
) -> (usize, usize, Vec<u8>) {
    let (width, height) = frame.dimensions();
    let shared = shared
        .filter(|pair| pair.takes(width, height))
        .and_then(|pair| pair.resize(width, height, &rgb_bytes(frame).2));
    if let Some(resized) = shared {
        return (target_width as usize, target_height as usize, resized);
    }
    let resized = if filter == FilterType::CatmullRom {
        resize_bicubic_torch_aa(frame, target_width, target_height)
    } else {
        resize(frame, target_width, target_height, filter)
    };
    let (width, height) = (resized.width() as usize, resized.height() as usize);
    (width, height, resized.into_rgb8().into_raw())
}

/// Generic Qwen VL image processor.
#[derive(Debug, Clone)]
pub struct QwenVLProcessorBase {
    config: QwenVLConfig,
    allow_video_dimensions_below_factor: bool,
    raise_rounded_sides_to_factor: bool,
    video_timing: QwenVideoTiming,
    /// A frame size `(height, width)` the family planned for one clip, taken
    /// in place of the size `smart_resize_video` gives.
    video_frame_target: Option<(usize, usize)>,
    transforms: QwenTransforms,
}

#[derive(Debug, Clone, Copy)]
struct QwenTransforms {
    filter: FilterType,
    do_resize: bool,
    norm: PixelNorm,
    f16_formula: F16FormulaVerdict,
}

impl QwenTransforms {
    fn resolve(geometry: &QwenVLConfig, config: &PreProcessorConfig, prior: Option<&Self>) -> Self {
        let norm = pixel_norm(
            config,
            geometry.mean,
            geometry.std,
            geometry.channel_block(),
        );
        let f16_formula = match prior {
            Some(prev) if same_norm(&prev.norm, &norm) => prev.f16_formula,
            _ => F16FormulaVerdict::for_norm(&norm),
        };
        Self {
            // Qwen2VL/Qwen3VL image processors default to BICUBIC (PIL resample=3) when `resample`
            // is omitted; the global pil_to_filter fallback is bilinear and degrades VLM accuracy.
            filter: pil_to_filter(config.resampling.or(Some(3))),
            do_resize: config.do_resize.unwrap_or(true),
            norm,
            f16_formula,
        }
    }
}

fn same_norm(a: &PixelNorm, b: &PixelNorm) -> bool {
    a.scale.to_bits() == b.scale.to_bits()
        && a.offset.map(f32::to_bits) == b.offset.map(f32::to_bits)
        && a.divisor.map(f32::to_bits) == b.divisor.map(f32::to_bits)
}

impl QwenVLProcessorBase {
    pub(crate) fn new(config: QwenVLConfig) -> Self {
        Self::from_configs(config, &PreProcessorConfig::default())
    }

    pub(crate) fn from_configs(
        config: QwenVLConfig,
        preprocessor_config: &PreProcessorConfig,
    ) -> Self {
        Self {
            transforms: QwenTransforms::resolve(&config, preprocessor_config, None),
            config,
            allow_video_dimensions_below_factor: false,
            raise_rounded_sides_to_factor: false,
            video_timing: QwenVideoTiming::SampledRate,
            video_frame_target: None,
        }
    }

    pub(crate) fn with_preprocessor_config(mut self, config: &PreProcessorConfig) -> Self {
        self.transforms = QwenTransforms::resolve(&self.config, config, Some(&self.transforms));
        self
    }

    pub(crate) fn validate(&self) -> Result<(), TransformError> {
        let config = &self.config;
        for (name, size) in [
            ("patch_size", config.patch_size),
            ("merge_size", config.merge_size),
            ("temporal_patch_size", config.temporal_patch_size),
        ] {
            if size == 0 {
                return Err(TransformError::ShapeError(format!(
                    "{} {name} must be positive",
                    config.model_name
                )));
            }
        }
        Ok(())
    }

    pub(super) fn with_video_max_pixels(mut self, video_max_pixels: usize) -> Self {
        self.config.video_max_pixels = video_max_pixels;
        self
    }

    pub(super) fn with_video_frame_target(mut self, height: usize, width: usize) -> Self {
        self.video_frame_target = Some((height, width));
        self
    }

    pub(super) fn video_frame_target(&self) -> Option<(usize, usize)> {
        self.video_frame_target
    }

    pub(super) fn resizes(&self) -> bool {
        self.transforms.do_resize
    }

    pub(super) fn with_aligned_video_frames(mut self, pixels: usize) -> Self {
        self.config.video_min_pixels = pixels;
        self.config.video_max_pixels = pixels;
        self.config.video_resize_mode = QwenVideoResizeMode::PerFrame;
        self.transforms.do_resize = false;
        self
    }

    pub(crate) fn allow_video_dimensions_below_factor(mut self) -> Self {
        self.allow_video_dimensions_below_factor = true;
        self
    }

    /// The Qwen-VL reference does not raise a side that rounds to zero (a 1x100 image becomes
    /// 28x560); the MiniMax-M3 reference does (28x112), and this opt-in selects that.
    pub(crate) fn raise_rounded_sides_to_factor(mut self) -> Self {
        self.raise_rounded_sides_to_factor = true;
        self
    }

    pub fn patch_size(&self) -> usize {
        self.config.patch_size
    }

    pub fn merge_size(&self) -> usize {
        self.config.merge_size
    }

    pub fn min_pixels(&self) -> usize {
        self.config.min_pixels
    }

    pub fn max_pixels(&self) -> usize {
        self.config.max_pixels
    }

    #[cfg(test)]
    pub(crate) fn video_min_pixels(&self) -> usize {
        self.config.video_min_pixels
    }

    pub(crate) fn video_max_pixels(&self) -> usize {
        self.config.video_max_pixels
    }

    #[cfg(test)]
    pub(crate) fn video_resize_mode(&self) -> QwenVideoResizeMode {
        self.config.video_resize_mode
    }

    pub fn temporal_patch_size(&self) -> usize {
        self.config.temporal_patch_size
    }

    pub(super) fn image_input_elements(&self, width: u32, height: u32) -> Option<usize> {
        let (height, width) = self.smart_resize(height as usize, width as usize).ok()?;
        height
            .checked_mul(width)?
            .checked_mul(3)?
            .checked_mul(self.temporal_patch_size())
    }

    pub(crate) fn with_video_timing(mut self, timing: QwenVideoTiming) -> Self {
        self.video_timing = timing;
        self
    }

    fn plan_video(
        &self,
        frame_count: usize,
        width: u32,
        height: u32,
        clip: &VideoClipOptions,
    ) -> Result<QwenVideoPlan, TransformError> {
        let temporal_patch_size = self.config.temporal_patch_size;
        let padded_frames = frame_count.div_ceil(temporal_patch_size) * temporal_patch_size;
        let sized = self.smart_resize_video(frame_count, height as usize, width as usize)?;
        let (target_height, target_width) = self.video_frame_target.unwrap_or(sized);
        let (grid_t, grid_h, grid_w) =
            self.calculate_grid_thw(target_height, target_width, padded_frames);
        let patch_features =
            3 * temporal_patch_size * self.config.patch_size * self.config.patch_size;
        let num_patches = grid_t
            .checked_mul(grid_h)
            .and_then(|value| value.checked_mul(grid_w))
            .ok_or_else(|| {
                TransformError::ShapeError(format!(
                    "Qwen video patch count overflow: grid=({grid_t}, {grid_h}, {grid_w})"
                ))
            })?;
        let output_values = num_patches.checked_mul(patch_features).ok_or_else(|| {
            TransformError::ShapeError(format!(
                "Qwen video patch buffer size overflow: patches={num_patches}, features={patch_features}"
            ))
        })?;
        let sample_fps = clip.sample_fps;
        if !sample_fps.is_finite() || sample_fps <= 0.0 {
            return Err(TransformError::ShapeError(format!(
                "Qwen video fps must be finite and positive, got {sample_fps}"
            )));
        }
        let timing_rate = match self.video_timing {
            QwenVideoTiming::SampledRate => sample_fps,
            QwenVideoTiming::FixedRate(rate) => rate,
        };
        if !timing_rate.is_finite() || timing_rate <= 0.0 {
            return Err(TransformError::ShapeError(format!(
                "Qwen video timing rate must be finite and positive, got {timing_rate}"
            )));
        }

        Ok(QwenVideoPlan {
            original_size: (width, height),
            target_width: target_width as u32,
            target_height: target_height as u32,
            grid_t,
            grid_h,
            grid_w,
            patch_features,
            num_patches,
            output_values,
            tokens: self.calculate_tokens_from_grid(grid_t, grid_h, grid_w),
            second_per_grid: (temporal_patch_size as f64 / timing_rate) as f32,
            filter: self.transforms.filter,
            do_resize: self.transforms.do_resize,
            norm: self.transforms.norm,
        })
    }

    fn finish_video(
        plan: QwenVideoPlan,
        patches: Vec<u8>,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        let encoder_input =
            Array2::from_shape_vec((plan.num_patches, plan.patch_features), patches).map_err(
                |error| {
                    TransformError::ShapeError(format!(
                        "Failed to create video encoder_input [{}, {}]: {error}",
                        plan.num_patches, plan.patch_features
                    ))
                },
            )?;

        Ok(PreprocessedEncoderInputs::new(
            EncoderInput::bytes(encoder_input, plan.norm),
            vec![plan.tokens],
            vec![plan.original_size],
        )
        .with_extra(
            "video_grid_thw",
            ModelSpecificValue::int_2d(
                vec![plan.grid_t as i64, plan.grid_h as i64, plan.grid_w as i64],
                1,
                3,
            ),
        )
        .with_extra(
            "patches_per_video",
            ModelSpecificValue::int_1d(vec![plan.num_patches as i64]),
        )
        .with_extra(
            "video_second_per_grid",
            ModelSpecificValue::Tensor {
                data: vec![plan.second_per_grid],
                shape: vec![1],
            },
        ))
    }

    /// The multiple every resized side is rounded to: the patch size times the merge size.
    #[inline]
    pub fn get_factor(&self) -> usize {
        self.config.patch_size * self.config.merge_size
    }

    pub(crate) fn smart_resize(
        &self,
        height: usize,
        width: usize,
    ) -> Result<(usize, usize), TransformError> {
        let factor = self.get_factor();

        if height == 0 || width == 0 {
            return Err(TransformError::InvalidShape {
                expected: "non-zero dimensions".to_string(),
                actual: vec![height, width],
            });
        }

        let max_dim = height.max(width) as f64;
        let min_dim = height.min(width) as f64;
        let aspect_ratio = max_dim / min_dim;
        if aspect_ratio > 200.0 {
            return Err(TransformError::InvalidShape {
                expected: "aspect ratio < 200:1".to_string(),
                actual: vec![height, width],
            });
        }

        // Python uses banker's rounding (round half to even), so 400/32 = 12.5 rounds to 12, not
        // 13.
        let mut h_bar = round_half_to_even(height as f64 / factor as f64) as usize * factor;
        let mut w_bar = round_half_to_even(width as f64 / factor as f64) as usize * factor;

        // The reference rounds without a floor: a side under half the factor rounds to 0 and the
        // `min_pixels` branch scales up; only the MiniMax-M3 reference raises sides to the factor
        // first.
        if self.raise_rounded_sides_to_factor {
            h_bar = h_bar.max(factor);
            w_bar = w_bar.max(factor);
        }

        if h_bar * w_bar > self.config.max_pixels {
            let beta = ((height * width) as f64 / self.config.max_pixels as f64).sqrt();
            h_bar = ((height as f64 / beta / factor as f64).floor() as usize) * factor;
            w_bar = ((width as f64 / beta / factor as f64).floor() as usize) * factor;
            h_bar = h_bar.max(factor);
            w_bar = w_bar.max(factor);
        } else if h_bar * w_bar < self.config.min_pixels {
            let beta = (self.config.min_pixels as f64 / (height * width) as f64).sqrt();
            h_bar = ((height as f64 * beta / factor as f64).ceil() as usize) * factor;
            w_bar = ((width as f64 * beta / factor as f64).ceil() as usize) * factor;
        }

        // A side that rounded to nothing is lifted to one factor: with a pixel budget of zero
        // (reachable through `mm_processor_kwargs`) the branch above never fires.
        h_bar = h_bar.max(factor);
        w_bar = w_bar.max(factor);

        let pixel_bytes = TENSOR_PIXEL_BYTES.saturating_mul(self.config.temporal_patch_size as u64);
        if let Some((bytes, limit)) =
            buffer_over_decoder_limit(w_bar as u64, h_bar as u64, pixel_bytes)
        {
            return Err(TransformError::InvalidShape {
                expected: format!(
                    "a resized image whose float tensor is at most {limit} bytes (the image decoder's limit for one decoded image), not {h_bar}x{w_bar} of {bytes} bytes"
                ),
                actual: vec![height, width],
            });
        }

        Ok((h_bar, w_bar))
    }

    pub(crate) fn smart_resize_video(
        &self,
        num_frames: usize,
        height: usize,
        width: usize,
    ) -> Result<(usize, usize), TransformError> {
        let factor = self.get_factor();

        if num_frames == 0 {
            return Err(TransformError::InvalidShape {
                expected: "num_frames > 0".to_string(),
                actual: vec![num_frames],
            });
        }

        if height == 0 || width == 0 {
            return Err(TransformError::InvalidShape {
                expected: "non-zero dimensions".to_string(),
                actual: vec![height, width],
            });
        }

        let given = [height, width];
        let (height, width) = if !self.allow_video_dimensions_below_factor
            && (height < factor || width < factor)
        {
            match self.config.video_resize_mode {
                // The reference scales both sides by the larger of the two ratios and truncates, in
                // this order, so the ratio bound, rounding and budget read the size it reads.
                QwenVideoResizeMode::TotalVolume => {
                    let scale = (factor as f64 / height as f64).max(factor as f64 / width as f64);
                    (
                        (height as f64 * scale) as usize,
                        (width as f64 * scale) as usize,
                    )
                }
                // The per-frame reference tests the ratio alone and rounds each side as it stands.
                QwenVideoResizeMode::PerFrame => (height, width),
            }
        } else {
            (height, width)
        };

        let max_dim = height.max(width) as f64;
        let min_dim = height.min(width) as f64;
        let aspect_ratio = max_dim / min_dim;
        if aspect_ratio > 200.0 {
            return Err(TransformError::InvalidShape {
                expected: "aspect ratio < 200:1".to_string(),
                actual: given.to_vec(),
            });
        }

        let mut h_bar = round_half_to_even(height as f64 / factor as f64) as usize * factor;
        let mut w_bar = round_half_to_even(width as f64 / factor as f64) as usize * factor;
        // The per-frame reference does not raise a rounded side to the factor: a side at or under
        // half the factor rounds to zero and is sized from its own dimensions below.
        let keeps_zero = !self.allow_video_dimensions_below_factor
            && self.config.video_resize_mode == QwenVideoResizeMode::PerFrame;
        if !keeps_zero {
            h_bar = h_bar.max(factor);
            w_bar = w_bar.max(factor);
        }

        let (budget_scale, resized_pixels) = match self.config.video_resize_mode {
            QwenVideoResizeMode::TotalVolume => {
                // The reference tests the volume with the frame count rounded half to even to the
                // temporal patch (five frames count as four), not padded up; a clip under one
                // temporal patch counts as one.
                let temporal = self.config.temporal_patch_size;
                let counted_frames =
                    (round_half_to_even(num_frames as f64 / temporal as f64) as usize * temporal)
                        .max(temporal);
                (
                    num_frames as f64,
                    counted_frames as f64 * h_bar as f64 * w_bar as f64,
                )
            }
            QwenVideoResizeMode::PerFrame => (1.0, h_bar as f64 * w_bar as f64),
        };
        let source_pixels = budget_scale * height as f64 * width as f64;
        if resized_pixels > self.config.video_max_pixels as f64 {
            let beta = (source_pixels / self.config.video_max_pixels as f64).sqrt();
            h_bar = ((height as f64 / beta / factor as f64).floor() as usize) * factor;
            w_bar = ((width as f64 / beta / factor as f64).floor() as usize) * factor;
            h_bar = h_bar.max(factor);
            w_bar = w_bar.max(factor);
        } else if resized_pixels < self.config.video_min_pixels as f64 {
            let beta = (self.config.video_min_pixels as f64 / source_pixels).sqrt();
            h_bar = ((height as f64 * beta / factor as f64).ceil() as usize) * factor;
            w_bar = ((width as f64 * beta / factor as f64).ceil() as usize) * factor;
        }

        h_bar = h_bar.max(factor);
        w_bar = w_bar.max(factor);

        // A pixel budget past the decoder limit is refused as a shape error, so the gateway answers
        // the clip once and runs no second pass of this plan.
        if let Some((bytes, limit)) =
            buffer_over_decoder_limit(w_bar as u64, h_bar as u64, TENSOR_PIXEL_BYTES)
        {
            let [given_h, given_w] = given;
            return Err(TransformError::ShapeError(format!(
                "a {given_w}x{given_h} frame resizes to {w_bar}x{h_bar} with a float tensor of {bytes} bytes, above the {limit} bytes the image decoder admits for one decoded image"
            )));
        }

        Ok((h_bar, w_bar))
    }

    /// Calculate the grid dimensions (T, H, W) for an image.
    pub fn calculate_grid_thw(
        &self,
        height: usize,
        width: usize,
        num_frames: usize,
    ) -> (usize, usize, usize) {
        let grid_t =
            num_frames.max(self.config.temporal_patch_size) / self.config.temporal_patch_size;
        let grid_h = height / self.config.patch_size;
        let grid_w = width / self.config.patch_size;
        (grid_t, grid_h, grid_w)
    }

    /// Calculate the number of image tokens after merge.
    pub fn calculate_tokens_from_grid(&self, grid_t: usize, grid_h: usize, grid_w: usize) -> usize {
        (grid_t * grid_h * grid_w) / (self.config.merge_size * self.config.merge_size)
    }

    #[cfg(test)]
    fn patchify_into(
        &self,
        tensor: &Array3<f32>,
        grid_t: usize,
        grid_h: usize,
        grid_w: usize,
        output: &mut Vec<f32>,
    ) -> Result<(), TransformError> {
        let channel = tensor.shape()[0];
        let height = tensor.shape()[1];
        let width = tensor.shape()[2];
        let patch_size = self.config.patch_size;
        let merge_size = self.config.merge_size;
        let temporal_patch_size = self.config.temporal_patch_size;

        debug_assert_eq!(
            height,
            grid_h * patch_size,
            "Height must match grid_h * patch_size"
        );
        debug_assert_eq!(
            width,
            grid_w * patch_size,
            "Width must match grid_w * patch_size"
        );

        let num_patches = grid_t * grid_h * grid_w;
        let patch_features = channel * temporal_patch_size * patch_size * patch_size;
        let base_idx = output.len();
        output.resize(base_idx + num_patches * patch_features, 0.0);

        let data = tensor.as_standard_layout();
        let flat = data.as_slice().ok_or_else(|| {
            TransformError::ShapeError("tensor not contiguous after as_standard_layout".to_string())
        })?;
        let planes: Vec<&[f32]> = (0..channel)
            .map(|c| &flat[c * height * width..(c + 1) * height * width])
            .collect();

        let merged_patch = merge_size * patch_size;
        let pr_blocks = grid_h / merge_size;
        let pc_blocks = grid_w / merge_size;
        let n_blocks = grid_t * pr_blocks * pc_blocks;
        let block_out = merge_size * merge_size * patch_features;
        let region = &mut output[base_idx..base_idx + n_blocks * block_out];
        dispatch_patch_blocks(region, n_blocks, block_out, |block_start, band| {
            Self::patchify_block_band(
                &planes,
                width,
                patch_size,
                merge_size,
                temporal_patch_size,
                merged_patch,
                pr_blocks,
                pc_blocks,
                block_start,
                band,
            );
        });

        Ok(())
    }

    #[cfg(test)]
    #[expect(
        clippy::too_many_arguments,
        reason = "block-band patchifier: planes + grid dims + output band"
    )]
    fn patchify_block_band(
        planes: &[&[f32]],
        width: usize,
        patch_size: usize,
        merge_size: usize,
        temporal_patch_size: usize,
        merged_patch: usize,
        pr_blocks: usize,
        pc_blocks: usize,
        block_start: usize,
        band: &mut [f32],
    ) {
        let block_out =
            merge_size * merge_size * planes.len() * temporal_patch_size * patch_size * patch_size;
        let per_t = pr_blocks * pc_blocks;
        for (bi, chunk) in band.chunks_mut(block_out).enumerate() {
            let blk = block_start + bi;
            let rem = blk % per_t;
            let pr = rem / pc_blocks;
            let pc = rem % pc_blocks;
            let y0 = pr * merged_patch;
            let x0 = pc * merged_patch;
            let mut o = 0usize;
            for mh in 0..merge_size {
                for mw in 0..merge_size {
                    for plane in planes {
                        for _tp in 0..temporal_patch_size {
                            for py in 0..patch_size {
                                let row =
                                    (y0 + mh * patch_size + py) * width + x0 + mw * patch_size;
                                chunk[o..o + patch_size]
                                    .copy_from_slice(&plane[row..row + patch_size]);
                                o += patch_size;
                            }
                        }
                    }
                }
            }
        }
    }

    #[cfg(test)]
    fn patchify_video_into(
        &self,
        tensors: &[Array3<f32>],
        grid_t: usize,
        grid_h: usize,
        grid_w: usize,
        output: &mut Vec<f32>,
    ) -> Result<(), TransformError> {
        TransformError::if_empty(tensors)?;

        let channel = tensors[0].shape()[0];
        let height = tensors[0].shape()[1];
        let width = tensors[0].shape()[2];
        let patch_size = self.config.patch_size;
        let merge_size = self.config.merge_size;
        let temporal_patch_size = self.config.temporal_patch_size;

        debug_assert_eq!(height, grid_h * patch_size);
        debug_assert_eq!(width, grid_w * patch_size);
        debug_assert_eq!(tensors.len(), grid_t * temporal_patch_size);

        let num_patches = grid_t * grid_h * grid_w;
        let patch_features = channel * temporal_patch_size * patch_size * patch_size;
        let base_idx = output.len();
        output.resize(base_idx + num_patches * patch_features, 0.0);

        let frame_planes: Vec<Vec<&[f32]>> = tensors
            .iter()
            .map(|tensor| {
                let flat = tensor.as_slice().ok_or_else(|| {
                    TransformError::ShapeError("video frame tensor is not contiguous".to_string())
                })?;
                Ok((0..channel)
                    .map(|c| &flat[c * height * width..(c + 1) * height * width])
                    .collect::<Vec<_>>())
            })
            .collect::<Result<_, TransformError>>()?;

        let merged_patch = merge_size * patch_size;
        let mut out_idx = base_idx;

        for gt in 0..grid_t {
            let frame_start = gt * temporal_patch_size;
            for pr in 0..grid_h / merge_size {
                for pc in 0..grid_w / merge_size {
                    let y0 = pr * merged_patch;
                    let x0 = pc * merged_patch;

                    for mh in 0..merge_size {
                        for mw in 0..merge_size {
                            let frame_window =
                                &frame_planes[frame_start..frame_start + temporal_patch_size];
                            for channel_frames in (0..channel).map(|channel_idx| {
                                frame_window.iter().map(move |planes| planes[channel_idx])
                            }) {
                                for plane in channel_frames {
                                    for py in 0..patch_size {
                                        let row = (y0 + mh * patch_size + py) * width
                                            + x0
                                            + mw * patch_size;
                                        output[out_idx..out_idx + patch_size]
                                            .copy_from_slice(&plane[row..row + patch_size]);
                                        out_idx += patch_size;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        Ok(())
    }

    fn patchify_video_rgb_chunk_into(
        &self,
        frames: &[VideoFrameRgb<'_>],
        grid_h: usize,
        grid_w: usize,
        output: &mut [u8],
        out_idx: &mut usize,
    ) -> Result<(), TransformError> {
        let patch_size = self.config.patch_size;
        let merge_size = self.config.merge_size;
        let temporal_patch_size = self.config.temporal_patch_size;
        if frames.len() != temporal_patch_size {
            return Err(TransformError::InvalidShape {
                expected: format!("{temporal_patch_size} video frames in temporal patch"),
                actual: vec![frames.len()],
            });
        }

        let height = grid_h * patch_size;
        let width = grid_w * patch_size;
        for frame in frames {
            if frame.height != height || frame.width != width {
                return Err(TransformError::InvalidShape {
                    expected: format!("video frame size {width}x{height}"),
                    actual: vec![frame.width, frame.height],
                });
            }
        }

        let merged_patch = merge_size * patch_size;
        let pr_blocks = grid_h / merge_size;
        let pc_blocks = grid_w / merge_size;
        let n_blocks = pr_blocks.checked_mul(pc_blocks).ok_or_else(|| {
            TransformError::ShapeError("Qwen video patch block count overflow".to_string())
        })?;
        let block_out = merge_size * merge_size * 3 * temporal_patch_size * patch_size * patch_size;
        let base_idx = *out_idx;
        let patch_values = n_blocks.checked_mul(block_out).ok_or_else(|| {
            TransformError::ShapeError("Qwen video patch output size overflow".to_string())
        })?;
        let end_idx = base_idx.checked_add(patch_values).ok_or_else(|| {
            TransformError::ShapeError("Qwen video patch output range overflow".to_string())
        })?;
        let region = output.get_mut(base_idx..end_idx).ok_or_else(|| {
            TransformError::ShapeError("Qwen video patch output range out of bounds".to_string())
        })?;
        if SubPatchSplit::for_video(patch_size) == SubPatchSplit::Short {
            dispatch_patch_blocks(region, n_blocks, block_out, |block_start, band| {
                Self::patchify_video_rgb_block_band_short(
                    frames,
                    width,
                    patch_size,
                    merge_size,
                    merged_patch,
                    pc_blocks,
                    block_start,
                    band,
                );
            });
        } else {
            dispatch_patch_blocks(region, n_blocks, block_out, |block_start, band| {
                Self::patchify_video_rgb_block_band(
                    frames,
                    width,
                    patch_size,
                    merge_size,
                    merged_patch,
                    pc_blocks,
                    block_start,
                    band,
                );
            });
        }
        *out_idx = end_idx;

        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "RGB video patchifier: frame window + grid dims + output band"
    )]
    fn patchify_video_rgb_block_band(
        frames: &[VideoFrameRgb<'_>],
        width: usize,
        patch_size: usize,
        merge_size: usize,
        merged_patch: usize,
        pc_blocks: usize,
        block_start: usize,
        band: &mut [u8],
    ) {
        let block_out = merge_size * merge_size * 3 * frames.len() * patch_size * patch_size;
        let channel = frames.len() * patch_size * patch_size;
        let splitter = rgb_runs::RgbSplitter::detect();
        for (bi, chunk) in band.chunks_mut(block_out).enumerate() {
            let blk = block_start + bi;
            let pr = blk / pc_blocks;
            let pc = blk % pc_blocks;
            let y0 = pr * merged_patch;
            let x0 = pc * merged_patch;

            for mh in 0..merge_size {
                for mw in 0..merge_size {
                    let base = (mh * merge_size + mw) * 3 * channel;
                    let (red, rest) = chunk[base..base + 3 * channel].split_at_mut(channel);
                    let (green, blue) = rest.split_at_mut(channel);
                    for (tp, frame) in frames.iter().enumerate() {
                        let raw = frame.data.as_ref();
                        let first = (y0 + mh * patch_size) * width + x0 + mw * patch_size;
                        let end = first + (patch_size - 1) * width + patch_size;
                        let at = tp * patch_size * patch_size;
                        let plane = at..at + patch_size * patch_size;
                        splitter.split_rows(
                            &raw[first * 3..end * 3],
                            width,
                            &mut red[plane.clone()],
                            &mut green[plane.clone()],
                            &mut blue[plane],
                            patch_size,
                        );
                    }
                }
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "RGB video patchifier: frame window + grid dims + output band"
    )]
    fn patchify_video_rgb_block_band_short(
        frames: &[VideoFrameRgb<'_>],
        width: usize,
        patch_size: usize,
        merge_size: usize,
        merged_patch: usize,
        pc_blocks: usize,
        block_start: usize,
        band: &mut [u8],
    ) {
        let block_out = merge_size * merge_size * 3 * frames.len() * patch_size * patch_size;
        let channel = frames.len() * patch_size * patch_size;
        let splitter = rgb_runs::RgbSplitter::detect();
        for (bi, chunk) in band.chunks_mut(block_out).enumerate() {
            let blk = block_start + bi;
            let pr = blk / pc_blocks;
            let pc = blk % pc_blocks;
            let y0 = pr * merged_patch;
            let x0 = pc * merged_patch;

            for mh in 0..merge_size {
                for mw in 0..merge_size {
                    let base = (mh * merge_size + mw) * 3 * channel;
                    let (red, rest) = chunk[base..base + 3 * channel].split_at_mut(channel);
                    let (green, blue) = rest.split_at_mut(channel);
                    for (tp, frame) in frames.iter().enumerate() {
                        let raw = frame.data.as_ref();
                        let first = (y0 + mh * patch_size) * width + x0 + mw * patch_size;
                        let at = tp * patch_size * patch_size;
                        let plane = at..at + patch_size * patch_size;
                        splitter.split_rows_short(
                            &raw[first * 3..],
                            width,
                            &mut red[plane.clone()],
                            &mut green[plane.clone()],
                            &mut blue[plane],
                            patch_size,
                        );
                    }
                }
            }
        }
    }

    fn patchify_image_rgb_into(
        &self,
        image: &DynamicImage,
        grid_h: usize,
        grid_w: usize,
        output: &mut [u8],
        out_idx: &mut usize,
    ) -> Result<(), TransformError> {
        let (width, height, data) = rgb_bytes(image);
        let patch_size = self.config.patch_size;
        let merge_size = self.config.merge_size;
        let temporal_patch_size = self.config.temporal_patch_size;
        let expected_height = grid_h * patch_size;
        let expected_width = grid_w * patch_size;
        if height != expected_height || width != expected_width {
            return Err(TransformError::InvalidShape {
                expected: format!("image size {expected_width}x{expected_height}"),
                actual: vec![width, height],
            });
        }

        let raw = data.as_ref();
        let merged_patch = merge_size * patch_size;
        let pr_blocks = grid_h / merge_size;
        let pc_blocks = grid_w / merge_size;
        let n_blocks = pr_blocks.checked_mul(pc_blocks).ok_or_else(|| {
            TransformError::ShapeError("Qwen image patch block count overflow".to_string())
        })?;
        let block_out = merge_size * merge_size * 3 * temporal_patch_size * patch_size * patch_size;
        let base_idx = *out_idx;
        let patch_values = n_blocks.checked_mul(block_out).ok_or_else(|| {
            TransformError::ShapeError("Qwen image patch output size overflow".to_string())
        })?;
        let end_idx = base_idx.checked_add(patch_values).ok_or_else(|| {
            TransformError::ShapeError("Qwen image patch output range overflow".to_string())
        })?;
        let region = output.get_mut(base_idx..end_idx).ok_or_else(|| {
            TransformError::ShapeError("Qwen image patch output range out of bounds".to_string())
        })?;
        with_split!(
            SubPatchSplit::for_image(patch_size),
            S => dispatch_patch_blocks(region, n_blocks, block_out, |block_start, band| {
                Self::patchify_image_rgb_block_band::<S>(
                    raw,
                    width,
                    patch_size,
                    merge_size,
                    temporal_patch_size,
                    merged_patch,
                    pc_blocks,
                    block_start,
                    band,
                );
            })
        );
        *out_idx = end_idx;

        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "RGB image patchifier: raw bytes + grid dims + output band"
    )]
    fn patchify_image_rgb_block_band<S: SplitSubPatch>(
        raw: &[u8],
        width: usize,
        patch_size: usize,
        merge_size: usize,
        temporal_patch_size: usize,
        merged_patch: usize,
        pc_blocks: usize,
        block_start: usize,
        band: &mut [u8],
    ) {
        let block_out = merge_size * merge_size * 3 * temporal_patch_size * patch_size * patch_size;
        let channel = temporal_patch_size * patch_size * patch_size;
        let splitter = rgb_runs::RgbSplitter::detect();
        for (bi, chunk) in band.chunks_mut(block_out).enumerate() {
            let blk = block_start + bi;
            let pr = blk / pc_blocks;
            let pc = blk % pc_blocks;
            let y0 = pr * merged_patch;
            let x0 = pc * merged_patch;

            for mh in 0..merge_size {
                for mw in 0..merge_size {
                    let base = (mh * merge_size + mw) * 3 * channel;
                    let (red, rest) = chunk[base..base + 3 * channel].split_at_mut(channel);
                    let (green, blue) = rest.split_at_mut(channel);
                    let first = (y0 + mh * patch_size) * width + x0 + mw * patch_size;
                    S::split_copies(
                        splitter,
                        raw,
                        width,
                        first,
                        patch_size,
                        temporal_patch_size,
                        [red, green, blue],
                    );
                }
            }
        }
    }
}

fn image_work(image: &DynamicImage, target_width: u32, target_height: u32) -> usize {
    let source = image.width() as usize * image.height() as usize;
    let target = target_width as usize * target_height as usize;
    source + target
}

fn weighted_runs<T>(items: Vec<T>, weights: &[usize], tasks: usize) -> Vec<Vec<T>> {
    let tasks = tasks.clamp(1, items.len().max(1));
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by_key(|&index| std::cmp::Reverse(weights[index]));
    let mut loads = vec![0usize; tasks];
    let mut assignment = vec![0usize; items.len()];
    for index in order {
        let lightest = (0..tasks).min_by_key(|&run| loads[run]).unwrap_or(0);
        loads[lightest] += weights[index];
        assignment[index] = lightest;
    }
    let mut runs: Vec<Vec<T>> = (0..tasks).map(|_| Vec::new()).collect();
    for (index, item) in items.into_iter().enumerate() {
        runs[assignment[index]].push(item);
    }
    runs.retain(|run| !run.is_empty());
    runs
}

struct ImageBatchPlan {
    plans: Vec<QwenImagePlan>,
    item_sizes: Vec<(u32, u32)>,
    filter: FilterType,
    patch_features: usize,
    norm: PixelNorm,
    total_patch_values: usize,
    total_patches: usize,
}

impl ImageBatchPlan {
    fn result(&self, encoder_input: EncoderInput) -> PreprocessedEncoderInputs {
        let mut patches_per_image: Vec<i64> = Vec::with_capacity(self.plans.len());
        let mut grid_thw_data = Vec::with_capacity(self.plans.len() * 3);
        let mut feature_token_counts = Vec::with_capacity(self.plans.len());
        for plan in &self.plans {
            grid_thw_data.extend([plan.grid_t as i64, plan.grid_h as i64, plan.grid_w as i64]);
            feature_token_counts.push(plan.tokens);
            patches_per_image.push(plan.num_patches as i64);
        }
        PreprocessedEncoderInputs::new(encoder_input, feature_token_counts, self.item_sizes.clone())
            .with_extra(
                "image_grid_thw",
                ModelSpecificValue::int_2d(grid_thw_data, self.plans.len(), 3),
            )
            .with_extra(
                "patches_per_image",
                ModelSpecificValue::int_1d(patches_per_image),
            )
    }
}

impl QwenVLProcessorBase {
    fn refused(&self, error: TryReserveError) -> TransformError {
        TransformError::ReserveRefused(format!(
            "cannot reserve {} patch output: {error}",
            self.config.model_name
        ))
    }

    fn plan_image_batch(&self, images: &[&DynamicImage]) -> Result<ImageBatchPlan, TransformError> {
        TransformError::if_empty(images)?;

        let QwenTransforms {
            filter,
            do_resize,
            norm,
            ..
        } = self.transforms;

        let patch_size = self.config.patch_size;
        let temporal_patch_size = self.config.temporal_patch_size;
        let patch_features = 3 * temporal_patch_size * patch_size * patch_size;

        let mut plans = Vec::with_capacity(images.len());
        let mut item_sizes = Vec::with_capacity(images.len());
        let mut total_patch_values = 0usize;
        let mut total_patches = 0usize;
        for image in images {
            let (w, h) = image.dimensions();
            item_sizes.push((w, h));
            let (target_h, target_w) = self.smart_resize(h as usize, w as usize)?;
            let (tw32, th32) = (target_w as u32, target_h as u32);
            let (grid_t, grid_h, grid_w) = self.calculate_grid_thw(target_h, target_w, 1);
            let num_patches = grid_t
                .checked_mul(grid_h)
                .and_then(|value| value.checked_mul(grid_w))
                .ok_or_else(|| {
                    TransformError::ShapeError(format!(
                        "Qwen image patch count overflow: grid=({grid_t}, {grid_h}, {grid_w})"
                    ))
                })?;
            total_patches = total_patches.checked_add(num_patches).ok_or_else(|| {
                TransformError::ShapeError("Qwen image total patch count overflow".to_string())
            })?;
            let patch_values = num_patches.checked_mul(patch_features).ok_or_else(|| {
                TransformError::ShapeError(format!(
                    "Qwen image patch buffer size overflow: patches={num_patches}, features={patch_features}"
                ))
            })?;
            total_patch_values = total_patch_values
                .checked_add(patch_values)
                .ok_or_else(|| {
                    TransformError::ShapeError(
                        "Qwen image patch buffer total size overflow".to_string(),
                    )
                })?;
            plans.push(QwenImagePlan {
                target_width: tw32,
                target_height: th32,
                needs_resize: do_resize && (w != tw32 || h != th32),
                grid_t,
                grid_h,
                grid_w,
                num_patches,
                patch_values,
                tokens: self.calculate_tokens_from_grid(grid_t, grid_h, grid_w),
            });
        }
        Ok(ImageBatchPlan {
            plans,
            item_sizes,
            filter,
            patch_features,
            norm,
            total_patch_values,
            total_patches,
        })
    }

    fn preprocess_into_wire(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        let batch = match self.plan_image_batch(images) {
            Ok(batch) => batch,
            Err(error) => return Some(Err(error)),
        };
        if dtype == EncoderDtype::Float16 {
            if let Some(formula) = self.transforms.f16_formula.formula() {
                return Some(self.preprocess_batch_into_wire(
                    images,
                    batch,
                    EncoderDtype::Float16,
                    &formula,
                ));
            }
        }
        let writer = WireWriter::new(&batch.norm, dtype)?;
        Some(self.preprocess_batch_into_wire(images, batch, dtype, &writer))
    }

    #[inline(never)]
    fn preprocess_batch_into_wire<W: QwenRunWriter>(
        &self,
        images: &[&DynamicImage],
        batch: ImageBatchPlan,
        dtype: EncoderDtype,
        writer: &W,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        let element_size = writer.element_size();
        let wire_len = batch.total_patch_values * element_size;
        // A pooled buffer: its bytes are a previous request's until the
        // bands below, which cover it exactly, are written.
        let mut wire: Vec<u8> = match buffer_pool::try_take(wire_len) {
            Ok(wire) => wire,
            Err(error) => return Err(self.refused(error)),
        };
        let mut bands = Vec::with_capacity(images.len());
        let mut remaining = wire.as_mut_slice();
        for plan in &batch.plans {
            let (band, rest) = remaining.split_at_mut(plan.patch_values * element_size);
            bands.push(band);
            remaining = rest;
        }
        debug_assert!(remaining.is_empty(), "the image bands cover the wire");
        let filter = batch.filter;
        let mut errors: Vec<Option<TransformError>> = (0..images.len()).map(|_| None).collect();
        let per_image = |image: &DynamicImage, plan: &QwenImagePlan, band: &mut [u8]| {
            let resized = plan.resized(image, filter);
            let img_ref = resized.as_ref().unwrap_or(image);
            let outcome =
                self.patchify_image_rgb_wire_with(img_ref, plan.grid_h, plan.grid_w, band, writer);
            if let Some(resized) = resized {
                buffer_pool::recycle_image(resized);
            }
            outcome.err()
        };
        let parallel_tasks = task_count(wire_len, images.len(), 1);
        if parallel_tasks <= 1 {
            for (((image, plan), band), error_slot) in images
                .iter()
                .zip(&batch.plans)
                .zip(bands)
                .zip(errors.iter_mut())
            {
                *error_slot = per_image(image, plan, band);
            }
        } else {
            let per_image = &per_image;
            let weights: Vec<usize> = images
                .iter()
                .zip(&batch.plans)
                .map(|(image, plan)| image_work(image, plan.target_width, plan.target_height))
                .collect();
            let items = images
                .iter()
                .zip(&batch.plans)
                .zip(bands)
                .zip(errors.iter_mut())
                .collect();
            parallel_scope(|scope| {
                for run in weighted_runs(items, &weights, parallel_tasks) {
                    scope.spawn(move |_| {
                        for (((image, plan), band), error_slot) in run {
                            *error_slot = per_image(image, plan, band);
                        }
                    });
                }
            });
        }
        if let Some(error) = errors.into_iter().flatten().next() {
            return Err(error);
        }
        let shape = vec![batch.total_patches, batch.patch_features];
        EncoderInput::wire(wire, dtype, shape, batch.norm)
            .map(|encoder_input| batch.result(encoder_input))
            .map_err(TransformError::ShapeError)
    }

    fn patchify_image_rgb_wire_with<W: QwenRunWriter>(
        &self,
        image: &DynamicImage,
        grid_h: usize,
        grid_w: usize,
        output: &mut [u8],
        writer: &W,
    ) -> Result<(), TransformError> {
        let (width, height, data) = rgb_bytes(image);
        let patch_size = self.config.patch_size;
        let merge_size = self.config.merge_size;
        let temporal_patch_size = self.config.temporal_patch_size;
        let expected_height = grid_h * patch_size;
        let expected_width = grid_w * patch_size;
        if height != expected_height || width != expected_width {
            return Err(TransformError::InvalidShape {
                expected: format!("image size {expected_width}x{expected_height}"),
                actual: vec![width, height],
            });
        }
        let raw = data.as_ref();
        let merged_patch = merge_size * patch_size;
        let pr_blocks = grid_h / merge_size;
        let pc_blocks = grid_w / merge_size;
        let n_blocks = pr_blocks.checked_mul(pc_blocks).ok_or_else(|| {
            TransformError::ShapeError("Qwen image patch block count overflow".to_string())
        })?;
        let element_size = writer.element_size();
        let block_out = merge_size * merge_size * 3 * temporal_patch_size * patch_size * patch_size;
        let block_bytes = block_out.checked_mul(element_size).ok_or_else(|| {
            TransformError::ShapeError("Qwen image patch block size overflow".to_string())
        })?;
        let expected_bytes = n_blocks.checked_mul(block_bytes).ok_or_else(|| {
            TransformError::ShapeError("Qwen image patch output size overflow".to_string())
        })?;
        if output.len() != expected_bytes {
            return Err(TransformError::ShapeError(format!(
                "Qwen image wire band holds {} bytes, {expected_bytes} needed",
                output.len()
            )));
        }
        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        if temporal_patch_size == 2 && matches!(patch_size, 14 | 16) {
            if let Some(params) = writer.bf16_affine_params() {
                use crate::pixel_convert::avx2::write_bf16_affine_patch_grid;

                let twin =
                    writer.uses_bf16_affine_twin(patch_size, temporal_patch_size, output.len());
                let wrote = dispatch_fused_patch_grid(
                    output,
                    n_blocks,
                    block_bytes,
                    |block_start, band| {
                        match (patch_size, twin) {
                            // patch = 16 stays off twin stores: 512 B strides regress wall time.
                            (16, _) => write_bf16_affine_patch_grid::<16, 2, false>(
                                raw,
                                width,
                                merge_size,
                                pc_blocks,
                                block_start,
                                band,
                                params,
                            ),
                            (14, true) => write_bf16_affine_patch_grid::<14, 2, true>(
                                raw,
                                width,
                                merge_size,
                                pc_blocks,
                                block_start,
                                band,
                                params,
                            ),
                            (14, false) => write_bf16_affine_patch_grid::<14, 2, false>(
                                raw,
                                width,
                                merge_size,
                                pc_blocks,
                                block_start,
                                band,
                                params,
                            ),
                            _ => false,
                        }
                    },
                );
                if wrote {
                    return Ok(());
                }
            } else if let Some(formula) = writer.f32_formula() {
                use crate::pixel_convert::avx2::write_f32_patch_grid;

                // Single store stream (write plane 0 then copy plane 1): float32 twin stores
                // regress wall time on large Qwen wires.
                let wrote = dispatch_fused_patch_grid(
                    output,
                    n_blocks,
                    block_bytes,
                    |block_start, band| match patch_size {
                        16 => write_f32_patch_grid::<16, 2, false>(
                            raw,
                            width,
                            merge_size,
                            pc_blocks,
                            block_start,
                            band,
                            formula,
                        ),
                        14 => write_f32_patch_grid::<14, 2, false>(
                            raw,
                            width,
                            merge_size,
                            pc_blocks,
                            block_start,
                            band,
                            formula,
                        ),
                        _ => false,
                    },
                );
                if wrote {
                    return Ok(());
                }
            }
        }
        if writer.uses_bf16_affine_twin(patch_size, temporal_patch_size, output.len()) {
            Self::patchify_image_rgb_wire_twin14(
                raw,
                width,
                merge_size,
                merged_patch,
                pc_blocks,
                n_blocks,
                block_bytes,
                output,
                writer,
            );
            return Ok(());
        }
        with_split!(
            SubPatchSplit::for_image(patch_size),
            S => dispatch_patch_blocks(output, n_blocks, block_bytes, |block_start, band| {
                Self::patchify_image_rgb_wire_block_band::<S, false, W>(
                    raw,
                    width,
                    patch_size,
                    merge_size,
                    temporal_patch_size,
                    merged_patch,
                    pc_blocks,
                    block_start,
                    band,
                    writer,
                );
            })
        );
        Ok(())
    }

    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches patch-14 temporal-2 wire blocks with the image layout and writer"
    )]
    fn patchify_image_rgb_wire_twin14<W: QwenRunWriter>(
        raw: &[u8],
        width: usize,
        merge_size: usize,
        merged_patch: usize,
        pc_blocks: usize,
        n_blocks: usize,
        block_bytes: usize,
        output: &mut [u8],
        writer: &W,
    ) {
        dispatch_patch_blocks(output, n_blocks, block_bytes, |block_start, band| {
            Self::patchify_image_rgb_wire_block_band::<SplitShortRows, true, W>(
                raw,
                width,
                14,
                merge_size,
                2,
                merged_patch,
                pc_blocks,
                block_start,
                band,
                writer,
            );
        });
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "RGB image patchifier to the wire: raw bytes + grid dims + output band + the writer"
    )]
    fn patchify_image_rgb_wire_block_band<
        S: SplitSubPatch,
        const TWIN_BF16: bool,
        W: QwenRunWriter,
    >(
        raw: &[u8],
        width: usize,
        patch_size: usize,
        merge_size: usize,
        temporal_patch_size: usize,
        merged_patch: usize,
        pc_blocks: usize,
        block_start: usize,
        band: &mut [u8],
        writer: &W,
    ) {
        let element_size = writer.element_size();
        let plane = patch_size * patch_size;
        let channel = temporal_patch_size * plane;
        let plane_bytes = plane * element_size;
        let block_bytes = merge_size * merge_size * 3 * channel * element_size;
        let splitter = rgb_runs::RgbSplitter::detect();
        let mut planes_on_stack = [0u8; PLANES_SCRATCH];
        let mut planes_on_heap = Vec::new();
        let planes: &mut [u8] = if 3 * plane <= PLANES_SCRATCH {
            &mut planes_on_stack[..3 * plane]
        } else {
            planes_on_heap.resize(3 * plane, 0);
            &mut planes_on_heap
        };
        for (bi, chunk) in band.chunks_mut(block_bytes).enumerate() {
            let blk = block_start + bi;
            let pr = blk / pc_blocks;
            let pc = blk % pc_blocks;
            let y0 = pr * merged_patch;
            let x0 = pc * merged_patch;
            for mh in 0..merge_size {
                for mw in 0..merge_size {
                    {
                        let (red, rest) = planes.split_at_mut(plane);
                        let (green, blue) = rest.split_at_mut(plane);
                        let first = (y0 + mh * patch_size) * width + x0 + mw * patch_size;
                        S::split(splitter, raw, width, first, patch_size, [red, green, blue]);
                    }
                    let base = (mh * merge_size + mw) * 3 * channel;
                    for (c, source) in planes.chunks(plane).enumerate() {
                        let start = (base + c * channel) * element_size;
                        let (first, copies) =
                            chunk[start..start + channel * element_size].split_at_mut(plane_bytes);
                        if TWIN_BF16 {
                            writer.write_run_twin(first, copies, source, c);
                        } else {
                            writer.write_run(first, source, c);
                            for copy in copies.chunks_mut(plane_bytes) {
                                copy.copy_from_slice(first);
                            }
                        }
                    }
                }
            }
        }
    }
}

trait QwenRunWriter: StripWriter {
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    fn bf16_affine_params(&self) -> Option<VerifiedBf16Affine> {
        None
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    fn f32_formula(&self) -> Option<F32Formula> {
        None
    }
    fn uses_bf16_affine_twin(&self, _patch: usize, _temporal: usize, _wire_bytes: usize) -> bool {
        false
    }
    fn write_run_twin(&self, first: &mut [u8], copies: &mut [u8], src: &[u8], channel: usize) {
        self.write_run(first, src, channel);
        for copy in copies.chunks_exact_mut(first.len()) {
            copy.copy_from_slice(first);
        }
    }
}

impl QwenRunWriter for WireWriter {
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    #[inline(always)]
    fn bf16_affine_params(&self) -> Option<VerifiedBf16Affine> {
        WireWriter::bf16_affine_params(self)
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    #[inline(always)]
    fn f32_formula(&self) -> Option<F32Formula> {
        WireWriter::f32_formula(self)
    }

    #[inline(always)]
    fn uses_bf16_affine_twin(&self, patch: usize, temporal: usize, wire_bytes: usize) -> bool {
        WireWriter::uses_bf16_affine_twin(self, patch, temporal, wire_bytes)
    }

    #[inline(always)]
    fn write_run_twin(&self, first: &mut [u8], copies: &mut [u8], src: &[u8], channel: usize) {
        WireWriter::write_run_twin(self, first, copies, src, channel);
    }
}

impl QwenRunWriter for F16Formula {}

impl VisionPreProcessor for QwenVLProcessorBase {
    fn emits_pixel_bytes(&self) -> bool {
        true
    }

    fn default_mean(&self) -> [f64; 3] {
        self.config.mean
    }

    fn default_std(&self) -> [f64; 3] {
        self.config.std
    }

    fn preprocess(
        &self,
        images: &[&DynamicImage],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        let batch = self.plan_image_batch(images)?;
        let ImageBatchPlan {
            filter,
            patch_features,
            norm,
            total_patch_values,
            total_patches,
            ..
        } = batch;
        let image_plans = &batch.plans;

        // A pooled buffer: its bytes are a previous request's until the bands, which cover it
        // exactly, are written.
        let mut all_patches: Vec<u8> =
            buffer_pool::try_take(total_patch_values).map_err(|error| self.refused(error))?;
        let mut bands = Vec::with_capacity(images.len());
        let mut remaining = all_patches.as_mut_slice();
        for plan in image_plans {
            let (band, rest) = remaining.split_at_mut(plan.patch_values);
            bands.push(band);
            remaining = rest;
        }
        debug_assert!(
            remaining.is_empty(),
            "the image bands cover the patch buffer"
        );
        let mut errors: Vec<Option<TransformError>> = (0..images.len()).map(|_| None).collect();
        let per_image = |image: &DynamicImage, plan: &QwenImagePlan, band: &mut [u8]| {
            let resized = plan.resized(image, filter);
            let img_ref = resized.as_ref().unwrap_or(image);
            let mut out_idx = 0;
            let outcome =
                self.patchify_image_rgb_into(img_ref, plan.grid_h, plan.grid_w, band, &mut out_idx);
            debug_assert!(outcome.is_err() || out_idx == band.len());
            if let Some(resized) = resized {
                buffer_pool::recycle_image(resized);
            }
            outcome.err()
        };
        let parallel_tasks = task_count(total_patch_values, images.len(), 1);
        if parallel_tasks <= 1 {
            for (((image, plan), band), error_slot) in images
                .iter()
                .zip(image_plans)
                .zip(bands)
                .zip(errors.iter_mut())
            {
                *error_slot = per_image(image, plan, band);
            }
        } else {
            let per_image = &per_image;
            let weights: Vec<usize> = images
                .iter()
                .zip(image_plans)
                .map(|(image, plan)| image_work(image, plan.target_width, plan.target_height))
                .collect();
            let items = images
                .iter()
                .zip(image_plans)
                .zip(bands)
                .zip(errors.iter_mut())
                .collect();
            parallel_scope(|scope| {
                for run in weighted_runs(items, &weights, parallel_tasks) {
                    scope.spawn(move |_| {
                        for (((image, plan), band), error_slot) in run {
                            *error_slot = per_image(image, plan, band);
                        }
                    });
                }
            });
        }
        if let Some(error) = errors.into_iter().flatten().next() {
            return Err(error);
        }

        let encoder_input =
            Array2::from_shape_vec((total_patches, patch_features), all_patches).map_err(|e| {
                TransformError::ShapeError(format!(
                    "Failed to create patchified encoder_input [{total_patches}, {patch_features}]: {e}"
                ))
            })?;
        Ok(batch.result(EncoderInput::bytes(encoder_input, norm)))
    }

    fn preprocess_wire(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        self.preprocess_into_wire(images, dtype)
    }

    fn preprocess_video(
        &self,
        frames: &[DynamicImage],
        clip: &VideoClipOptions,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        TransformError::if_empty(frames)?;

        let (width, height) = frames[0].dimensions();
        let plan = self.plan_video(frames.len(), width, height, clip)?;
        plan.reserve_buffers()?;
        let shared = plan.shared_resize(frames.len(), width, height);
        let temporal_patch_size = self.config.temporal_patch_size;
        // A pooled buffer, written end to end by the chunks below.
        let mut all_patches =
            buffer_pool::try_take(plan.output_values).map_err(|error| self.refused(error))?;
        let mut out_idx = 0;
        let mut frame_rgbs = Vec::with_capacity(temporal_patch_size);
        for gt in 0..plan.grid_t {
            prepare_video_frame_chunk(
                frames.len(),
                gt,
                temporal_patch_size,
                &mut frame_rgbs,
                |frame_index| {
                    let frame = &frames[frame_index];
                    let needs_resize = plan.do_resize
                        && (frame.width() != plan.target_width
                            || frame.height() != plan.target_height);
                    if needs_resize {
                        let (width, height, data) = resize_dynamic_frame_to_raw(
                            frame,
                            plan.target_width,
                            plan.target_height,
                            plan.filter,
                            shared.as_ref(),
                        );
                        Ok(VideoFrameRgb {
                            width,
                            height,
                            data: Cow::Owned(data),
                        })
                    } else {
                        let (width, height, data) = rgb_bytes(frame);
                        Ok(VideoFrameRgb {
                            width,
                            height,
                            data,
                        })
                    }
                },
            )?;

            self.patchify_video_rgb_chunk_into(
                &frame_rgbs,
                plan.grid_h,
                plan.grid_w,
                &mut all_patches,
                &mut out_idx,
            )?;
        }
        debug_assert_eq!(out_idx, all_patches.len());
        Self::finish_video(plan, all_patches)
    }

    fn preprocess_video_rgb(
        &self,
        frames: &[RgbFrameRef<'_>],
        clip: &VideoClipOptions,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        TransformError::if_empty(frames)?;

        let plan = self.plan_video(frames.len(), frames[0].width, frames[0].height, clip)?;
        for frame in frames {
            let expected_len = (frame.width as usize)
                .checked_mul(frame.height as usize)
                .and_then(|pixels| pixels.checked_mul(3))
                .ok_or_else(|| {
                    TransformError::ShapeError(format!(
                        "video frame dimensions are too large: {}x{}",
                        frame.width, frame.height
                    ))
                })?;
            if frame.data.len() != expected_len {
                return Err(TransformError::InvalidShape {
                    expected: format!(
                        "RGB frame byte length {expected_len} for {}x{}",
                        frame.width, frame.height
                    ),
                    actual: vec![frame.data.len()],
                });
            }
        }

        plan.reserve_buffers()?;
        let shared = plan.shared_resize(frames.len(), frames[0].width, frames[0].height);
        let temporal_patch_size = self.config.temporal_patch_size;
        let mut all_patches =
            buffer_pool::try_take(plan.output_values).map_err(|error| self.refused(error))?;
        let values_per_group = plan.grid_h * plan.grid_w * plan.patch_features;
        let fill_band = |first_group: usize,
                         output_band: &mut [u8]|
         -> Result<(), TransformError> {
            let mut scratch = ClipResizeScratch::default();
            for (group_offset, group_output) in output_band.chunks_mut(values_per_group).enumerate()
            {
                let temporal_index = first_group + group_offset;
                let prepared = prepare_video_rgb_chunk(
                    frames,
                    (temporal_index, temporal_patch_size),
                    &plan,
                    shared.as_ref(),
                    &mut scratch,
                    |error| {
                        TransformError::ReserveRefused(format!(
                            "cannot reserve {} resized video frame ({}x{}): {error}",
                            self.config.model_name, plan.target_width, plan.target_height
                        ))
                    },
                )?;
                let mut output_index = 0;
                self.patchify_video_rgb_chunk_into(
                    &prepared,
                    plan.grid_h,
                    plan.grid_w,
                    group_output,
                    &mut output_index,
                )?;
                debug_assert_eq!(output_index, group_output.len());
            }
            Ok(())
        };
        let parallel_tasks = task_count(all_patches.len(), plan.grid_t, 1);
        if parallel_tasks <= 1 {
            fill_band(0, &mut all_patches)?;
            return Self::finish_video(plan, all_patches);
        }
        let groups_per_task = plan.grid_t.div_ceil(parallel_tasks);
        let mut errors = (0..parallel_tasks).map(|_| None).collect::<Vec<_>>();
        parallel_scope(|scope| {
            for (task_index, (output_band, error_slot)) in all_patches
                .chunks_mut(groups_per_task * values_per_group)
                .zip(errors.iter_mut())
                .enumerate()
            {
                let fill_band = &fill_band;
                scope.spawn(move |_| {
                    *error_slot = fill_band(task_index * groups_per_task, output_band).err();
                });
            }
        });
        if let Some(error) = errors.into_iter().flatten().next() {
            return Err(error);
        }

        Self::finish_video(plan, all_patches)
    }

    fn calculate_num_tokens(&self, width: u32, height: u32) -> Result<usize, TransformError> {
        // A size the reference refuses (an aspect ratio past its limit) is refused here as at
        // preprocessing, not counted at the minimum size.
        let (new_height, new_width) = self.smart_resize(height as usize, width as usize)?;
        let (grid_t, grid_h, grid_w) = self.calculate_grid_thw(new_height, new_width, 1);
        Ok(self.calculate_tokens_from_grid(grid_t, grid_h, grid_w))
    }

    fn model_name(&self) -> &'static str {
        self.config.model_name
    }

    fn get_processed_size(&self) -> Option<(u32, u32)> {
        None
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn image_work_counts_the_source_a_resize_reads() {
        let big = DynamicImage::new_rgb8(4096, 3072);
        let small = DynamicImage::new_rgb8(1000, 1000);
        assert!(image_work(&big, 1148, 840) > 2 * image_work(&small, 1008, 1008));
    }

    #[test]
    fn weighted_runs_put_the_heaviest_items_apart() {
        let runs = weighted_runs(vec!["big-a", "big-b", "small"], &[100, 100, 1], 2);
        let mut loads: Vec<usize> = runs
            .iter()
            .map(|run| {
                run.iter()
                    .map(|item| if item.starts_with("big") { 100 } else { 1 })
                    .sum()
            })
            .collect();
        loads.sort_unstable();
        assert_eq!(loads, vec![100, 101]);
    }

    #[test]
    fn weighted_runs_fill_every_run_the_split_allows() {
        let runs =
            |n: usize, tasks: usize| weighted_runs((0..n).collect::<Vec<_>>(), &vec![1; n], tasks);
        assert_eq!(runs(9, 8).len(), 8);
        assert_eq!(runs(5, 4).len(), 4);
        assert_eq!(runs(3, 8).len(), 3);
        assert!(runs(9, 8).iter().all(|run| !run.is_empty()));
        let mut seen: Vec<usize> = runs(9, 8).into_iter().flatten().collect();
        seen.sort_unstable();
        assert_eq!(
            seen,
            (0..9).collect::<Vec<_>>(),
            "every item lands exactly once"
        );
    }

    use image::RgbImage;

    use super::*;
    use crate::vision::transforms::to_tensor_no_norm;

    fn tensor_through_table(image: &DynamicImage, mean: &[f64; 3], std: &[f64; 3]) -> Array3<f32> {
        let table = pixel_norm(&PreProcessorConfig::default(), *mean, *std, 1).table_f32();
        let mut tensor = to_tensor_no_norm(image);
        for (channel, mut plane) in tensor.outer_iter_mut().enumerate() {
            plane.mapv_inplace(|value| table[channel][value as usize]);
        }
        tensor
    }

    #[test]
    fn test_preprocess_per_image_concat_matches_batch() {
        use crate::{
            types::{FieldLayout, Modality},
            vision::processors::{Qwen2VLProcessor, Qwen3VLProcessor},
        };

        type Build = fn(&PreProcessorConfig) -> Box<dyn VisionPreProcessor>;
        let builders: [Build; 2] = [
            |config| Box::new(Qwen2VLProcessor::from_preprocessor_config(config)),
            |config| Box::new(Qwen3VLProcessor::from_config_for(config, Modality::Image)),
        ];
        for build in builders {
            let defaults = build(&PreProcessorConfig::default());
            let config = PreProcessorConfig {
                image_mean: Some(defaults.default_mean().to_vec()),
                image_std: Some(defaults.default_std().to_vec()),
                min_pixels: Some(56 * 56),
                max_pixels: Some(112 * 112),
                ..Default::default()
            };
            let processor = build(&config);
            assert!(processor.supports_per_image_preprocessing());
            let images = [
                create_sized_pattern_frame(7, 9, 3),
                create_sized_pattern_frame(12, 6, 42),
                create_sized_pattern_frame(8, 8, 250),
            ];

            let batched = processor
                .preprocess(&images.iter().collect::<Vec<_>>())
                .unwrap();

            let layouts = std::collections::HashMap::from([
                ("image_grid_thw".to_string(), FieldLayout::Batched),
                ("patches_per_image".to_string(), FieldLayout::Batched),
            ]);
            let parts = images
                .iter()
                .map(|image| processor.preprocess(&[image]).unwrap())
                .collect::<Vec<_>>();
            let merged = PreprocessedEncoderInputs::concat(parts, &layouts).unwrap();

            assert_eq!(merged.encoder_input_shape(), batched.encoder_input_shape());
            assert_eq!(merged.feature_token_counts, batched.feature_token_counts);
            assert_eq!(merged.item_sizes, batched.item_sizes);
            let merged_values = merged.encoder_input.flat_f32().into_owned();
            let batched_values = batched.encoder_input.flat_f32().into_owned();
            for (idx, (&got, &want)) in merged_values.iter().zip(batched_values.iter()).enumerate()
            {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "merged patch value differs at index {idx}: got {got}, want {want}"
                );
            }
            for key in ["image_grid_thw", "patches_per_image"] {
                let (merged_extra, batched_extra) = (
                    merged.model_specific.get(key).unwrap(),
                    batched.model_specific.get(key).unwrap(),
                );
                assert!(
                    matches!(
                        (merged_extra, batched_extra),
                        (
                            ModelSpecificValue::IntTensor { data: got, shape: got_shape },
                            ModelSpecificValue::IntTensor { data: want, shape: want_shape },
                        ) if got == want && got_shape == want_shape
                    ),
                    "model-specific value {key:?} differs between merged and batched outputs"
                );
            }
        }
    }

    pub(super) fn create_test_config() -> QwenVLConfig {
        QwenVLConfig {
            patch_size: 14,
            merge_size: 2,
            min_pixels: 256 * 28 * 28,
            max_pixels: 1280 * 28 * 28,
            video_min_pixels: 256 * 28 * 28,
            video_max_pixels: 1280 * 28 * 28,
            video_resize_mode: QwenVideoResizeMode::TotalVolume,
            temporal_patch_size: 2,
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
            model_name: "test-qwen-vl",
        }
    }

    #[test]
    fn smart_resize_with_the_floor_matches_the_minimax_m3_reference() {
        let golden: serde_json::Value = serde_json::from_slice(
            &std::fs::read(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/fixtures/golden/qwen_smart_resize.json"
            ))
            .unwrap(),
        )
        .unwrap();
        let family = &golden["families"]["minimax_m3"];
        let as_usize = |v: &serde_json::Value| v.as_u64().unwrap() as usize;
        let processor = QwenVLProcessorBase::new(QwenVLConfig {
            patch_size: as_usize(&family["patch_size"]),
            merge_size: as_usize(&family["merge_size"]),
            min_pixels: as_usize(&family["min_pixels"]),
            max_pixels: as_usize(&family["max_pixels"]),
            video_min_pixels: as_usize(&family["min_pixels"]),
            video_max_pixels: as_usize(&family["max_pixels"]),
            video_resize_mode: QwenVideoResizeMode::PerFrame,
            temporal_patch_size: 2,
            mean: [0.5; 3],
            std: [0.5; 3],
            model_name: "minimax_m3",
        })
        .raise_rounded_sides_to_factor();
        let cases = family["cases"].as_array().unwrap();
        assert!(!cases.is_empty());
        for case in cases {
            let (height, width) = (as_usize(&case["height"]), as_usize(&case["width"]));
            let got = processor.smart_resize(height, width).ok();
            let want = case["resized"]
                .as_array()
                .map(|r| (as_usize(&r[0]), as_usize(&r[1])));
            assert_eq!(got, want, "{height}x{width}");
        }
    }

    fn create_video_test_config() -> QwenVLConfig {
        QwenVLConfig {
            patch_size: 2,
            merge_size: 1,
            min_pixels: 1,
            max_pixels: 1024 * 1024,
            video_min_pixels: 1,
            video_max_pixels: 1024 * 1024,
            video_resize_mode: QwenVideoResizeMode::TotalVolume,
            temporal_patch_size: 2,
            mean: [0.5, 0.25, 0.75],
            std: [0.5, 0.25, 0.5],
            model_name: "test-qwen-vl-video",
        }
    }

    fn create_pattern_frame(seed: u8) -> DynamicImage {
        let mut image = RgbImage::new(4, 4);
        for y in 0..4 {
            for x in 0..4 {
                image.put_pixel(
                    x,
                    y,
                    image::Rgb([
                        seed.wrapping_add((x * 3 + y) as u8),
                        seed.wrapping_add((x + y * 5) as u8),
                        seed.wrapping_add((x * 7 + y * 11) as u8),
                    ]),
                );
            }
        }
        DynamicImage::ImageRgb8(image)
    }

    fn rgb_views(frames: &[DynamicImage]) -> Vec<RgbFrameRef<'_>> {
        frames
            .iter()
            .map(|frame| {
                let DynamicImage::ImageRgb8(rgb) = frame else {
                    panic!("test frame is not RGB8");
                };
                RgbFrameRef {
                    width: rgb.width(),
                    height: rgb.height(),
                    data: rgb.as_raw(),
                }
            })
            .collect()
    }

    fn rgb_video_path_matches_dynamic(
        processor: &QwenVLProcessorBase,
        frames: &[DynamicImage],
        what: &str,
    ) -> (PreprocessedEncoderInputs, PreprocessedEncoderInputs) {
        let rgb_frames = rgb_views(frames);
        let dynamic = processor
            .preprocess_video(frames, &VideoClipOptions::sampled_at(2.0))
            .unwrap();
        let rgb = processor
            .preprocess_video_rgb(&rgb_frames, &VideoClipOptions::sampled_at(2.0))
            .unwrap();
        assert_eq!(
            dynamic.encoder_input.shape(),
            rgb.encoder_input.shape(),
            "{what}: the encoder input shapes differ"
        );
        let dynamic_values = dynamic.encoder_input.flat_f32().into_owned();
        let rgb_values = rgb.encoder_input.flat_f32().into_owned();
        for (idx, (&got, &want)) in rgb_values.iter().zip(dynamic_values.iter()).enumerate() {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{what}: the RGB video path diverges at index {idx}: got {got}, want {want}"
            );
        }
        (dynamic, rgb)
    }

    fn create_sized_pattern_frame(w: u32, h: u32, seed: u8) -> DynamicImage {
        let mut image = RgbImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                image.put_pixel(
                    x,
                    y,
                    image::Rgb([
                        seed.wrapping_add((x * 3 + y) as u8),
                        seed.wrapping_add((x + y * 5) as u8),
                        seed.wrapping_add((x * 7 + y * 11) as u8),
                    ]),
                );
            }
        }
        DynamicImage::ImageRgb8(image)
    }

    #[test]
    fn test_prepare_video_frame_chunk_reuses_temporal_padding() {
        let frames = [[1_u8, 2, 3], [4, 5, 6], [7, 8, 9]];
        let prepare_calls = std::cell::Cell::new(0);
        let mut prepared = Vec::new();

        prepare_video_frame_chunk(3, 1, 2, &mut prepared, |frame_index| {
            prepare_calls.set(prepare_calls.get() + 1);
            Ok(VideoFrameRgb {
                width: 1,
                height: 1,
                data: Cow::Borrowed(&frames[frame_index]),
            })
        })
        .unwrap();

        assert_eq!(prepare_calls.get(), 1);
        assert_eq!(prepared.len(), 2);
        assert_eq!(prepared[0].data.as_ref(), prepared[1].data.as_ref());
    }

    #[test]
    fn test_preprocess_image_matches_tensor_patchify_with_resize() {
        let processor = QwenVLProcessorBase::new(create_video_test_config());
        let config = PreProcessorConfig {
            image_mean: Some(processor.default_mean().to_vec()),
            image_std: Some(processor.default_std().to_vec()),
            ..Default::default()
        };
        let processor = processor.with_preprocessor_config(&config);
        let image = create_sized_pattern_frame(7, 9, 3);
        let (target_h, target_w) = processor.smart_resize(9, 7).unwrap();
        assert!(
            (target_w as u32, target_h as u32) != (7u32, 9u32),
            "test must force a resize; target {target_w}x{target_h} should differ from 7x9"
        );

        let result = processor.preprocess(&[&image]).unwrap();
        let actual = result.encoder_input.flat_f32().into_owned();

        let resized = resize_bicubic_torch_aa(&image, target_w as u32, target_h as u32);
        let tensor = tensor_through_table(
            &resized,
            &processor.default_mean(),
            &processor.default_std(),
        );
        let (grid_t, grid_h, grid_w) = processor.calculate_grid_thw(target_h, target_w, 1);
        let mut expected = Vec::new();
        processor
            .patchify_into(&tensor, grid_t, grid_h, grid_w, &mut expected)
            .unwrap();

        assert_eq!(actual.len(), expected.len());
        for (idx, (&got, &want)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "image patch value differs at index {idx}: got {got}, want {want}"
            );
        }
    }

    #[test]
    fn test_patchify_image_rgb_block_band_matches_tensor_patchify_with_resize() {
        let processor = QwenVLProcessorBase::new(create_video_test_config());
        let image = create_sized_pattern_frame(7, 9, 3);
        let (target_h, target_w) = processor.smart_resize(9, 7).unwrap();
        let resized = resize_bicubic_torch_aa(&image, target_w as u32, target_h as u32);
        let tensor = tensor_through_table(
            &resized,
            &processor.default_mean(),
            &processor.default_std(),
        );
        let (grid_t, grid_h, grid_w) = processor.calculate_grid_thw(target_h, target_w, 1);
        let mut expected = Vec::new();
        processor
            .patchify_into(&tensor, grid_t, grid_h, grid_w, &mut expected)
            .unwrap();

        let (width, height, raw) = rgb_bytes(&resized);
        assert_eq!((width, height), (target_w, target_h));
        let patch_size = processor.config.patch_size;
        let merge_size = processor.config.merge_size;
        let temporal_patch_size = processor.config.temporal_patch_size;
        let merged_patch = merge_size * patch_size;
        let pr_blocks = grid_h / merge_size;
        let pc_blocks = grid_w / merge_size;
        let n_blocks = pr_blocks * pc_blocks;
        assert!(
            n_blocks > 1,
            "test must exercise multiple image patch blocks"
        );
        let block_out = merge_size * merge_size * 3 * temporal_patch_size * patch_size * patch_size;
        let mean = processor.default_mean();
        let std = processor.default_std();
        let offset: [f32; 3] = std::array::from_fn(|c| mean[c] as f32 * 255.0);
        let divisor: [f32; 3] = std::array::from_fn(|c| std[c] as f32 * 255.0);
        let patch_features = 3 * temporal_patch_size * patch_size * patch_size;
        let norm = PixelNorm {
            scale: 1.0,
            offset,
            divisor,
            channel_block: temporal_patch_size * patch_size * patch_size,
        };

        let mut actual = vec![0u8; expected.len()];
        let split_blocks = n_blocks / 2;
        let split_at = split_blocks * block_out;
        let (first, second) = actual.split_at_mut(split_at);
        assert_eq!(SubPatchSplit::for_image(patch_size), SubPatchSplit::Rows);
        QwenVLProcessorBase::patchify_image_rgb_block_band::<SplitByRows>(
            raw.as_ref(),
            width,
            patch_size,
            merge_size,
            temporal_patch_size,
            merged_patch,
            pc_blocks,
            0,
            first,
        );
        QwenVLProcessorBase::patchify_image_rgb_block_band::<SplitByRows>(
            raw.as_ref(),
            width,
            patch_size,
            merge_size,
            temporal_patch_size,
            merged_patch,
            pc_blocks,
            split_blocks,
            second,
        );

        let actual = EncoderInput::bytes(
            Array2::from_shape_vec((actual.len() / patch_features, patch_features), actual)
                .expect("patch rows"),
            norm,
        )
        .flat_f32()
        .into_owned();
        assert_eq!(actual.len(), expected.len());
        for (idx, (&got, &want)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "image block-band patch value differs at index {idx}: got {got}, want {want}"
            );
        }
    }

    #[test]
    fn test_preprocess_video_rgb_matches_dynamic_with_resize() {
        let processor = QwenVLProcessorBase::new(create_video_test_config());
        let config = PreProcessorConfig {
            image_mean: Some(processor.default_mean().to_vec()),
            image_std: Some(processor.default_std().to_vec()),
            ..Default::default()
        };
        let processor = processor.with_preprocessor_config(&config);
        let frames = vec![
            create_sized_pattern_frame(7, 9, 3),
            create_sized_pattern_frame(7, 9, 101),
        ];
        let (target_h, target_w) = processor.smart_resize_video(frames.len(), 9, 7).unwrap();
        assert!(
            (target_w as u32, target_h as u32) != (7u32, 9u32),
            "test must force a resize; target {target_w}x{target_h} should differ from 7x9"
        );

        rgb_video_path_matches_dynamic(&processor, &frames, "resized video");
    }

    #[test]
    fn test_preprocess_video_rgb_matches_dynamic_with_resize_and_padding() {
        let processor = QwenVLProcessorBase::new(create_video_test_config());
        let config = PreProcessorConfig {
            image_mean: Some(processor.default_mean().to_vec()),
            image_std: Some(processor.default_std().to_vec()),
            ..Default::default()
        };
        let processor = processor.with_preprocessor_config(&config);
        let frames = vec![
            create_sized_pattern_frame(7, 9, 3),
            create_sized_pattern_frame(7, 9, 101),
            create_sized_pattern_frame(7, 9, 177),
        ];
        assert_ne!(
            frames.len() % processor.temporal_patch_size(),
            0,
            "test must force temporal padding"
        );
        let (target_h, target_w) = processor.smart_resize_video(frames.len(), 9, 7).unwrap();
        assert!(
            (target_w as u32, target_h as u32) != (7u32, 9u32),
            "test must force a resize; target {target_w}x{target_h} should differ from 7x9"
        );

        rgb_video_path_matches_dynamic(&processor, &frames, "resized padded video");
    }

    #[test]
    fn tiny_video_reserves_upsampled_patches_before_allocation() {
        use std::sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        };

        use crate::vision::processor::with_video_memory_reservation;

        let side = 28 * 235;
        let processor = QwenVLProcessorBase::new(QwenVLConfig {
            video_min_pixels: 2 * side * side,
            video_max_pixels: 2 * side * side,
            ..create_test_config()
        });
        let clip = VideoClipOptions::sampled_at(2.0);
        let pixels = [0; 8 * 8 * 3];
        let frame = RgbFrameRef {
            width: 8,
            height: 8,
            data: &pixels,
        };
        let planned = processor
            .plan_video(2, frame.width, frame.height, &clip)
            .unwrap();
        assert!(planned.output_values >= 240 * 1024 * 1024);

        let seen = Arc::new(AtomicUsize::new(0));
        let budget_seen = Arc::clone(&seen);
        let error = with_video_memory_reservation(
            Some(Arc::new(move |buffer| {
                let VideoBuffer::OutputElements(elements) = buffer else {
                    panic!("expected the patch allocation");
                };
                budget_seen.store(elements, Ordering::Relaxed);
                Err("test byte budget exhausted".into())
            })),
            || processor.preprocess_video_rgb(&[frame, frame], &clip),
        )
        .unwrap_err();
        assert!(matches!(error, TransformError::CpuBudgetExhausted(_)));
        assert_eq!(seen.load(Ordering::Relaxed), planned.output_values);
    }

    #[test]
    fn test_qwen_vl_base_factor() {
        let processor = QwenVLProcessorBase::new(create_test_config());
        assert_eq!(processor.get_factor(), 28); // 14 * 2
    }

    #[test]
    fn test_video_dimension_guards() {
        let qwen = QwenVLProcessorBase::new(create_test_config());
        let permissive = qwen.clone().allow_video_dimensions_below_factor();
        let per_frame = QwenVLProcessorBase::new(QwenVLConfig {
            video_resize_mode: QwenVideoResizeMode::PerFrame,
            ..create_test_config()
        });
        for (height, width, scaled, framed) in [
            (20, 100, (168, 728), (224, 1008)),
            (100, 20, (728, 168), (1008, 224)),
            (1, 1, (336, 336), (448, 448)),
            (27, 28, (336, 336), (448, 476)),
            (28, 27, (336, 336), (476, 448)),
        ] {
            assert_eq!(
                qwen.smart_resize_video(2, height, width).unwrap(),
                scaled,
                "{width} x {height}"
            );
            assert_eq!(
                per_frame.smart_resize_video(2, height, width).unwrap(),
                framed,
                "{width} x {height} a frame"
            );
            assert!(permissive.smart_resize_video(2, height, width).is_ok());
        }
        let small_bounds = |video_min_pixels| {
            QwenVLProcessorBase::new(QwenVLConfig {
                video_resize_mode: QwenVideoResizeMode::PerFrame,
                video_min_pixels,
                video_max_pixels: 12_845_056,
                ..create_test_config()
            })
        };
        for (height, width, framed) in [
            (13, 2600, (28, 812)),
            (14, 2800, (28, 812)),
            (12, 20, (56, 84)),
            (1, 1, (56, 56)),
        ] {
            assert_eq!(
                small_bounds(3136)
                    .smart_resize_video(2, height, width)
                    .unwrap(),
                framed,
                "{width} x {height} a frame"
            );
        }
        assert_eq!(
            small_bounds(0).smart_resize_video(2, 13, 2600).unwrap(),
            (28, 2604)
        );
        assert!(matches!(
            per_frame.smart_resize_video(2, 2, 401),
            Err(TransformError::InvalidShape { expected, actual })
                if expected.contains("aspect ratio") && actual == [2, 401]
        ));
        // A side ratio past the bound stays refused on the scaled size, and
        // the refusal names the size the caller gave.
        assert!(matches!(
            qwen.smart_resize_video(2, 2, 401),
            Err(TransformError::InvalidShape { expected, actual })
                if expected.contains("aspect ratio") && actual == [2, 401]
        ));
        for processor in [&qwen, &permissive] {
            for (height, width) in [(0, 100), (100, 0), (0, 0)] {
                assert!(matches!(
                    processor.smart_resize_video(2, height, width),
                    Err(TransformError::InvalidShape { .. })
                ));
            }
        }
        for (height, width) in [(28, 28), (100, 100), (720, 1280)] {
            assert_eq!(
                qwen.smart_resize_video(2, height, width).unwrap(),
                permissive.smart_resize_video(2, height, width).unwrap()
            );
        }
    }

    #[test]
    fn smart_resize_never_returns_a_zero_side_under_a_zero_pixel_budget() {
        let processor = QwenVLProcessorBase::new(QwenVLConfig {
            min_pixels: 0,
            ..create_test_config()
        });
        assert_eq!(processor.smart_resize(1, 100).unwrap(), (28, 112));
        assert_eq!(processor.smart_resize(100, 1).unwrap(), (112, 28));
        assert_eq!(processor.smart_resize(13, 13).unwrap(), (28, 28));

        let processor = QwenVLProcessorBase::new(create_test_config());
        let (h, w) = processor.smart_resize(1, 100).unwrap();
        assert!(
            h >= 28 && w >= 28 && h * w >= processor.min_pixels(),
            "{h}x{w}"
        );
    }

    #[test]
    fn test_smart_resize_within_bounds() {
        let processor = QwenVLProcessorBase::new(create_test_config());
        let (h, w) = processor.smart_resize(500, 500).unwrap();

        assert_eq!(h % 28, 0);
        assert_eq!(w % 28, 0);
        assert!(h * w >= processor.min_pixels());
        assert!(h * w <= processor.max_pixels());
    }

    #[test]
    fn test_smart_resize_video_matches_hf_actual_frame_beta() {
        let processor = QwenVLProcessorBase::new(QwenVLConfig {
            patch_size: 16,
            merge_size: 2,
            min_pixels: 1,
            max_pixels: 16_777_216,
            video_min_pixels: 1,
            video_max_pixels: 16_777_216,
            video_resize_mode: QwenVideoResizeMode::TotalVolume,
            temporal_patch_size: 2,
            mean: [0.5; 3],
            std: [0.5; 3],
            model_name: "test-qwen-vl-video-budget",
        });

        let (height, width) = processor.smart_resize_video(1, 3000, 3000).unwrap();

        // Hugging Face uses the padded frame count for the threshold, but the
        // actual frame count for beta. Preserve that behavior for parity.
        assert_eq!((height, width), (4096, 4096));
    }

    #[test]
    fn a_portrait_frame_is_held_to_the_limit_by_its_height() {
        let processor = QwenVLProcessorBase::new(QwenVLConfig {
            video_max_pixels: 1 << 30,
            ..create_test_config()
        });
        let (height, width) = (14_000_u64, 3_500_u64);
        let limit = image::Limits::default().max_alloc.unwrap();
        assert!(width * width * TENSOR_PIXEL_BYTES <= limit);
        assert!(width * height * TENSOR_PIXEL_BYTES > limit);
        assert!(processor.smart_resize_video(2, 14_000, 3_500).is_err());
        assert!(QwenVLProcessorBase::new(create_test_config())
            .smart_resize_video(2, 14_000, 3_500)
            .is_ok());
    }

    #[test]
    fn test_smart_resize_extreme_aspect_ratio_error() {
        let processor = QwenVLProcessorBase::new(create_test_config());
        let result = processor.smart_resize(100, 30000);
        assert!(result.is_err());
    }

    #[test]
    fn test_calculate_grid_thw() {
        let processor = QwenVLProcessorBase::new(create_test_config());
        let (t, h, w) = processor.calculate_grid_thw(448, 448, 1);

        assert_eq!(t, 1);
        assert_eq!(h, 448 / 14);
        assert_eq!(w, 448 / 14);
    }

    #[test]
    fn test_calculate_tokens() {
        let processor = QwenVLProcessorBase::new(create_test_config());
        let tokens = processor.calculate_tokens_from_grid(1, 32, 32);
        assert_eq!(tokens, (32 * 32) / 4);
    }

    #[test]
    fn fixed_timing_rate_must_be_finite_and_positive() {
        let frames = vec![create_pattern_frame(3), create_pattern_frame(101)];
        for rate in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let processor = QwenVLProcessorBase::new(create_video_test_config())
                .with_video_timing(QwenVideoTiming::FixedRate(rate));
            match processor.preprocess_video(&frames, &VideoClipOptions::sampled_at(2.0)) {
                Err(TransformError::ShapeError(message)) => {
                    assert!(message.contains("timing rate"), "rate {rate}: {message}");
                }
                Err(other) => panic!("rate {rate}: {other}"),
                Ok(_) => panic!("rate {rate} was accepted"),
            }
        }
    }

    #[test]
    fn test_preprocess_video_matches_tensor_patchify() {
        let processor = QwenVLProcessorBase::new(create_video_test_config());
        let config = PreProcessorConfig {
            image_mean: Some(processor.default_mean().to_vec()),
            image_std: Some(processor.default_std().to_vec()),
            ..Default::default()
        };
        let processor = processor.with_preprocessor_config(&config);
        let frames = vec![create_pattern_frame(3), create_pattern_frame(101)];

        let result = processor
            .preprocess_video(&frames, &VideoClipOptions::sampled_at(2.0))
            .unwrap();
        let actual = result.encoder_input.flat_f32().into_owned();

        let tensors = frames
            .iter()
            .map(|frame| {
                tensor_through_table(frame, &processor.default_mean(), &processor.default_std())
            })
            .collect::<Vec<_>>();
        let (grid_t, grid_h, grid_w) = processor.calculate_grid_thw(4, 4, frames.len());
        let mut expected = Vec::new();
        processor
            .patchify_video_into(&tensors, grid_t, grid_h, grid_w, &mut expected)
            .unwrap();

        assert_eq!(actual.len(), expected.len());
        for (idx, (&got, &want)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "video patch value differs at index {idx}: got {got}, want {want}"
            );
        }
    }

    #[test]
    fn test_preprocess_video_rgb_matches_dynamic_video() {
        let processor = QwenVLProcessorBase::new(create_video_test_config());
        let config = PreProcessorConfig {
            image_mean: Some(processor.default_mean().to_vec()),
            image_std: Some(processor.default_std().to_vec()),
            ..Default::default()
        };
        let processor = processor.with_preprocessor_config(&config);
        let frames = vec![
            create_pattern_frame(3),
            create_pattern_frame(101),
            create_pattern_frame(177),
        ];

        let (dynamic_result, rgb_result) =
            rgb_video_path_matches_dynamic(&processor, &frames, "video");
        let mut dynamic_keys = dynamic_result.model_specific.keys().collect::<Vec<_>>();
        let mut rgb_keys = rgb_result.model_specific.keys().collect::<Vec<_>>();
        dynamic_keys.sort();
        rgb_keys.sort();
        assert_eq!(dynamic_keys, rgb_keys);
    }

    #[test]
    fn test_preprocess_video_rgb_matches_dynamic_video_parallel_blocks() {
        let processor = QwenVLProcessorBase::new(create_video_test_config());
        let config = PreProcessorConfig {
            image_mean: Some(processor.default_mean().to_vec()),
            image_std: Some(processor.default_std().to_vec()),
            ..Default::default()
        };
        let processor = processor.with_preprocessor_config(&config);
        let frames = vec![
            create_sized_pattern_frame(280, 280, 3),
            create_sized_pattern_frame(280, 280, 101),
        ];

        rgb_video_path_matches_dynamic(&processor, &frames, "parallel-block video");
    }
}

#[cfg(test)]
mod wire_tests {
    use image::{DynamicImage, RgbImage};

    use super::*;
    use crate::{
        encoder_inputs::{f16c_kernel_runs, EncoderDtype},
        pixel_convert::tests::{f16_formula_probe, f16_oracle},
        vision::{execution::on_caller, processors::Qwen3VLProcessor},
    };

    pub(super) fn gradient(w: u32, h: u32, seed: u32) -> DynamicImage {
        DynamicImage::ImageRgb8(RgbImage::from_fn(w, h, |x, y| {
            image::Rgb([
                ((seed + x * 7 + y * 3) % 256) as u8,
                ((seed + x * 5 + y * 11) % 256) as u8,
                ((seed + x + y * 2) % 256) as u8,
            ])
        }))
    }

    #[test]
    fn the_one_pass_wire_equals_the_patch_bytes_written_in_that_dtype() {
        let configs = [
            PreProcessorConfig::from_json(
                r#"{"patch_size":16,"temporal_patch_size":2,"merge_size":2,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"size":{"longest_edge":16777216,"shortest_edge":65536}}"#,
            )
            .unwrap(),
            PreProcessorConfig::from_json(
                r#"{"patch_size":14,"temporal_patch_size":2,"merge_size":2,"image_mean":[0.48145466,0.4578275,0.40821073],"image_std":[0.26862954,0.26130258,0.27577711],"min_pixels":3136,"max_pixels":12845056}"#,
            )
            .unwrap(),
        ];
        let processors = [
            Qwen3VLProcessor::from_preprocessor_config(&configs[0]),
            Qwen3VLProcessor::from_preprocessor_config(&configs[1]),
        ];
        let batches: Vec<Vec<DynamicImage>> = vec![
            vec![gradient(640, 480, 1)],
            vec![gradient(37, 23, 2)],
            vec![
                gradient(259, 194, 3),
                gradient(100, 20, 4),
                gradient(1296, 972, 5),
            ],
        ];
        for processor in &processors {
            for images in &batches {
                let images: Vec<&DynamicImage> = images.iter().collect();
                let two_pass = processor.preprocess(&images).unwrap();
                for dtype in [
                    EncoderDtype::BFloat16,
                    EncoderDtype::Float16,
                    EncoderDtype::Float32,
                ] {
                    let wire = processor
                        .preprocess_wire(&images, dtype)
                        .expect("the Qwen base writes wires")
                        .unwrap();
                    assert_eq!(wire.encoder_input.shape(), two_pass.encoder_input.shape());
                    assert_eq!(wire.feature_token_counts, two_pass.feature_token_counts);
                    assert_eq!(wire.item_sizes, two_pass.item_sizes);
                    assert_eq!(
                        wire.model_specific.len(),
                        two_pass.model_specific.len(),
                        "model-specific keys"
                    );
                    let want = if dtype == EncoderDtype::Float16 {
                        let oracle = f16_oracle(&two_pass.encoder_input);
                        assert!(
                            two_pass.encoder_input.write_as(dtype) == oracle,
                            "{dtype} two-pass write_as differs for a batch of {}",
                            images.len()
                        );
                        oracle
                    } else {
                        two_pass.encoder_input.write_as(dtype)
                    };
                    assert!(
                        wire.encoder_input.write_as(dtype) == want,
                        "{dtype} bytes differ for a batch of {}",
                        images.len()
                    );
                    assert!(
                        matches!(wire.encoder_input, EncoderInput::Wire { dtype: d, .. } if d == dtype)
                    );
                }
                if f16c_kernel_runs() {
                    let f16_before = f16_formula_probe::count();
                    let _ = on_caller(|| {
                        processor
                            .preprocess_wire(&images, EncoderDtype::Float16)
                            .expect("the Qwen base writes wires")
                            .unwrap()
                    });
                    assert!(
                        f16_formula_probe::count() > f16_before,
                        "Float16 one-pass wire must run F16Formula for a batch of {}",
                        images.len()
                    );
                }
                assert!(processor
                    .preprocess_wire(&images, EncoderDtype::Uint8)
                    .is_none());
            }
        }
    }
}

#[cfg(test)]
mod buffer_pool_tests {
    use super::{tests::create_test_config, wire_tests::gradient, *};
    use crate::{
        buffer_pool::{self, BufferPool, SENTINEL},
        encoder_inputs::EncoderDtype,
    };

    #[test]
    fn the_band_writers_write_every_byte_of_their_band() {
        let processor = QwenVLProcessorBase::new(create_test_config());
        let image = gradient(448, 448, 3);
        let batch = processor.plan_image_batch(&[&image]).expect("planned");
        let plan = &batch.plans[0];
        assert!(!plan.needs_resize);
        for dtype in [EncoderDtype::Float32, EncoderDtype::BFloat16] {
            let writer = WireWriter::new(&batch.norm, dtype).expect("a float writer");
            let len = plan.patch_values * writer.element_size();
            let mut zeroed = vec![0u8; len];
            let mut primed = vec![SENTINEL; len];
            for band in [&mut zeroed, &mut primed] {
                processor
                    .patchify_image_rgb_wire_with(&image, plan.grid_h, plan.grid_w, band, &writer)
                    .expect("written");
            }
            assert!(
                zeroed == primed,
                "{dtype}: a byte of the wire band was left unwritten"
            );
        }
        let mut zeroed = vec![0u8; plan.patch_values];
        let mut primed = vec![SENTINEL; plan.patch_values];
        for band in [&mut zeroed, &mut primed] {
            let mut written = 0;
            processor
                .patchify_image_rgb_into(&image, plan.grid_h, plan.grid_w, band, &mut written)
                .expect("written");
            assert_eq!(written, plan.patch_values);
        }
        assert!(
            zeroed == primed,
            "a byte of the patch band was left unwritten"
        );
    }

    #[test]
    fn a_preprocess_reuses_the_returned_buffer_and_writes_the_same_bytes() {
        static MINE: BufferPool = BufferPool::new();
        buffer_pool::with_pool(&MINE, || {
            let processor = QwenVLProcessorBase::new(create_test_config());
            let image = gradient(448, 448, 5);
            let wire = |processor: &QwenVLProcessorBase| {
                processor
                    .preprocess_wire(&[&image], EncoderDtype::Float32)
                    .expect("one-pass")
                    .expect("preprocessed")
                    .encoder_input
                    .into_bytes_as(EncoderDtype::Float32)
                    .expect("the wire moves out")
            };
            let first = wire(&processor);
            let address = first.as_ptr();
            let reference = first.clone();
            buffer_pool::recycle(first);
            let second = wire(&processor);
            assert_eq!(
                second.as_ptr(),
                address,
                "the second run took the first run's buffer"
            );
            assert!(second == reference, "the bytes differ on the reused buffer");
            let patches = |processor: &QwenVLProcessorBase| {
                processor
                    .preprocess(&[&image])
                    .expect("preprocessed")
                    .encoder_input
                    .into_bytes_as(EncoderDtype::Uint8)
                    .expect("the patch bytes")
            };
            let first = patches(&processor);
            assert_eq!(MINE.held(), 0, "the moved patch buffer is owned by caller");
            let address = first.as_ptr();
            let reference = first.clone();
            buffer_pool::recycle(first);
            let held = MINE.held();
            assert!(held > 0, "the patch buffer came back to the pool");
            let second = patches(&processor);
            assert_eq!(
                second.as_ptr(),
                address,
                "the second run took the first run's buffer"
            );
            assert!(second == reference, "the bytes differ on the reused buffer");
            buffer_pool::recycle(second);
            assert_eq!(
                MINE.held(),
                held,
                "the second run took and returned pooled buffers"
            );
        });
    }

    #[test]
    fn a_resized_photo_takes_its_pixels_from_the_pool_and_hands_them_back() {
        use crate::{buffer_pool::SMALLEST, vision::execution::on_caller};
        let processor = QwenVLProcessorBase::new(create_test_config());
        let wire = |image: &DynamicImage| {
            processor
                .preprocess_wire(&[image], EncoderDtype::Float32)
                .expect("one-pass")
                .expect("preprocessed")
                .encoder_input
                .into_bytes_as(EncoderDtype::Float32)
                .expect("the wire moves out")
        };
        let patches = |image: &DynamicImage| {
            processor
                .preprocess(&[image])
                .expect("preprocessed")
                .encoder_input
                .into_bytes_as(EncoderDtype::Uint8)
                .expect("the patch bytes")
        };
        let check = |path: &str, run: &dyn Fn(&DynamicImage) -> Vec<u8>| {
            let primed: &'static BufferPool = Box::leak(Box::new(BufferPool::new()));
            for class in 0..8 {
                primed.recycle(vec![SENTINEL; SMALLEST << class]);
            }
            for (width, height) in [(700, 500), (610, 650)] {
                let image = gradient(width, height, 9);
                let batch = processor.plan_image_batch(&[&image]).expect("planned");
                let plan = &batch.plans[0];
                assert!(plan.needs_resize);
                let resized = plan.target_width as usize * plan.target_height as usize * 3;
                let expected = run(&resize_bicubic_torch_aa(
                    &image,
                    plan.target_width,
                    plan.target_height,
                ));
                let empty: &'static BufferPool = Box::leak(Box::new(BufferPool::new()));
                let on_empty = buffer_pool::with_pool(empty, || on_caller(|| run(&image)));
                // Off x86-64 the resize rows allocate vectors of their exact
                // length, which the pool does not keep.
                if cfg!(target_arch = "x86_64") {
                    assert!(
                        empty.held() >= resized,
                        "{path} {width}x{height}: the resized pixels came back to the pool"
                    );
                }
                assert!(
                    on_empty == expected,
                    "{path} {width}x{height}: the pooled resize differs from the fresh one"
                );
                let written = buffer_pool::with_pool(primed, || on_caller(|| run(&image)));
                assert!(
                    written == expected,
                    "{path} {width}x{height}: a byte of the pooled resize was left unwritten"
                );
            }
        };
        check("wire", &wire);
        check("patch bytes", &patches);
    }
}

#[cfg(test)]
mod layout_tests {
    use image::{DynamicImage, RgbImage};

    use super::{tests::create_test_config, *};
    use crate::{
        encoder_inputs::{f32_to_bf16_bits, f32_to_f16_bits, EncoderDtype},
        pixel_convert::tests::f16_oracle,
        vision::execution::on_caller,
    };

    fn hashed(width: usize, height: usize) -> DynamicImage {
        hashed_from(width, height, 0)
    }

    fn hashed_from(width: usize, height: usize, seed: usize) -> DynamicImage {
        DynamicImage::ImageRgb8(RgbImage::from_fn(width as u32, height as u32, |x, y| {
            let at = seed + (y as usize * width + x as usize) * 3;
            image::Rgb([0, 1, 2].map(|c| (((at + c) as u64 * 2_654_435_761) >> 13) as u8))
        }))
    }

    fn reference_patches(
        rgb: &[u8],
        width: usize,
        grid: (usize, usize),
        (patch, merge, temporal): (usize, usize, usize),
    ) -> Vec<u8> {
        reference_clip_patches(&vec![rgb; temporal], width, grid, (patch, merge))
    }

    fn reference_clip_patches(
        frames: &[&[u8]],
        width: usize,
        (grid_h, grid_w): (usize, usize),
        (patch, merge): (usize, usize),
    ) -> Vec<u8> {
        let mut out = Vec::new();
        for pr in 0..grid_h / merge {
            for pc in 0..grid_w / merge {
                for mh in 0..merge {
                    for mw in 0..merge {
                        for c in 0..3 {
                            for rgb in frames {
                                for py in 0..patch {
                                    for px in 0..patch {
                                        let y = (pr * merge + mh) * patch + py;
                                        let x = (pc * merge + mw) * patch + px;
                                        out.push(rgb[(y * width + x) * 3 + c]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        out
    }

    #[test]
    fn every_image_patch_layout_puts_each_byte_where_its_definition_does() {
        let mut cases = Vec::new();
        for patch in [1, 5, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 33] {
            for merge in 1..=3 {
                for temporal in 1..=3 {
                    for blocks in [(1, 1), (2, 3)] {
                        let grid = (blocks.0 * merge, blocks.1 * merge);
                        cases.push((patch, merge, temporal, grid));
                    }
                }
            }
        }
        cases.push((14, 2, 2, (40, 42)));
        cases.push((16, 2, 2, (34, 36)));
        for (patch, merge, temporal, (grid_h, grid_w)) in cases {
            let processor = QwenVLProcessorBase::new(QwenVLConfig {
                patch_size: patch,
                merge_size: merge,
                temporal_patch_size: temporal,
                ..create_test_config()
            });
            let (width, height) = (grid_w * patch, grid_h * patch);
            let image = hashed(width, height);
            let (_, _, rgb) = rgb_bytes(&image);
            let expected =
                reference_patches(&rgb, width, (grid_h, grid_w), (patch, merge, temporal));
            let case =
                format!("patch {patch} merge {merge} temporal {temporal} grid {grid_h}x{grid_w}");
            let table = processor.transforms.norm.table_f32();
            let run = temporal * patch * patch;
            let wires = [
                EncoderDtype::BFloat16,
                EncoderDtype::Float16,
                EncoderDtype::Float32,
            ]
            .map(|dtype| {
                let mut wire = Vec::with_capacity(expected.len() * 4);
                for (i, &byte) in expected.iter().enumerate() {
                    let value = table[i / run % 3][usize::from(byte)];
                    match dtype {
                        EncoderDtype::BFloat16 => {
                            wire.extend_from_slice(&f32_to_bf16_bits(value).to_le_bytes());
                        }
                        EncoderDtype::Float16 => {
                            wire.extend_from_slice(&f32_to_f16_bits(value).to_le_bytes());
                        }
                        _ => wire.extend_from_slice(&value.to_bits().to_le_bytes()),
                    }
                }
                (dtype, wire)
            });
            for caller in [true, false] {
                let lay = |out: &mut Vec<u8>| {
                    let mut written = 0;
                    processor
                        .patchify_image_rgb_into(&image, grid_h, grid_w, out, &mut written)
                        .expect("laid out");
                };
                let mut bytes = vec![0u8; expected.len()];
                if caller {
                    on_caller(|| lay(&mut bytes));
                } else {
                    lay(&mut bytes);
                }
                assert!(bytes == expected, "{case} caller {caller}: patch bytes");
                for (dtype, expected_wire) in &wires {
                    let writer = WireWriter::new(&processor.transforms.norm, *dtype)
                        .expect("a float writer");
                    let mut wire = vec![0u8; expected_wire.len()];
                    let write = |wire: &mut [u8]| {
                        processor
                            .patchify_image_rgb_wire_with(&image, grid_h, grid_w, wire, &writer)
                            .expect("written");
                    };
                    if caller {
                        on_caller(|| write(&mut wire));
                    } else {
                        write(&mut wire);
                    }
                    assert!(
                        wire == *expected_wire,
                        "{case} caller {caller}: {dtype} wire"
                    );
                }
            }
        }
    }

    fn three_layouts(patch: usize) -> [(Vec<u8>, Vec<u8>); 3] {
        let (merge, temporal, (grid_h, grid_w)) = (2, 2, (2, 4));
        let processor = QwenVLProcessorBase::new(QwenVLConfig {
            patch_size: patch,
            merge_size: merge,
            temporal_patch_size: temporal,
            ..create_test_config()
        });
        let (width, height) = (grid_w * patch, grid_h * patch);
        let image = hashed(width, height);
        let second = hashed_from(width, height, 7);
        let (_, _, rgb) = rgb_bytes(&image);
        let (_, _, rgb2) = rgb_bytes(&second);
        let expected = reference_patches(&rgb, width, (grid_h, grid_w), (patch, merge, temporal));
        let clip = reference_clip_patches(
            &[&rgb[..], &rgb2[..]],
            width,
            (grid_h, grid_w),
            (patch, merge),
        );
        let table = processor.transforms.norm.table_f32();
        let run = temporal * patch * patch;
        let expected_wire: Vec<u8> = expected
            .iter()
            .enumerate()
            .flat_map(|(i, &byte)| {
                f32_to_bf16_bits(table[i / run % 3][usize::from(byte)]).to_le_bytes()
            })
            .collect();
        on_caller(|| {
            let mut bytes = vec![0u8; expected.len()];
            let mut written = 0;
            processor
                .patchify_image_rgb_into(&image, grid_h, grid_w, &mut bytes, &mut written)
                .expect("laid out");
            let writer = WireWriter::new(&processor.transforms.norm, EncoderDtype::BFloat16)
                .expect("a float writer");
            let mut wire = vec![0u8; expected_wire.len()];
            processor
                .patchify_image_rgb_wire_with(&image, grid_h, grid_w, &mut wire, &writer)
                .expect("written");
            let frames = [&rgb[..], &rgb2[..]].map(|data| VideoFrameRgb {
                width,
                height,
                data: Cow::Borrowed(data),
            });
            let mut video = vec![0u8; clip.len()];
            let mut written = 0;
            processor
                .patchify_video_rgb_chunk_into(&frames, grid_h, grid_w, &mut video, &mut written)
                .expect("laid out");
            [(bytes, expected), (wire, expected_wire), (video, clip)]
        })
    }

    #[test]
    fn every_patch_side_from_1_to_33_lays_out_as_its_definition() {
        for patch in 1..=33 {
            for (layout, (got, expected)) in ["image bytes", "image wire", "video"]
                .into_iter()
                .zip(three_layouts(patch))
            {
                assert!(got == expected, "patch {patch}: {layout}");
            }
        }
    }

    #[test]
    fn each_patch_side_takes_the_split_of_its_run() {
        use crate::vision::rgb_runs::{split_counts, RgbSplitter, SHORT_RUN, WHOLE_RUN};
        for patch in 1..=40 {
            let image = SubPatchSplit::for_image(patch);
            let video = SubPatchSplit::for_video(patch);
            let (image_expected, video_expected) = match patch {
                1..SHORT_RUN => (SubPatchSplit::Rows, SubPatchSplit::Whole),
                SHORT_RUN..WHOLE_RUN => (SubPatchSplit::Short, SubPatchSplit::Short),
                _ => (SubPatchSplit::Whole, SubPatchSplit::Whole),
            };
            assert_eq!(
                (image, video),
                (image_expected, video_expected),
                "patch {patch}"
            );
            let before = split_counts();
            let _ = three_layouts(patch);
            let after = split_counts();
            // The vector kernels run only where AVX2 is left to the runtime test
            // (`kernel_or_plain!`); a build with AVX2 on everywhere runs the plain form, with no
            // eight-pixel step.
            let kernels = cfg!(all(target_arch = "x86_64", not(target_feature = "avx2")))
                && RgbSplitter::detect().is_vector();
            let fused_wire = kernels && matches!(patch, 14 | 16);
            let wire_splits = if fused_wire { 0 } else { 8 };
            let calls = |split| match split {
                SubPatchSplit::Rows => 0,
                _ => 8 * 2 + wire_splits + 8 * 2,
            };
            let (short, whole) = match image {
                SubPatchSplit::Short => (calls(image), 0),
                SubPatchSplit::Whole => (0, calls(image)),
                SubPatchSplit::Rows => (0, 8 * 2),
            };
            assert_eq!(
                (after.short - before.short, after.whole - before.whole),
                (short, whole),
                "patch {patch}: calls of each split"
            );
            let steps = if kernels && image == SubPatchSplit::Short {
                if patch == 14 {
                    // Only the final row of each frame's bottom-right sub-patch has fewer than 48
                    // bytes left and takes two 8-pixel steps (image bytes 2, video 2 = 4; bf16
                    // wire takes the fused band writer).
                    4 * 2
                } else {
                    short * patch * if patch > SHORT_RUN { 2 } else { 1 }
                }
            } else {
                0
            };
            assert_eq!(
                after.eight_steps - before.eight_steps,
                steps,
                "patch {patch}: in-place eight-pixel steps"
            );
            if kernels {
                let entries = match image {
                    SubPatchSplit::Rows => (8 * 2 + 8) * patch,
                    _ => 0,
                };
                assert_eq!(
                    after.one_run_entries - before.one_run_entries,
                    entries,
                    "patch {patch}: entries of the split of one run"
                );
            }
        }
    }

    #[test]
    fn patch14_temporal2_bf16_twin_wire_matches_reference_across_dirty_buffers_and_boundaries() {
        for (patch, temporal) in [(13, 2), (14, 1), (14, 2), (14, 3), (15, 2), (16, 2)] {
            let processor = QwenVLProcessorBase::new(QwenVLConfig {
                patch_size: patch,
                merge_size: 2,
                temporal_patch_size: temporal,
                min_pixels: 1,
                mean: [0.481_454_66, 0.457_827_5, 0.408_210_73],
                std: [0.268_629_54, 0.261_302_58, 0.275_777_11],
                ..create_test_config()
            });
            let (grid_h, grid_w) = (2, 4);
            let (width, height) = (grid_w * patch, grid_h * patch);
            let image = hashed(width, height);
            let expected_floats = processor.preprocess(&[&image]).unwrap();
            for dtype in [
                EncoderDtype::BFloat16,
                EncoderDtype::Float16,
                EncoderDtype::Float32,
            ] {
                let want = if dtype == EncoderDtype::Float16 {
                    let oracle = f16_oracle(&expected_floats.encoder_input);
                    assert!(
                        expected_floats.encoder_input.write_as(dtype) == oracle,
                        "patch={patch} temporal={temporal}: {dtype} two-pass write_as differs"
                    );
                    oracle
                } else {
                    expected_floats.encoder_input.write_as(dtype)
                };
                let got = processor
                    .preprocess_wire(&[&image], dtype)
                    .unwrap()
                    .unwrap()
                    .encoder_input
                    .into_bytes_as(dtype)
                    .unwrap();
                assert_eq!(
                    got, want,
                    "patch={patch} temporal={temporal} dtype={dtype:?}"
                );
                let writer = WireWriter::new(&processor.transforms.norm, dtype).unwrap();
                let mut dirty = vec![0xA5u8; want.len()];
                processor
                    .patchify_image_rgb_wire_with(&image, grid_h, grid_w, &mut dirty, &writer)
                    .unwrap();
                assert_eq!(
                    dirty, want,
                    "dirty buffer patch={patch} temporal={temporal} dtype={dtype:?}"
                );
            }
            assert!(processor
                .preprocess_wire(&[&image], EncoderDtype::Uint8)
                .is_none());
        }
        let p14 = QwenVLProcessorBase::new(QwenVLConfig {
            patch_size: 14,
            merge_size: 2,
            temporal_patch_size: 2,
            ..create_test_config()
        });
        let imgs = [hashed(1, 1), hashed(1, 45), hashed(45, 1), hashed(29, 43)];
        let refs: Vec<&DynamicImage> = imgs.iter().collect();
        let two_pass = p14
            .preprocess(&refs)
            .unwrap()
            .encoder_input
            .write_as(EncoderDtype::BFloat16);
        let one_pass = p14
            .preprocess_wire(&refs, EncoderDtype::BFloat16)
            .unwrap()
            .unwrap()
            .encoder_input
            .into_bytes_as(EncoderDtype::BFloat16)
            .unwrap();
        assert_eq!(one_pass, two_pass, "mixed strip batch");
        for (w, h) in [(0u32, 0u32), (0, 28), (28, 0)] {
            let empty = DynamicImage::new_rgb8(w, h);
            assert!(p14.preprocess(&[&empty]).is_err());
            assert!(p14
                .preprocess_wire(&[&empty], EncoderDtype::BFloat16)
                .unwrap()
                .is_err());
        }
    }

    #[test]
    fn patch14_temporal2_bf16_twin_wire_respects_size_bound() {
        use crate::pixel_convert::{patch_grid_probe, twin14_probe};

        let p14 = QwenVLProcessorBase::new(QwenVLConfig {
            patch_size: 14,
            merge_size: 2,
            temporal_patch_size: 2,
            min_pixels: 1,
            max_pixels: 16_777_216,
            mean: [0.481_454_66, 0.457_827_5, 0.408_210_73],
            std: [0.268_629_54, 0.261_302_58, 0.275_777_11],
            ..create_test_config()
        });
        let writer = WireWriter::new(&p14.transforms.norm, EncoderDtype::BFloat16).unwrap();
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

        for (w, h, expect_twin) in [
            (1344usize, 1036usize, has_twin),
            (1568usize, 896usize, false),
        ] {
            let image = hashed(w, h);
            let (grid_h, grid_w) = (h / 14, w / 14);
            let len = w * h * 12;
            assert_eq!(
                len <= WireWriter::BF16_AFFINE_TWIN_MAX_WIRE_BYTES,
                w == 1344,
                "{w}x{h} wire={len}"
            );
            let want = p14
                .preprocess(&[&image])
                .unwrap()
                .encoder_input
                .write_as(EncoderDtype::BFloat16);
            assert_eq!(want.len(), len);
            let (calls, band_calls_delta, dirty) = on_caller(|| {
                let before = twin14_probe::count();
                let before_band = patch_grid_probe::count();
                let mut dirty = vec![0xA5u8; len];
                p14.patchify_image_rgb_wire_with(&image, grid_h, grid_w, &mut dirty, &writer)
                    .unwrap();
                (
                    twin14_probe::count() - before,
                    patch_grid_probe::count() - before_band,
                    dirty,
                )
            });
            let expected_calls = if expect_twin { grid_h * grid_w * 3 } else { 0 };
            assert_eq!(
                calls, expected_calls,
                "road mismatch for {w}x{h} (wire={len})"
            );
            let expect_band = usize::from(
                cfg!(all(target_arch = "x86_64", not(target_feature = "avx2"))) && has_twin,
            );
            assert_eq!(
                band_calls_delta, expect_band,
                "band writer call count mismatch for {w}x{h} (wire={len})"
            );
            assert_eq!(dirty, want, "bytes mismatch for {w}x{h}");
        }
    }

    #[test]
    fn bf16_qwen_band_writer_dispatches_for_patch_14_and_16_and_falls_back_otherwise() {
        use crate::pixel_convert::patch_grid_probe;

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

        let make_proc =
            |patch_size: usize, temporal_patch_size: usize, mean: [f64; 3], std: [f64; 3]| {
                QwenVLProcessorBase::new(QwenVLConfig {
                    patch_size,
                    merge_size: 2,
                    temporal_patch_size,
                    min_pixels: 1,
                    max_pixels: 16_777_216,
                    mean,
                    std,
                    ..create_test_config()
                })
            };
        let clip_mean = [0.481_454_66, 0.457_827_5, 0.408_210_73];
        let clip_std = [0.268_629_54, 0.261_302_58, 0.275_777_11];
        let three_op_mean = [0.025; 3];
        let three_op_std = [0.885; 3];

        for (label, patch, temporal, mean, std, dtype, expect_hit) in [
            (
                "patch14_t2_bf16",
                14usize,
                2usize,
                clip_mean,
                clip_std,
                EncoderDtype::BFloat16,
                can_dispatch,
            ),
            (
                "patch16_t2_bf16",
                16,
                2,
                clip_mean,
                clip_std,
                EncoderDtype::BFloat16,
                can_dispatch,
            ),
            (
                "patch14_t1_fallback",
                14,
                1,
                clip_mean,
                clip_std,
                EncoderDtype::BFloat16,
                false,
            ),
            (
                "patch14_t3_fallback",
                14,
                3,
                clip_mean,
                clip_std,
                EncoderDtype::BFloat16,
                false,
            ),
            (
                "patch12_t2_fallback",
                12,
                2,
                clip_mean,
                clip_std,
                EncoderDtype::BFloat16,
                false,
            ),
            (
                "three_op_norm_fallback",
                14,
                2,
                three_op_mean,
                three_op_std,
                EncoderDtype::BFloat16,
                false,
            ),
            (
                "patch16_f32_fallback",
                16,
                2,
                clip_mean,
                clip_std,
                EncoderDtype::Float32,
                false,
            ),
            (
                "patch16_f16_fallback",
                16,
                2,
                clip_mean,
                clip_std,
                EncoderDtype::Float16,
                false,
            ),
        ] {
            let proc = make_proc(patch, temporal, mean, std);
            let (w, h) = (patch * 4, patch * 2);
            let img = hashed(w, h);
            let want = proc
                .preprocess(&[&img])
                .unwrap()
                .encoder_input
                .write_as(dtype);
            let (calls, got) = on_caller(|| {
                let before = patch_grid_probe::count();
                let res = proc.preprocess_wire(&[&img], dtype);
                assert!(res.is_some(), "{label}: preprocess_wire returned None");
                let inputs = res.unwrap().unwrap();
                assert!(
                    matches!(inputs.encoder_input, EncoderInput::Wire { .. }),
                    "{label}: expected EncoderInput::Wire"
                );
                let out = inputs.encoder_input.into_bytes_as(dtype).unwrap();
                (patch_grid_probe::count() - before, out)
            });
            assert_eq!(got, want, "{label}: wire bytes mismatch");
            assert_eq!(
                calls,
                usize::from(expect_hit),
                "{label}: expected band writer calls={}, got {calls}",
                usize::from(expect_hit)
            );
        }

        let u8_proc = make_proc(16, 2, clip_mean, clip_std);
        let u8_img = hashed(64, 32);
        let (u8_calls, u8_wire) = on_caller(|| {
            let before = patch_grid_probe::count();
            let res = u8_proc.preprocess_wire(&[&u8_img], EncoderDtype::Uint8);
            (patch_grid_probe::count() - before, res)
        });
        assert!(u8_wire.is_none(), "Uint8 preprocess_wire must return None");
        assert_eq!(u8_calls, 0, "Uint8 must not enter band writer");

        // 224x224 aligns with both 2*14 and 2*16 and produces a 602,112 B wire above SMALLEST.
        static DIRTY_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        buffer_pool::with_pool(&DIRTY_POOL, || {
            for patch in [14usize, 16usize] {
                let proc = make_proc(patch, 2, clip_mean, clip_std);
                let img = hashed(224, 224);
                let want = proc
                    .preprocess(&[&img])
                    .unwrap()
                    .encoder_input
                    .write_as(EncoderDtype::BFloat16);
                assert!(
                    want.len() >= buffer_pool::SMALLEST,
                    "patch={patch}: wire length {} must meet SMALLEST",
                    want.len()
                );
                let mut seeded = buffer_pool::take(want.len());
                seeded.fill(0xA5);
                let seeded_ptr = seeded.as_ptr();
                buffer_pool::recycle(seeded);
                let got = proc
                    .preprocess_wire(&[&img], EncoderDtype::BFloat16)
                    .unwrap()
                    .unwrap()
                    .encoder_input
                    .into_bytes_as(EncoderDtype::BFloat16)
                    .unwrap();
                assert_eq!(
                    got.as_ptr(),
                    seeded_ptr,
                    "patch={patch}: preprocess_wire must reuse the seeded dirty pool buffer"
                );
                assert_eq!(
                    got, want,
                    "patch={patch}: dirty pooled wire buffer must be overwritten whole"
                );
            }
        });
    }

    #[test]
    fn patch14_temporal2_bf16_twin_wire_bound_to_block_and_per_image_batch() {
        use crate::{
            pixel_convert::twin14_probe,
            vision::{processors::Qwen2VLProcessor, PreProcessorConfig},
        };

        const TWIN_MAX_WIRE_BYTES: usize = 16 << 20;
        const MAX_ASPECT_RATIO: usize = 200;
        const CHANNELS_PER_BLOCK: usize = 2 * 2 * 3;
        assert_eq!(
            WireWriter::BF16_AFFINE_TWIN_MAX_WIRE_BYTES,
            TWIN_MAX_WIRE_BYTES
        );

        let configs = [
            (
                "qwen_vl_affine",
                true,
                r#"{"processor_class":"Qwen2VLProcessor","image_processor_type":"Qwen2VLImageProcessor","patch_size":14,"merge_size":2,"temporal_patch_size":2,"min_pixels":3136,"max_pixels":12845056,"image_mean":[0.48145466,0.4578275,0.40821073],"image_std":[0.26862954,0.26130258,0.27577711]}"#,
            ),
            (
                "qwen_vl_three_op",
                false,
                r#"{"processor_class":"Qwen2VLProcessor","image_processor_type":"Qwen2VLImageProcessor","patch_size":14,"merge_size":2,"temporal_patch_size":2,"min_pixels":3136,"max_pixels":12845056,"image_mean":[0.025,0.025,0.025],"image_std":[0.885,0.885,0.885]}"#,
            ),
        ];

        let factor = 14usize * 2;
        let block_bytes = factor * factor * 3 * 2 * EncoderDtype::BFloat16.element_size();
        assert_eq!(block_bytes, 9_408);
        let max_blocks = TWIN_MAX_WIRE_BYTES / block_bytes;
        let nearest_capped = |start: usize, step: isize| -> (usize, usize, usize) {
            let mut n = start;
            loop {
                let mut bw = (n as f64).sqrt() as usize;
                while bw >= 1 {
                    if n.is_multiple_of(bw) {
                        let bh = n / bw;
                        if bh <= bw * MAX_ASPECT_RATIO {
                            return (n, bw * factor, bh * factor);
                        }
                        break;
                    }
                    bw -= 1;
                }
                n = n.checked_add_signed(step).unwrap();
            }
        };
        let (under_blocks, under_w, under_h) = nearest_capped(max_blocks, -1);
        let (over_blocks, over_w, over_h) = nearest_capped(max_blocks + 1, 1);
        assert_eq!((under_blocks, under_w, under_h), (1_782, 924, 1_512));
        assert_eq!((over_blocks, over_w, over_h), (1_784, 224, 6_244));

        let under_img = hashed(under_w, under_h);
        let over_img = hashed(over_w, over_h);
        let half_side = 32 * factor;
        let half_bytes = 32 * 32 * block_bytes;
        assert!(half_bytes <= TWIN_MAX_WIRE_BYTES);
        assert!(2 * half_bytes > TWIN_MAX_WIRE_BYTES);
        let half_a = crate::test_support::lcg_rgb_image(half_side as u32, half_side as u32, 61);
        let half_b = crate::test_support::lcg_rgb_image(half_side as u32, half_side as u32, 67);
        let small_a = hashed(2 * factor, 2 * factor);
        let small_b = hashed(3 * factor, 2 * factor);

        for (name, expect_affine, json) in configs {
            let cfg = PreProcessorConfig::from_json(json).unwrap();
            let proc = Qwen2VLProcessor::from_preprocessor_config(&cfg);
            let writer = WireWriter::new(&proc.transforms.norm, EncoderDtype::BFloat16).unwrap();
            let has_twin = writer.has_bf16_affine_twin();
            if !expect_affine {
                assert!(!has_twin, "{name}: ThreeOp norm must stay off affine twin");
            }
            assert_eq!(
                writer.uses_bf16_affine_twin(14, 2, TWIN_MAX_WIRE_BYTES),
                has_twin,
                "{name}"
            );
            assert!(
                !writer.uses_bf16_affine_twin(14, 2, TWIN_MAX_WIRE_BYTES + 1),
                "{name}"
            );
            assert!(
                proc.smart_resize(max_blocks * factor, factor).is_err(),
                "{name}: 1,783x1 aspect must exceed 200:1"
            );

            for (kind, img, expect_bytes, expect_twin) in [
                (
                    "largest <= 16 MiB",
                    &under_img,
                    under_blocks * block_bytes,
                    usize::from(has_twin) * under_blocks * CHANNELS_PER_BLOCK,
                ),
                ("smallest > 16 MiB", &over_img, over_blocks * block_bytes, 0),
            ] {
                let want = proc
                    .preprocess(&[img])
                    .unwrap()
                    .encoder_input
                    .write_as(EncoderDtype::BFloat16);
                assert_eq!(want.len(), expect_bytes, "{name} {kind}");
                let (calls, got) = on_caller(|| {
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
                assert_eq!(calls, expect_twin, "{name} {kind}: road mismatch");
                assert_eq!(got, want, "{name} {kind}: bytes mismatch");
            }

            let want_all_under = proc
                .preprocess(&[&half_a, &half_b])
                .unwrap()
                .encoder_input
                .write_as(EncoderDtype::BFloat16);
            assert_eq!(want_all_under.len(), 2 * half_bytes, "{name}");
            let (calls_all_under, got_all_under) = on_caller(|| {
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
                "{name}: batch of under-bound pictures must dispatch per picture, not by batch total"
            );
            assert_eq!(got_all_under, want_all_under, "{name} batch all-under");

            let got_pool = proc
                .preprocess_wire(&[&half_a, &half_b], EncoderDtype::BFloat16)
                .unwrap()
                .unwrap()
                .encoder_input
                .write_as(EncoderDtype::BFloat16);
            assert_eq!(got_pool, want_all_under, "{name} pool batch all-under");

            let mixed = [&small_a, &over_img, &small_b];
            let want_mixed = proc
                .preprocess(&mixed)
                .unwrap()
                .encoder_input
                .write_as(EncoderDtype::BFloat16);
            let (calls_mixed, got_mixed) = on_caller(|| {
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
                (2 * 2 + 3 * 2) * CHANNELS_PER_BLOCK * usize::from(has_twin),
                "{name}: mixed batch must take twin road only for the two under-bound pictures"
            );
            assert_eq!(got_mixed, want_mixed, "{name} mixed batch");
        }
    }

    #[test]
    fn default_write_run_twin_fills_every_copy_over_dirty_bytes() {
        struct CopyWriter;
        impl StripWriter for CopyWriter {
            fn element_size(&self) -> usize {
                2
            }
            fn write_run(&self, dst: &mut [u8], src: &[u8], channel: usize) {
                for (out, &v) in dst.as_chunks_mut::<2>().0.iter_mut().zip(src) {
                    *out = [v, channel as u8];
                }
            }
        }
        impl QwenRunWriter for CopyWriter {}

        let src = [10u8, 20, 30, 40];
        let mut first = [0xA5u8; 8];
        let mut copies = [0xA5u8; 16];
        CopyWriter.write_run_twin(&mut first, &mut copies, &src, 2);
        let want = [10, 2, 20, 2, 30, 2, 40, 2];
        assert_eq!(first, want);
        assert_eq!(&copies[..8], &want);
        assert_eq!(&copies[8..], &want);
    }

    #[test]
    fn qwen_f32_single_stream_fused_matches_reference_across_all_five_configs_and_pins_roads() {
        use image::{GrayAlphaImage, GrayImage, RgbaImage};

        use crate::{
            pixel_convert::patch_grid_probe,
            test_support::{assert_same_bytes, lcg_bytes, lcg_rgb_image},
            vision::{
                processors::{Qwen2VLProcessor, Qwen3OmniVisionProcessor, Qwen3VLProcessor},
                rgb_runs::split_counts,
                PreProcessorConfig,
            },
        };

        let can_dispatch = {
            #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
            {
                use crate::pixel_convert::avx2;

                avx2::detected()
            }
            #[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
            {
                false
            }
        };
        let expect_hit = usize::from(can_dispatch);

        let qwen2_vl = Qwen2VLProcessor::from_preprocessor_config(
            &PreProcessorConfig::from_json(
                r#"{"processor_class":"Qwen2VLProcessor","patch_size":14,"merge_size":2,"temporal_patch_size":2,"min_pixels":3136,"max_pixels":12845056,"image_mean":[0.48145466,0.4578275,0.40821073],"image_std":[0.26862954,0.26130258,0.27577711]}"#,
            )
            .unwrap(),
        );
        let qwen25_vl = Qwen2VLProcessor::from_preprocessor_config(
            &PreProcessorConfig::from_json(
                r#"{"processor_class":"Qwen2_5_VLProcessor","patch_size":14,"merge_size":2,"temporal_patch_size":2,"min_pixels":3136,"max_pixels":12845056,"image_mean":[0.48145466,0.4578275,0.40821073],"image_std":[0.26862954,0.26130258,0.27577711]}"#,
            )
            .unwrap(),
        );
        let qwen3_vl = Qwen3VLProcessor::from_preprocessor_config(
            &PreProcessorConfig::from_json(
                r#"{"processor_class":"Qwen3VLProcessor","patch_size":16,"merge_size":2,"temporal_patch_size":2,"min_pixels":4096,"max_pixels":16777216,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5]}"#,
            )
            .unwrap(),
        );
        let qwen3_vl_235b = Qwen3VLProcessor::from_preprocessor_config(
            &PreProcessorConfig::from_json(
                r#"{"processor_class":"Qwen3VLProcessor","patch_size":16,"merge_size":2,"temporal_patch_size":2,"min_pixels":65536,"max_pixels":16777216,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5]}"#,
            )
            .unwrap(),
        );
        let qwen3_omni = Qwen3OmniVisionProcessor::new();

        let five_configs: &[(&str, &dyn VisionPreProcessor, u32, u32)] = &[
            ("qwen_vl", &qwen2_vl, 56, 56),
            ("qwen_vl_b", &qwen25_vl, 84, 56),
            ("qwen3_vl", &qwen3_vl, 64, 64),
            ("qwen3_vl_b", &qwen3_vl_235b, 256, 256),
            ("qwen3_omni", &qwen3_omni, 96, 64),
        ];
        for &(name, proc, w, h) in five_configs {
            for (kind, img) in [
                ("rgb8", lcg_rgb_image(w, h, w ^ 17)),
                (
                    "rgba8",
                    DynamicImage::ImageRgba8(
                        RgbaImage::from_raw(w, h, lcg_bytes((w * h * 4) as usize, w ^ 29)).unwrap(),
                    ),
                ),
                (
                    "luma8",
                    DynamicImage::ImageLuma8(
                        GrayImage::from_raw(w, h, lcg_bytes((w * h) as usize, w ^ 43)).unwrap(),
                    ),
                ),
                (
                    "lumaa8",
                    DynamicImage::ImageLumaA8(
                        GrayAlphaImage::from_raw(w, h, lcg_bytes((w * h * 2) as usize, w ^ 59))
                            .unwrap(),
                    ),
                ),
            ] {
                let want = proc
                    .preprocess(&[&img])
                    .unwrap()
                    .encoder_input
                    .write_as(EncoderDtype::Float32);
                let (all_c, twin_c, copy_c, splits, got) = on_caller(|| {
                    let (start_all, start_tw, start_cp, start_sp) = (
                        patch_grid_probe::f32_count(),
                        patch_grid_probe::f32_twin_count(),
                        patch_grid_probe::f32_copy_count(),
                        split_counts(),
                    );
                    let wire = proc
                        .preprocess_wire(&[&img], EncoderDtype::Float32)
                        .unwrap()
                        .unwrap();
                    let end_sp = split_counts();
                    (
                        patch_grid_probe::f32_count() - start_all,
                        patch_grid_probe::f32_twin_count() - start_tw,
                        patch_grid_probe::f32_copy_count() - start_cp,
                        (end_sp.short - start_sp.short, end_sp.whole - start_sp.whole),
                        wire.encoder_input.write_as(EncoderDtype::Float32),
                    )
                });
                assert_eq!(
                    (all_c, twin_c, copy_c),
                    (expect_hit, 0, expect_hit),
                    "{name}/{kind}: must take single-stream f32 road (no twin stores)"
                );
                if can_dispatch {
                    assert_eq!(splits, (0, 0), "{name}/{kind}: fused path must not split");
                }
                assert_same_bytes(&got, &want, &format!("{name}/{kind} f32 parity"));
            }

            let odd = lcg_rgb_image(113, 97, w + 7);
            let want_odd = proc
                .preprocess(&[&odd])
                .unwrap()
                .encoder_input
                .write_as(EncoderDtype::Float32);
            let (all_c, twin_c, copy_c, got_odd) = on_caller(|| {
                let (start_all, start_tw, start_cp) = (
                    patch_grid_probe::f32_count(),
                    patch_grid_probe::f32_twin_count(),
                    patch_grid_probe::f32_copy_count(),
                );
                let wire = proc
                    .preprocess_wire(&[&odd], EncoderDtype::Float32)
                    .unwrap()
                    .unwrap();
                (
                    patch_grid_probe::f32_count() - start_all,
                    patch_grid_probe::f32_twin_count() - start_tw,
                    patch_grid_probe::f32_copy_count() - start_cp,
                    wire.encoder_input.write_as(EncoderDtype::Float32),
                )
            });
            assert_eq!(
                (all_c, twin_c, copy_c),
                (expect_hit, 0, expect_hit),
                "{name}/odd"
            );
            assert_same_bytes(&got_odd, &want_odd, &format!("{name}/odd f32 parity"));
        }

        for &(label, proc, patch, big_w, big_h, expect_big_bytes) in &[
            (
                "patch14_clip",
                &*qwen2_vl,
                14usize,
                896usize,
                896usize,
                19_267_584usize,
            ),
            ("patch16_half", &*qwen3_vl, 16, 1024, 1024, 25_165_824),
        ] {
            let side = 4 * patch;
            let mut ramp = vec![0u8; side * side * 3];
            for px in 0..side * side {
                ramp[px * 3] = (px & 0xff) as u8;
                ramp[px * 3 + 1] = ((px.wrapping_mul(3) + 17) & 0xff) as u8;
                ramp[px * 3 + 2] = ((px.wrapping_mul(7) + 91) & 0xff) as u8;
            }
            let ramp_img = DynamicImage::ImageRgb8(
                RgbImage::from_raw(side as u32, side as u32, ramp).unwrap(),
            );
            let writer = WireWriter::new(&proc.transforms.norm, EncoderDtype::Float32).unwrap();
            let want_ramp = proc
                .preprocess(&[&ramp_img])
                .unwrap()
                .encoder_input
                .write_as(EncoderDtype::Float32);
            let mut dirty = vec![0xA5u8; want_ramp.len()];
            let (all_c, twin_c, copy_c) = on_caller(|| {
                let (start_all, start_tw, start_cp) = (
                    patch_grid_probe::f32_count(),
                    patch_grid_probe::f32_twin_count(),
                    patch_grid_probe::f32_copy_count(),
                );
                proc.patchify_image_rgb_wire_with(&ramp_img, 4, 4, &mut dirty, &writer)
                    .unwrap();
                (
                    patch_grid_probe::f32_count() - start_all,
                    patch_grid_probe::f32_twin_count() - start_tw,
                    patch_grid_probe::f32_copy_count() - start_cp,
                )
            });
            assert_eq!(
                (all_c, twin_c, copy_c),
                (expect_hit, 0, expect_hit),
                "{label}/ramp"
            );
            assert_same_bytes(
                &dirty,
                &want_ramp,
                &format!("{label}/ramp 768-level parity"),
            );

            let big_img = lcg_rgb_image(big_w as u32, big_h as u32, patch as u32 + 101);
            let want_big = proc
                .preprocess(&[&big_img])
                .unwrap()
                .encoder_input
                .write_as(EncoderDtype::Float32);
            assert_eq!(want_big.len(), expect_big_bytes, "{label}/big bytes");
            let (all_c, twin_c, copy_c, got_big_1t) = on_caller(|| {
                let (start_all, start_tw, start_cp) = (
                    patch_grid_probe::f32_count(),
                    patch_grid_probe::f32_twin_count(),
                    patch_grid_probe::f32_copy_count(),
                );
                let wire = proc
                    .preprocess_wire(&[&big_img], EncoderDtype::Float32)
                    .unwrap()
                    .unwrap();
                (
                    patch_grid_probe::f32_count() - start_all,
                    patch_grid_probe::f32_twin_count() - start_tw,
                    patch_grid_probe::f32_copy_count() - start_cp,
                    wire.encoder_input.write_as(EncoderDtype::Float32),
                )
            });
            assert_eq!(
                (all_c, twin_c, copy_c),
                (expect_hit, 0, expect_hit),
                "{label}/big 1t"
            );
            assert_same_bytes(&got_big_1t, &want_big, &format!("{label}/big 1t parity"));

            let got_big_pool = proc
                .preprocess_wire(&[&big_img], EncoderDtype::Float32)
                .unwrap()
                .unwrap()
                .encoder_input
                .write_as(EncoderDtype::Float32);
            assert_same_bytes(
                &got_big_pool,
                &want_big,
                &format!("{label}/big pool parity"),
            );
        }
    }

    #[test]
    fn qwen_f32_fused_declines_for_non_14_16_non_temporal2_table_only_and_without_avx2() {
        use crate::{
            pixel_convert::patch_grid_probe,
            test_support::{assert_same_bytes, lcg_rgb_image},
            vision::{processors::Qwen2VLProcessor, PreProcessorConfig},
        };

        for (label, json, w, h) in [
            (
                "patch12",
                r#"{"patch_size":12,"merge_size":2,"temporal_patch_size":2,"min_pixels":576,"max_pixels":1048576}"#,
                48u32,
                48u32,
            ),
            (
                "patch18",
                r#"{"patch_size":18,"merge_size":2,"temporal_patch_size":2,"min_pixels":1296,"max_pixels":1048576}"#,
                72,
                72,
            ),
            (
                "temporal1",
                r#"{"patch_size":14,"merge_size":2,"temporal_patch_size":1,"min_pixels":784,"max_pixels":1048576}"#,
                56,
                56,
            ),
            (
                "temporal3",
                r#"{"patch_size":14,"merge_size":2,"temporal_patch_size":3,"min_pixels":784,"max_pixels":1048576}"#,
                56,
                56,
            ),
        ] {
            let cfg = PreProcessorConfig::from_json(json).unwrap();
            let proc = Qwen2VLProcessor::from_preprocessor_config(&cfg);
            let img = lcg_rgb_image(w, h, w + 3);
            let want = proc
                .preprocess(&[&img])
                .unwrap()
                .encoder_input
                .write_as(EncoderDtype::Float32);
            let (calls, got) = on_caller(|| {
                let start = patch_grid_probe::f32_count();
                let wire = proc
                    .preprocess_wire(&[&img], EncoderDtype::Float32)
                    .unwrap()
                    .unwrap();
                (
                    patch_grid_probe::f32_count() - start,
                    wire.encoder_input.write_as(EncoderDtype::Float32),
                )
            });
            assert_eq!(calls, 0, "{label} must decline fused f32 path");
            assert_same_bytes(&got, &want, &format!("{label} decline parity"));
        }

        let proc14 = Qwen2VLProcessor::from_preprocessor_config(
            &PreProcessorConfig::from_json(
                r#"{"patch_size":14,"merge_size":2,"temporal_patch_size":2,"min_pixels":3136,"max_pixels":12845056}"#,
            )
            .unwrap(),
        );
        let img56 = lcg_rgb_image(56, 56, 73);
        let want56 = proc14
            .preprocess(&[&img56])
            .unwrap()
            .encoder_input
            .write_as(EncoderDtype::Float32);

        // Quadratic non-affine table so formula execution fails both counter and byte parity.
        let non_affine_table: [[f32; 256]; 3] = std::array::from_fn(|ch| {
            std::array::from_fn(|v| ((v * v) as f32 + ch as f32 * 16.0) / 65025.0)
        });
        let table_writer = WireWriter::of_table(&non_affine_table, EncoderDtype::Float32).unwrap();
        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        {
            use crate::pixel_convert::F32Formula;

            let non_affine_bits = non_affine_table.map(|c| c.map(f32::to_bits));
            assert!(
                F32Formula::reproducing(&proc14.transforms.norm, &non_affine_bits).is_none(),
                "non-affine table must be refused by F32Formula::reproducing"
            );
            assert!(
                table_writer.f32_formula().is_none(),
                "table-only writer must carry no formula"
            );
        }
        let raw56 = img56.as_rgb8().unwrap().as_raw();
        let mut want_non_affine = Vec::with_capacity(want56.len());
        for blk in 0..4usize {
            let (by, bx) = ((blk / 2) * 28, (blk % 2) * 28);
            for mh in 0..2usize {
                for mw in 0..2usize {
                    for ch in 0..3usize {
                        for _t in 0..2usize {
                            for dy in 0..14usize {
                                for dx in 0..14usize {
                                    let px = (by + mh * 14 + dy) * 56 + (bx + mw * 14 + dx);
                                    let val = non_affine_table[ch][usize::from(raw56[px * 3 + ch])];
                                    want_non_affine.extend_from_slice(&val.to_le_bytes());
                                }
                            }
                        }
                    }
                }
            }
        }
        let mut got_tbl = vec![0xA5u8; want_non_affine.len()];
        let tbl_calls = on_caller(|| {
            let start = patch_grid_probe::f32_count();
            proc14
                .patchify_image_rgb_wire_with(&img56, 4, 4, &mut got_tbl, &table_writer)
                .unwrap();
            patch_grid_probe::f32_count() - start
        });
        assert_eq!(
            tbl_calls, 0,
            "non-reproducing table writer must decline fused f32 path"
        );
        assert_same_bytes(&got_tbl, &want_non_affine, "non-affine table f32 parity");

        // Zero std: scalar and AVX2 both yield +/-inf so `reproducing` accepts, while
        // `WireWriter::f32_formula` must refuse via `F32Formula::finite_nonzero`.
        let proc_zero_std = Qwen2VLProcessor::from_preprocessor_config(
            &PreProcessorConfig::from_json(
                r#"{"patch_size":14,"merge_size":2,"temporal_patch_size":2,"min_pixels":3136,"max_pixels":12845056,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.0]}"#,
            )
            .unwrap(),
        );
        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        {
            use crate::pixel_convert::{avx2, F32Formula};

            let zero_bits = proc_zero_std
                .transforms
                .norm
                .table_f32()
                .map(|c| c.map(f32::to_bits));
            let writer_zero =
                WireWriter::new(&proc_zero_std.transforms.norm, EncoderDtype::Float32).unwrap();
            assert_eq!(
                F32Formula::reproducing(&proc_zero_std.transforms.norm, &zero_bits).is_some(),
                avx2::detected(),
                "zero-std norm reaches reproducing on AVX2 hosts"
            );
            assert!(
                writer_zero.f32_formula().is_none(),
                "finite_nonzero must refuse zero divisor after reproducing accepts"
            );
        }
        let want_zero = proc_zero_std
            .preprocess(&[&img56])
            .unwrap()
            .encoder_input
            .write_as(EncoderDtype::Float32);
        let (zero_calls, got_zero) = on_caller(|| {
            let start = patch_grid_probe::f32_count();
            let wire = proc_zero_std
                .preprocess_wire(&[&img56], EncoderDtype::Float32)
                .unwrap()
                .unwrap();
            (
                patch_grid_probe::f32_count() - start,
                wire.encoder_input.write_as(EncoderDtype::Float32),
            )
        });
        assert_eq!(zero_calls, 0, "zero-std norm must decline fused f32 path");
        assert_same_bytes(&got_zero, &want_zero, "zero-std f32 parity");

        // Doubly-faulty input (wrong image size AND wrong output len) must keep InvalidShape first.
        let writer = WireWriter::new(&proc14.transforms.norm, EncoderDtype::Float32).unwrap();
        let mut bad_out = vec![0u8; 16];
        let err = proc14
            .patchify_image_rgb_wire_with(&img56, 2, 2, &mut bad_out, &writer)
            .unwrap_err();
        assert!(
            matches!(err, TransformError::InvalidShape { .. }),
            "expected InvalidShape before output len check, got {err:?}"
        );

        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        {
            use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

            use crate::pixel_convert::avx2;

            assert_eq!(
                writer.f32_formula().is_some(),
                avx2::detected(),
                "pre-built writer holds f32 formula whenever AVX2 is detected"
            );

            let block_bytes = want56.len() / 4;
            let mut partial = vec![0xA5u8; want56.len()];
            if avx2::detected() {
                let wrote_partial =
                    dispatch_fused_patch_grid(&mut partial, 4, block_bytes, |block_start, band| {
                        if block_start == 0 {
                            band[..block_bytes].fill(0x5A);
                            false
                        } else {
                            band.fill(0x5A);
                            true
                        }
                    });
                assert!(
                    !wrote_partial,
                    "partial-write band decline must return false"
                );
                assert!(partial[..block_bytes].iter().all(|&b| b == 0x5A));
                assert!(partial[block_bytes..].iter().all(|&b| b == 0xA5));

                let bands_seen = AtomicUsize::new(0);
                let declined = AtomicUsize::new(0);
                let mut two_band_buf = vec![0xA5u8; 4 * 64];
                let wrote_multi = dispatch_fused_patch_grid_with_threads(
                    &mut two_band_buf,
                    4,
                    64,
                    2,
                    |block_start, band| {
                        bands_seen.fetch_add(1, Ordering::Relaxed);
                        if block_start == 0 {
                            band.fill(0x5A);
                            true
                        } else {
                            declined.fetch_add(1, Ordering::Relaxed);
                            false
                        }
                    },
                );
                assert_eq!(
                    bands_seen.load(Ordering::Relaxed),
                    2,
                    "two-band dispatch must invoke both band callbacks"
                );
                assert_eq!(
                    declined.load(Ordering::Relaxed),
                    1,
                    "declining band callback must run"
                );
                assert!(
                    !wrote_multi,
                    "two-band dispatch must return false when any band declines"
                );
                assert!(
                    two_band_buf[..128].iter().all(|&b| b == 0x5A),
                    "writing band must hold its written bytes"
                );
                assert!(
                    two_band_buf[128..].iter().all(|&b| b == 0xA5),
                    "declining band must leave its bytes untouched"
                );

                let single_bands_seen = AtomicUsize::new(0);
                let mut one_band_buf = vec![0xA5u8; 4 * 64];
                let wrote_single = dispatch_fused_patch_grid_with_threads(
                    &mut one_band_buf,
                    4,
                    64,
                    1,
                    |block_start, band| {
                        single_bands_seen.fetch_add(1, Ordering::Relaxed);
                        assert_eq!(block_start, 0, "single-band dispatch starts at block 0");
                        band.fill(0x3C);
                        true
                    },
                );
                assert_eq!(
                    single_bands_seen.load(Ordering::Relaxed),
                    1,
                    "single-band dispatch must invoke one callback"
                );
                assert!(
                    wrote_single,
                    "single-band dispatch must return true when its band writes"
                );
                assert!(
                    one_band_buf.iter().all(|&b| b == 0x3C),
                    "single-band dispatch must write every byte"
                );
            }

            patch_grid_probe::without_avx2(|| {
                let called = AtomicBool::new(false);
                let mut probe_buf = vec![0xA5u8; 64];
                assert!(
                    !dispatch_fused_patch_grid(&mut probe_buf, 4, 16, |_, _| {
                        called.store(true, Ordering::Relaxed);
                        true
                    }),
                    "dispatch_fused_patch_grid must return false without AVX2"
                );
                assert!(
                    !called.load(Ordering::Relaxed),
                    "dispatch_fused_patch_grid must decline before invoking write_band"
                );

                // Pre-built writer keeps `Some(formula)`, reaching `dispatch_fused_patch_grid`
                // and verifying fallback rewrites every byte of the partly-written dirty buffer.
                let direct_calls = on_caller(|| {
                    let start = patch_grid_probe::f32_count();
                    proc14
                        .patchify_image_rgb_wire_with(&img56, 4, 4, &mut partial, &writer)
                        .unwrap();
                    patch_grid_probe::f32_count() - start
                });
                assert_eq!(
                    direct_calls, 0,
                    "pre-built writer must decline without AVX2"
                );
                assert_same_bytes(
                    &partial,
                    &want56,
                    "fallback must rewrite every byte of a partly-written buffer",
                );

                let (calls, got) = on_caller(|| {
                    let start = patch_grid_probe::f32_count();
                    let wire = proc14
                        .preprocess_wire(&[&img56], EncoderDtype::Float32)
                        .unwrap()
                        .unwrap();
                    (
                        patch_grid_probe::f32_count() - start,
                        wire.encoder_input.write_as(EncoderDtype::Float32),
                    )
                });
                assert_eq!(calls, 0, "without AVX2 must decline before dispatching");
                assert_same_bytes(&got, &want56, "without_avx2 f32 parity");
            });
        }
    }
}
