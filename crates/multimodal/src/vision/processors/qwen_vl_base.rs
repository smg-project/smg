//! Shared base implementation for Qwen VL family image processors.
//!
//! This module provides a generic processor that handles the common logic
//! for Qwen2-VL, Qwen2.5-VL, and Qwen3-VL models. The specific variants
//! differ only in their default parameters (patch_size, normalization values).
//!
//! # Processing Pipeline
//!
//! 1. Validate aspect ratio (must be < 200:1)
//! 2. Smart resize to fit within min/max pixel bounds (bicubic, with the
//!    torchvision `uint8` kernel of the reference processors)
//! 3. Align dimensions to (patch_size * merge_size) boundary
//! 4. Convert to tensor and normalize
//! 5. Reshape into patches for the vision encoder
//!
//! # Token Calculation
//!
//! ```text
//! grid_t = 1  (for images, temporal dimension is 1)
//! grid_h = resized_height / patch_size
//! grid_w = resized_width / patch_size
//! num_tokens = (grid_t * grid_h * grid_w) / merge_size²
//! ```

use std::{borrow::Cow, collections::TryReserveError};

use image::{imageops::FilterType, DynamicImage, GenericImageView};
use ndarray::Array2;
#[cfg(test)]
use ndarray::Array3;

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
            rgb_bytes, round_half_to_even, ClipBicubic, TransformError, TENSOR_PIXEL_BYTES,
        },
    },
};

/// Configuration for a Qwen VL processor variant.
#[derive(Debug, Clone)]
pub(crate) struct QwenVLConfig {
    /// Vision encoder patch size
    pub patch_size: usize,
    /// Merge size for token reduction
    pub merge_size: usize,
    /// Minimum total pixels allowed
    pub min_pixels: usize,
    /// Maximum total pixels allowed
    pub max_pixels: usize,
    /// Minimum video pixels, interpreted according to `video_resize_mode`.
    pub video_min_pixels: usize,
    /// Maximum video pixels, interpreted according to `video_resize_mode`.
    pub video_max_pixels: usize,
    /// Whether the video budget applies per frame or to the sampled volume.
    pub video_resize_mode: QwenVideoResizeMode,
    /// Temporal patch size for video
    pub temporal_patch_size: usize,
    /// Normalization mean values
    pub mean: [f64; 3],
    /// Normalization std values
    pub std: [f64; 3],
    /// Model name for identification
    pub model_name: &'static str,
}

impl QwenVLConfig {
    /// Consecutive elements of one channel within a patch row
    /// (`[C, temporal, patch_h, patch_w]`): temporal × patch_h × patch_w.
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

/// What a clip's `video_second_per_grid`, the time one temporal patch spans
/// in the position ids, divides the temporal patch size by.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum QwenVideoTiming {
    /// The rate the clip was sampled at, which the Qwen2-VL line's
    /// processors read from the video metadata.
    SampledRate,
    /// A rate the processor fixes on its own, whatever the clip was sampled
    /// at: the Qwen3-Omni processor divides by its `fps` argument, 1.0
    /// unless a caller passes one.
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
    /// `image` resized to the target, or `None` where it has the target's
    /// size. BICUBIC, the family's default, runs the torchvision `uint8`
    /// kernel its reference processors run, on x86-64 into a buffer of the
    /// crate's pool that the caller offers back once it has laid the patches
    /// out ([`buffer_pool::recycle_image`]); elsewhere the torch rows allocate
    /// their own and the pool turns them away. Another filter keeps the SIMD
    /// resize.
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
    /// The kernels the frames of a clip share: built once for `frames` frames
    /// of `width` x `height`, the first frame's size, where the family's
    /// BICUBIC resizes them. A clip of one frame shares none.
    fn shared_resize(&self, frames: usize, width: u32, height: u32) -> Option<ClipBicubic> {
        if self.do_resize && self.filter == FilterType::CatmullRom {
            let target = (self.target_width, self.target_height);
            ClipBicubic::torch_aa(frames, (width, height), target)
        } else {
            None
        }
    }
}

/// The per-channel normalization the patch bytes carry, in the reference
/// processors' order and arithmetic: rescale (`x * rescale_factor`) then
/// normalize (`(x - mean) / std`), each step only when its flag is on. With
/// both on they fuse the two: the mean and std are scaled into byte units
/// (`mean * (1 / rescale_factor)`, in `f32`) and every byte takes one
/// subtraction and one division, which rounds differently from scaling the
/// byte first. Both off leaves the raw 0..255 values, what an engine that
/// normalizes on device takes.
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

/// The planar scratch of one sub-patch on the stack: three channel planes of
/// a patch of up to 32 pixels a side (3 KiB).
const PLANES_SCRATCH: usize = 3 * 32 * 32;

/// How a band layout splits the rows of a sub-patch into its three channel
/// planes, chosen once a call from the patch side: the run each row is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SubPatchSplit {
    /// A splitter call a row: a run under eight pixels has no vector step to
    /// gain from one call, so the image layouts keep a call a row for it.
    Rows,
    /// One call for all the rows, each row split in place
    /// ([`rgb_runs::RgbSplitter::split_rows_short`]): runs of eight to
    /// fifteen pixels.
    Short,
    /// One call for all the rows ([`rgb_runs::RgbSplitter::split_rows`]).
    Whole,
}

impl SubPatchSplit {
    /// The split of the image layouts for `patch_size`.
    fn for_image(patch_size: usize) -> Self {
        match patch_size {
            0..rgb_runs::SHORT_RUN => Self::Rows,
            rgb_runs::SHORT_RUN..rgb_runs::WHOLE_RUN => Self::Short,
            _ => Self::Whole,
        }
    }

    /// The split of the video layout for `patch_size`, which takes one call
    /// for a sub-patch's rows at every side.
    fn for_video(patch_size: usize) -> Self {
        if (rgb_runs::SHORT_RUN..rgb_runs::WHOLE_RUN).contains(&patch_size) {
            Self::Short
        } else {
            Self::Whole
        }
    }
}

/// One [`SubPatchSplit`], for a band layout compiled once for each: the
/// `patch_size` rows of the sub-patch whose first pixel is pixel `first` of
/// `raw` (interleaved RGB rows `width` pixels wide, so the rows lie `width`
/// pixels apart) into `planes`, red, green and blue, each
/// `patch_size * patch_size` bytes, row after row.
trait SplitSubPatch {
    fn split(
        splitter: rgb_runs::RgbSplitter,
        raw: &[u8],
        width: usize,
        first: usize,
        patch_size: usize,
        planes: [&mut [u8]; 3],
    );

    /// [`split`](Self::split) into each of `copies` planes laid back to back
    /// in each channel (the temporal copies of a still image).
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

/// [`SubPatchSplit::Rows`].
struct SplitByRows;
/// [`SubPatchSplit::Short`].
struct SplitShortRows;
/// [`SubPatchSplit::Whole`].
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

    /// Each row split once a copy before the next row, as the image patch
    /// bytes have always been written.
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

/// The source bytes from a sub-patch's first row to the end of its last.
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

/// `$body` with `$S` the [`SplitSubPatch`] that `$split` names: one match a
/// call, ahead of the bands, each arm a layout compiled for its split.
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

fn resize_rgb_frame_to_raw(
    frame: RgbFrameRef<'_>,
    target_width: u32,
    target_height: u32,
    filter: FilterType,
    shared: Option<&ClipBicubic>,
) -> Result<Vec<u8>, TransformError> {
    // A frame of the size the clip's kernels were built for runs over them.
    let (width, height) = (frame.width, frame.height);
    if let Some(resized) = shared.and_then(|pair| pair.resize(width, height, frame.data)) {
        return Ok(resized);
    }
    // BICUBIC (Qwen default) uses the torchvision `uint8` kernel the family's
    // reference processors run, same as the image path; other filters keep
    // the SIMD resizer.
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

fn prepare_video_rgb_frame<'a>(
    frame: RgbFrameRef<'a>,
    target_width: u32,
    target_height: u32,
    filter: FilterType,
    do_resize: bool,
    shared: Option<&ClipBicubic>,
) -> Result<VideoFrameRgb<'a>, TransformError> {
    if do_resize && (frame.width != target_width || frame.height != target_height) {
        Ok(VideoFrameRgb {
            width: target_width as usize,
            height: target_height as usize,
            data: Cow::Owned(resize_rgb_frame_to_raw(
                frame,
                target_width,
                target_height,
                filter,
                shared,
            )?),
        })
    } else {
        Ok(VideoFrameRgb {
            width: frame.width as usize,
            height: frame.height as usize,
            data: Cow::Borrowed(frame.data),
        })
    }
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

fn prepare_video_rgb_chunk<'a>(
    frames: &[RgbFrameRef<'a>],
    temporal_index: usize,
    temporal_patch_size: usize,
    plan: &QwenVideoPlan,
    shared: Option<&ClipBicubic>,
) -> Result<Vec<VideoFrameRgb<'a>>, TransformError> {
    let mut prepared = Vec::with_capacity(temporal_patch_size);
    prepare_video_frame_chunk(
        frames.len(),
        temporal_index,
        temporal_patch_size,
        &mut prepared,
        |frame_index| {
            prepare_video_rgb_frame(
                frames[frame_index],
                plan.target_width,
                plan.target_height,
                plan.filter,
                plan.do_resize,
                shared,
            )
        },
    )?;
    Ok(prepared)
}

fn prepare_video_frame_chunk<'a>(
    frame_count: usize,
    temporal_index: usize,
    temporal_patch_size: usize,
    prepared: &mut Vec<VideoFrameRgb<'a>>,
    mut prepare_frame: impl FnMut(usize) -> Result<VideoFrameRgb<'a>, TransformError>,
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
    // A frame of the size the clip's kernels were built for runs over them.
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
    // Both resizers hand the frame back as RGB8, whose buffer moves out; a resize
    // that kept another layout (a source with alpha) converts once.
    (width, height, resized.into_rgb8().into_raw())
}

/// Generic Qwen VL image processor.
///
/// This struct implements the shared preprocessing logic for all Qwen VL
/// model variants. Each variant (Qwen2-VL, Qwen3-VL, etc.) uses this with
/// different configuration values.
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

/// The transforms a preprocessor config sets for the Qwen pipeline, resolved
/// once at construction: the resize filter, whether frames are resized, and
/// the normalization the patch bytes carry.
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
            // Qwen2VL/Qwen3VL image processors default to BICUBIC (PIL resample=3)
            // when the preprocessor config omits `resample`. The global pil_to_filter
            // fallback is bilinear, which yields smoother features and measurably
            // degrades VLM accuracy, so pin the HF-correct default here.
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
    /// Create a new processor with the given configuration and the default
    /// preprocessor config's transforms.
    pub(crate) fn new(config: QwenVLConfig) -> Self {
        Self::from_configs(config, &PreProcessorConfig::default())
    }

    /// Create a processor with the given configuration and the transforms
    /// `preprocessor_config` sets (resize filter, resize switch,
    /// normalization).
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

    /// Resolve the transforms from `config`, keeping this processor's
    /// geometry and reusing the validated `float16` formula when the
    /// normalization is unchanged.
    pub(crate) fn with_preprocessor_config(mut self, config: &PreProcessorConfig) -> Self {
        self.transforms = QwenTransforms::resolve(&self.config, config, Some(&self.transforms));
        self
    }

    /// Refuse a size of zero: the patch grid divides by each of them.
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

    /// This processor with a per-frame video budget of `video_max_pixels`.
    pub(super) fn with_video_max_pixels(mut self, video_max_pixels: usize) -> Self {
        self.config.video_max_pixels = video_max_pixels;
        self
    }

    /// This processor for one clip whose frames are resized to `height` by
    /// `width`, a size on the patch grid. The clip still passes the checks of
    /// `smart_resize_video`.
    pub(super) fn with_video_frame_target(mut self, height: usize, width: usize) -> Self {
        self.video_frame_target = Some((height, width));
        self
    }

    /// Return the explicit `(height, width)` video frame target set for one clip, if any.
    pub(super) fn video_frame_target(&self) -> Option<(usize, usize)> {
        self.video_frame_target
    }

    /// Whether frames are resized to the planned grid (`do_resize`).
    pub(super) fn resizes(&self) -> bool {
        self.transforms.do_resize
    }

    /// Preserve an already aligned native-loader video grid and its pixel bytes.
    /// Only the caller's clone is changed; ordinary Qwen/vLLM planning is unchanged.
    pub(super) fn with_aligned_video_frames(mut self, pixels: usize) -> Self {
        self.config.video_min_pixels = pixels;
        self.config.video_max_pixels = pixels;
        self.config.video_resize_mode = QwenVideoResizeMode::PerFrame;
        self.transforms.do_resize = false;
        self
    }

    /// Allow non-zero video dimensions below the patch-alignment factor.
    ///
    /// Some model families raise each side of such a clip to the minimum
    /// aligned size, and this opt-in lets their wrappers select that
    /// behavior. Without it [`smart_resize_video`](Self::smart_resize_video)
    /// scales the clip up first where the budget is the clip's volume, as
    /// the reference of that road does, and sizes each frame from its own
    /// dimensions where the budget is per frame, as that road's reference
    /// does.
    pub(crate) fn allow_video_dimensions_below_factor(mut self) -> Self {
        self.allow_video_dimensions_below_factor = true;
        self
    }

    /// Raise a side that rounds to zero to one factor before the pixel-budget
    /// test of [`smart_resize`](Self::smart_resize).
    ///
    /// The Qwen-VL reference processor does not: a side under half the factor
    /// rounds to 0, the product falls under `min_pixels`, and both sides scale
    /// up from the original dimensions (a 1x100 image becomes 28x560). The
    /// MiniMax-M3 reference takes `max(factor, round(...))` on each side first,
    /// so such an image keeps its rounded long side (28x112) and skips the
    /// scale-up. This opt-in selects the latter; the default is the Qwen rule.
    pub(crate) fn raise_rounded_sides_to_factor(mut self) -> Self {
        self.raise_rounded_sides_to_factor = true;
        self
    }

    /// Get the patch size.
    pub fn patch_size(&self) -> usize {
        self.config.patch_size
    }

    /// Get the merge size.
    pub fn merge_size(&self) -> usize {
        self.config.merge_size
    }

    /// Get the minimum pixels.
    pub fn min_pixels(&self) -> usize {
        self.config.min_pixels
    }

    /// Get the maximum pixels.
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

    /// Get the temporal patch size.
    pub fn temporal_patch_size(&self) -> usize {
        self.config.temporal_patch_size
    }

    /// Number of elements in the resized RGB patch rows of one image.
    pub(super) fn image_input_elements(&self, width: u32, height: u32) -> Option<usize> {
        let (height, width) = self.smart_resize(height as usize, width as usize).ok()?;
        height
            .checked_mul(width)?
            .checked_mul(3)?
            .checked_mul(self.temporal_patch_size())
    }

    /// Divide a clip's temporal patch size by `timing`'s rate for its
    /// `video_second_per_grid`, rather than by the rate it was sampled at.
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
        // The rate the clip was sampled at sets the time each temporal patch
        // spans, unless the processor fixes a rate of its own.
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

    /// Get the factor for dimension alignment.
    ///
    /// Dimensions must be divisible by (patch_size * merge_size).
    #[inline]
    pub fn get_factor(&self) -> usize {
        self.config.patch_size * self.config.merge_size
    }

    /// Smart resize algorithm for Qwen VL models.
    ///
    /// Resizes image dimensions to fit within min/max pixel bounds while:
    /// - Preserving aspect ratio
    /// - Aligning to (patch_size * merge_size) boundaries
    ///
    /// # Arguments
    /// * `height` - Original image height
    /// * `width` - Original image width
    ///
    /// # Returns
    /// (new_height, new_width) or error if aspect ratio is too extreme
    ///
    /// # Errors
    /// - If height or width is zero
    /// - If aspect ratio exceeds 200:1
    pub(crate) fn smart_resize(
        &self,
        height: usize,
        width: usize,
    ) -> Result<(usize, usize), TransformError> {
        let factor = self.get_factor();

        // Validate non-zero dimensions
        if height == 0 || width == 0 {
            return Err(TransformError::InvalidShape {
                expected: "non-zero dimensions".to_string(),
                actual: vec![height, width],
            });
        }

        // Validate aspect ratio
        let max_dim = height.max(width) as f64;
        let min_dim = height.min(width) as f64;
        let aspect_ratio = max_dim / min_dim;
        if aspect_ratio > 200.0 {
            return Err(TransformError::InvalidShape {
                expected: "aspect ratio < 200:1".to_string(),
                actual: vec![height, width],
            });
        }

        // Round to nearest factor multiple using Python-compatible rounding
        // Python uses banker's rounding (round half to even), which affects
        // edge cases like 400/32 = 12.5 -> 12 (not 13)
        let mut h_bar = round_half_to_even(height as f64 / factor as f64) as usize * factor;
        let mut w_bar = round_half_to_even(width as f64 / factor as f64) as usize * factor;

        // The reference rounds without a floor: a side under half the factor
        // rounds to 0, so the product falls under `min_pixels` and the branch
        // below scales both sides up from the original dimensions. Only the
        // MiniMax-M3 reference raises the rounded sides to the factor first.
        if self.raise_rounded_sides_to_factor {
            h_bar = h_bar.max(factor);
            w_bar = w_bar.max(factor);
        }

        // Scale down if exceeding max_pixels
        if h_bar * w_bar > self.config.max_pixels {
            let beta = ((height * width) as f64 / self.config.max_pixels as f64).sqrt();
            h_bar = ((height as f64 / beta / factor as f64).floor() as usize) * factor;
            w_bar = ((width as f64 / beta / factor as f64).floor() as usize) * factor;
            // Ensure minimum size after scaling down
            h_bar = h_bar.max(factor);
            w_bar = w_bar.max(factor);
        }
        // Scale up if below min_pixels
        else if h_bar * w_bar < self.config.min_pixels {
            let beta = (self.config.min_pixels as f64 / (height * width) as f64).sqrt();
            h_bar = ((height as f64 * beta / factor as f64).ceil() as usize) * factor;
            w_bar = ((width as f64 * beta / factor as f64).ceil() as usize) * factor;
        }

        // A side that rounded to nothing is lifted to one factor: with a
        // pixel budget of zero (reachable through `mm_processor_kwargs`) the
        // branch above never fires, and an empty resize would plan a grid of
        // no patches. Both branches leave every other side at the factor or
        // above, so nothing else changes.
        h_bar = h_bar.max(factor);
        w_bar = w_bar.max(factor);

        // The resized image is held to the allocation limit of the image
        // decoder by the largest buffer it becomes, the float patch tensor of
        // the image laid over the whole temporal patch: a pixel budget that
        // plans past it is refused here, before any buffer is built.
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

    /// Smart resize for Qwen3-style video processors.
    ///
    /// `TotalVolume` applies the pixel budget to the sampled video volume
    /// (`T * H * W`, with `T` rounded half to even to the temporal patch as
    /// the reference rounds it), while `PerFrame` applies it to each
    /// frame's spatial area (`H * W`).
    ///
    /// A clip with a side below the factor is scaled up first in
    /// `TotalVolume`, both sides by the larger of `factor / height` and
    /// `factor / width`, truncated, as the reference scales it, and every
    /// later test reads the scaled size. `PerFrame` rounds each side as it
    /// stands, as its reference does: a side at or under half the factor
    /// rounds to zero, the frame reads under the least area and is sized
    /// from its own dimensions. A processor that opted in through
    /// [`allow_video_dimensions_below_factor`](Self::allow_video_dimensions_below_factor)
    /// raises each rounded side to the factor in both modes.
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
                // The reference scales both sides by the larger of the two
                // ratios and truncates, in this order of operations, so the
                // ratio bound, the rounding and the budget below read the
                // size it reads.
                QwenVideoResizeMode::TotalVolume => {
                    let scale = (factor as f64 / height as f64).max(factor as f64 / width as f64);
                    (
                        (height as f64 * scale) as usize,
                        (width as f64 * scale) as usize,
                    )
                }
                // The per-frame reference tests the ratio alone and rounds
                // each side as it stands.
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
        // The per-frame reference does not raise a rounded side to the
        // factor: a side at or under half the factor rounds to zero, the
        // frame reads under the least area and the arm below sizes it from
        // its own dimensions.
        let keeps_zero = !self.allow_video_dimensions_below_factor
            && self.config.video_resize_mode == QwenVideoResizeMode::PerFrame;
        if !keeps_zero {
            h_bar = h_bar.max(factor);
            w_bar = w_bar.max(factor);
        }

        let (budget_scale, resized_pixels) = match self.config.video_resize_mode {
            QwenVideoResizeMode::TotalVolume => {
                // The reference tests the volume with the frame count
                // rounded half to even to the temporal patch (five frames
                // count as four), not padded up as the grid is. A clip
                // shorter than one temporal patch, which the reference
                // refuses, counts as one patch.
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

        // A side that rounded to nothing is lifted to one factor, as the
        // image road lifts it: with a per-frame least area of zero the arm
        // above never fires. Every other side stands at the factor or above.
        h_bar = h_bar.max(factor);
        w_bar = w_bar.max(factor);

        // Every frame is held to the allocation limit of the image decoder by
        // its share of the float patch tensor, as the image plan holds its
        // image: a pixel budget that plans past it is refused here, before
        // any frame buffer is built, as a shape error, so the gateway answers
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
    ///
    /// For single images, T=1. For video, T = num_frames / temporal_patch_size.
    ///
    /// # Arguments
    /// * `height` - Resized image height
    /// * `width` - Resized image width
    /// * `num_frames` - Number of frames (1 for images)
    ///
    /// # Returns
    /// (grid_t, grid_h, grid_w)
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
    ///
    /// tokens = (grid_t * grid_h * grid_w) / merge_size²
    pub fn calculate_tokens_from_grid(&self, grid_t: usize, grid_h: usize, grid_w: usize) -> usize {
        (grid_t * grid_h * grid_w) / (self.config.merge_size * self.config.merge_size)
    }

    /// Patchify a [C, H, W] tensor and append the patches to `output`.
    ///
    /// Test-only reference: the plain tensor form that the RGB-byte fast paths
    /// (`preprocess`, `patchify_image_rgb_block_band`) are compared with bit for bit.
    ///
    /// Output layout per image:
    ///   `[grid_t, patch_rows, patch_cols, merge_h, merge_w, C, temporal, patch_h, patch_w]`
    ///
    /// Each "merged patch" covers a `(merge_size * patch_size)²` spatial region.
    /// Within it, `merge_size²` sub-patches are emitted, each containing all channels.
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
        // Each (gt,pr,pc) block writes a contiguous, deterministic output
        // region of pure copies, so banding blocks across threads is
        // BIT-IDENTICAL. Small grids stay serial.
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

    /// Fill `band` with the patchified output for blocks
    /// `[block_start, block_start + band.len()/block_out)` in (gt, pr, pc)
    /// row-major order. Pure gather/copy from `planes`; deterministic and
    /// independent per block (safe to call concurrently on disjoint bands).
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

    /// Patchify a sequence of frame tensors into Qwen's video patch layout.
    ///
    /// Test-only reference: the plain tensor form that the RGB-byte video path
    /// (`preprocess_video`) is compared with bit for bit.
    ///
    /// `tensors` must already be resized and normalized to the same spatial
    /// shape. If the frame count is not divisible by `temporal_patch_size`,
    /// the caller should pad by repeating the final frame before calling this.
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
        // One sub-patch's channel block: `[temporal, patch_h, patch_w]`.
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
                        // The patch's rows lie a frame width apart.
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

    /// [`Self::patchify_video_rgb_block_band`] for patch sides of eight to
    /// fifteen pixels, each sub-patch split by
    /// [`rgb_runs::RgbSplitter::split_rows_short`].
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
        // One sub-patch's channel block: `[temporal, patch_h, patch_w]`.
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
                        // The patch's rows lie a frame width apart.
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
        // One sub-patch's channel block: `[temporal, patch_h, patch_w]`.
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
                    // The sub-patch's three channel blocks, each temporal
                    // copy split from the source rows.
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

/// The work one image of a batch costs, as the weight its run is balanced
/// by: the source pixels (a resize reads every source row, so a large image
/// shrunk to the budget costs its source, not its target) plus the target
/// pixels (the patch layout and the write).
fn image_work(image: &DynamicImage, target_width: u32, target_height: u32) -> usize {
    let source = image.width() as usize * image.height() as usize;
    let target = target_width as usize * target_height as usize;
    source + target
}

/// The items of a batch spread over `tasks` runs by weight: taken heaviest
/// first, each to the lightest run so far, so the runs hold about equal
/// shares of the work and no run is empty; at most `tasks` runs, at most one
/// per item. Within a run the items keep their order.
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

/// What a batch of images needs before any pixel is touched: the per-image
/// targets and grids, the totals and the normalization.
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
    /// The preprocessed batch around its encoder input: token counts, sizes,
    /// grids and patch counts per image.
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
    /// The request's error for a patch buffer the allocator refuses.
    fn refused(&self, error: TryReserveError) -> TransformError {
        TransformError::ReserveRefused(format!(
            "cannot reserve {} patch output: {error}",
            self.config.model_name
        ))
    }

    /// The plan of a batch: every image's target size, grid and patch count
    /// (checked against overflow), the batch totals, the filter and the
    /// normalization the patch bytes carry.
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

    /// [`VisionPreProcessor::preprocess_wire`]: the patch layout and the
    /// normalization in one pass per source row, straight into `dtype`'s
    /// bytes; `None` for the `uint8` wire (which is the patch bytes
    /// themselves, [`preprocess`](VisionPreProcessor::preprocess)'s form).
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
        // One image's resize and patch layout into its band: the work of one
        // task, whether it runs here or on the pool.
        let per_image = |image: &DynamicImage, plan: &QwenImagePlan, band: &mut [u8]| {
            let resized = plan.resized(image, filter);
            let img_ref = resized.as_ref().unwrap_or(image);
            let outcome =
                self.patchify_image_rgb_wire_with(img_ref, plan.grid_h, plan.grid_w, band, writer);
            // The resized pixels have been read for the last time.
            if let Some(resized) = resized {
                buffer_pool::recycle_image(resized);
            }
            outcome.err()
        };
        let parallel_tasks = task_count(wire_len, images.len(), 1);
        if parallel_tasks <= 1 {
            // One image, the inline mode, or a pool busy with other
            // operations: on the calling thread, image after image.
            for (((image, plan), band), error_slot) in images
                .iter()
                .zip(&batch.plans)
                .zip(bands)
                .zip(errors.iter_mut())
            {
                *error_slot = per_image(image, plan, band);
            }
        } else {
            // Exactly as many tasks as the split allows (or as there are
            // images), filled by weight: no more queued on the pool than it
            // has threads free for, and about an equal share of work each.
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

    /// [`patchify_image_rgb_into`](Self::patchify_image_rgb_into) writing
    /// `writer`'s words instead of the bytes in the same block order: each
    /// sub-patch splits once into three channel planes, converts each plane
    /// into its first temporal copy, and repeats it for the remaining copies.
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
        // Patch-14 temporal-2 bfloat16 planes (392 B, non-512 B stride) fuse
        // both temporal copies in one pass up to
        // `WireWriter::BF16_AFFINE_TWIN_MAX_WIRE_BYTES`; larger wires, other
        // patch sizes (including 512 B patch-16 planes, where dual writes hit
        // L1D bank conflicts), and other wire dtypes stay on the base writer.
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

    /// Out-of-line patch-14 temporal-2 bfloat16 dispatcher, keeping the base
    /// `patchify_image_rgb_wire_with` codegen untouched for other patch sizes
    /// and dtypes.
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
        // One sub-patch's channel plane, `[patch_h, patch_w]`; its channel
        // block is the plane's temporal copies, `[temporal, patch_h,
        // patch_w]`.
        let plane = patch_size * patch_size;
        let channel = temporal_patch_size * plane;
        let plane_bytes = plane * element_size;
        let block_bytes = merge_size * merge_size * 3 * channel * element_size;
        let splitter = rgb_runs::RgbSplitter::detect();
        // One sub-patch's three channel planes as pixel bytes: the source
        // rows split into their channel runs with the vector loads of the
        // byte layout, then each plane converted in one run (not a row's
        // worth at a time) into its first temporal copy, which the other
        // copies repeat. The scratch lives on the stack (three planes of a
        // patch of up to 32 pixels a side); a wider patch allocates it.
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

/// Strip writer parameterizing Qwen image wire patchification.
trait QwenRunWriter: StripWriter {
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

        // Each image owns a disjoint band of the patch buffer, so the images
        // resize and patchify in parallel. A pooled buffer: its bytes are a
        // previous request's until the bands, which cover it exactly, are
        // written.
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
        // One image's resize and patch layout into its band: the work of one
        // task, whether it runs here or on the pool.
        let per_image = |image: &DynamicImage, plan: &QwenImagePlan, band: &mut [u8]| {
            let resized = plan.resized(image, filter);
            let img_ref = resized.as_ref().unwrap_or(image);
            // Patchify directly from RGB bytes to avoid the intermediate
            // [C,H,W] tensor allocation. This matches the tensor path's
            // channel/temporal/spatial order.
            let mut out_idx = 0;
            let outcome =
                self.patchify_image_rgb_into(img_ref, plan.grid_h, plan.grid_w, band, &mut out_idx);
            debug_assert!(outcome.is_err() || out_idx == band.len());
            // The resized pixels have been read for the last time.
            if let Some(resized) = resized {
                buffer_pool::recycle_image(resized);
            }
            outcome.err()
        };
        let parallel_tasks = task_count(total_patch_values, images.len(), 1);
        if parallel_tasks <= 1 {
            // One image, the inline mode, or a pool busy with other
            // operations: on the calling thread, image after image.
            for (((image, plan), band), error_slot) in images
                .iter()
                .zip(image_plans)
                .zip(bands)
                .zip(errors.iter_mut())
            {
                *error_slot = per_image(image, plan, band);
            }
        } else {
            // Exactly as many tasks as the split allows (or as there are
            // images), filled by weight: no more queued on the pool than it
            // has threads free for, and about an equal share of work each.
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
        // A pooled buffer, written end to end by the bands below.
        let mut all_patches =
            buffer_pool::try_take(plan.output_values).map_err(|error| self.refused(error))?;
        let values_per_group = plan.grid_h * plan.grid_w * plan.patch_features;
        // The temporal groups from `first_group` on, into `output_band`: the
        // work of one band, whether it runs here or on the pool.
        let fill_band = |first_group: usize,
                         output_band: &mut [u8]|
         -> Result<(), TransformError> {
            for (group_offset, group_output) in output_band.chunks_mut(values_per_group).enumerate()
            {
                let temporal_index = first_group + group_offset;
                let prepared = prepare_video_rgb_chunk(
                    frames,
                    temporal_index,
                    temporal_patch_size,
                    &plan,
                    shared.as_ref(),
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
            // The whole clip on the calling thread: a small clip, the inline
            // mode, or a pool busy with other operations.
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
        // The size the image is resized to; a size the reference refuses
        // (an aspect ratio past its limit) is refused here as it is at
        // preprocessing, not counted at the minimum size.
        let (new_height, new_width) = self.smart_resize(height as usize, width as usize)?;
        let (grid_t, grid_h, grid_w) = self.calculate_grid_thw(new_height, new_width, 1);
        Ok(self.calculate_tokens_from_grid(grid_t, grid_h, grid_w))
    }

    fn model_name(&self) -> &'static str {
        self.config.model_name
    }

    fn get_processed_size(&self) -> Option<(u32, u32)> {
        // Qwen VL models have dynamic sizing, no fixed output size
        None
    }
}

#[cfg(test)]
mod tests {
    /// A large source shrunk to the pixel budget outweighs a small source
    /// resized to the same budget: the resize reads every source row.
    #[test]
    fn image_work_counts_the_source_a_resize_reads() {
        let big = DynamicImage::new_rgb8(4096, 3072);
        let small = DynamicImage::new_rgb8(1000, 1000);
        assert!(image_work(&big, 1148, 840) > 2 * image_work(&small, 1008, 1008));
    }

    /// The heaviest items go first, each to the lightest run: two large
    /// images and a thumbnail on two runs put one large image in each.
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

    /// An uneven count still fills every run the split allows, and no run
    /// is empty: nine items on eight runs make eight, five on four make
    /// four, three on eight make three.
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

    /// The tensor path's oracle for the byte path: the raw 0..255 planes
    /// mapped through the per-byte table the bytes carry, the reference's
    /// fused arithmetic (the table itself is checked against the reference
    /// processors in `tests/preprocess/qwen_pixel_norm_golden.rs`).
    fn tensor_through_table(image: &DynamicImage, mean: &[f64; 3], std: &[f64; 3]) -> Array3<f32> {
        let table = pixel_norm(&PreProcessorConfig::default(), *mean, *std, 1).table_f32();
        let mut tensor = to_tensor_no_norm(image);
        for (channel, mut plane) in tensor.outer_iter_mut().enumerate() {
            plane.mapv_inplace(|value| table[channel][value as usize]);
        }
        tensor
    }

    /// The opted-in Qwen processors must produce bit-identical pixels and
    /// metadata when individual images are concatenated instead of batched.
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

    /// The MiniMax-M3 section of `tests/fixtures/golden/qwen_smart_resize.json`
    /// (its pinned image processor floors each rounded side to one factor
    /// before the pixel-budget test) against the base with that opt-in.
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

    /// The borrowed RGB views of `frames`, as a decoded video hands them to
    /// the processor; every test frame is RGB8.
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

    /// `frames` through the borrowed-RGB video path and through the dynamic
    /// one: the two encoder inputs agree in shape and, bit for bit, in every
    /// value (`what` names the case in the messages). Returns the two results
    /// for what a test reads beyond that.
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
        // The split the layout takes at this patch side.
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

    /// When a video frame actually needs resizing, the DynamicImage path
    /// (`preprocess_video` → `resize_bicubic_torch_aa`) and the raw-RGB path
    /// (`preprocess_video_rgb` → `resize_bicubic_torch_aa_rgb`) must produce
    /// byte-for-byte identical encoder inputs. The other video tests use 4x4
    /// frames that need no resize, so this is the one exercising the
    /// default-bicubic resize branch.
    #[test]
    fn test_preprocess_video_rgb_matches_dynamic_with_resize() {
        let processor = QwenVLProcessorBase::new(create_video_test_config());
        let config = PreProcessorConfig {
            image_mean: Some(processor.default_mean().to_vec()),
            image_std: Some(processor.default_std().to_vec()),
            ..Default::default()
        };
        let processor = processor.with_preprocessor_config(&config);
        // Odd dimensions force smart_resize_video to a different factor-aligned
        // target, guaranteeing the resize branch runs.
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
        // A side under the factor: the total-volume road scales the clip up
        // first and takes the size the reference's own `smart_resize` gives
        // for it, the per-frame road takes the size its reference's own
        // per-frame function gives for the frame as it stands, and the
        // opt-in sizes it from its own dimensions.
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
        // The zero corner of the per-frame road, under bounds small enough
        // to show it (3,136 to 12,845,056 pixels a frame): a side under half
        // the factor, or at half of it, rounds to zero, so the frame reads
        // under the least area and is sized from its own dimensions, where a
        // side raised to the factor first would leave it as wide as it came.
        // With no least area the zero side is lifted to one factor.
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

    /// A pixel budget of zero (reachable through `mm_processor_kwargs`) used
    /// to plan an empty resize: a side under half the factor rounds to
    /// nothing and the `min_pixels` branch never fires for a budget of zero.
    /// The side is lifted to one factor; with a budget, the branch itself
    /// lifts both sides as the reference does.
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
        // A portrait frame of 3500 by 14000, whole factors inside a budget
        // this large, plans as it stands: its float tensor passes the limit
        // the image decoder admits for one decoded image while a square of
        // its width fits it, so the frame is read by both of its sides. The
        // plan alone is read, no buffer is built.
        let processor = QwenVLProcessorBase::new(QwenVLConfig {
            video_max_pixels: 1 << 30,
            ..create_test_config()
        });
        let (height, width) = (14_000_u64, 3_500_u64);
        let limit = image::Limits::default().max_alloc.unwrap();
        assert!(width * width * TENSOR_PIXEL_BYTES <= limit);
        assert!(width * height * TENSOR_PIXEL_BYTES > limit);
        assert!(processor.smart_resize_video(2, 14_000, 3_500).is_err());
        // The default budget shrinks the same frame within the limit.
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

    /// A processor that fixes its own timing rate is refused one that cannot
    /// divide the temporal patch size, as a clip sampled at such a rate is:
    /// the guard covers the rate the plan divides by, whichever it is.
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
    use crate::{encoder_inputs::EncoderDtype, vision::processors::Qwen3VLProcessor};

    pub(super) fn gradient(w: u32, h: u32, seed: u32) -> DynamicImage {
        DynamicImage::ImageRgb8(RgbImage::from_fn(w, h, |x, y| {
            image::Rgb([
                ((seed + x * 7 + y * 3) % 256) as u8,
                ((seed + x * 5 + y * 11) % 256) as u8,
                ((seed + x + y * 2) % 256) as u8,
            ])
        }))
    }

    /// The one-pass wire of a batch equals the two-pass form written in the
    /// same dtype, byte for byte, with the same metadata: images the size
    /// rule resizes and leaves alone, one and several per batch, the three
    /// float dtypes and both normalizations the families run.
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
                    assert!(
                        wire.encoder_input.write_as(dtype)
                            == two_pass.encoder_input.write_as(dtype),
                        "{dtype} bytes differ for a batch of {}",
                        images.len()
                    );
                    assert!(
                        matches!(wire.encoder_input, EncoderInput::Wire { dtype: d, .. } if d == dtype)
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

    /// A pooled buffer holds a previous request's bytes, so the band writers
    /// must write every byte they are given: a band primed with the sentinel
    /// ends up equal to a zeroed one, on the wire path in both float widths
    /// and on the patch-bytes path.
    #[test]
    fn the_band_writers_write_every_byte_of_their_band() {
        let processor = QwenVLProcessorBase::new(create_test_config());
        // 448x448 is the smallest size the rule accepts: no resize.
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

    /// The whole preprocess on a pooled buffer: the second run takes the
    /// buffer the first one returned and writes the same bytes into it.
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
            let held = MINE.held();
            assert!(held > 0, "the patch buffer came back to the pool");
            let reference = first.clone();
            buffer_pool::recycle(first);
            let second = patches(&processor);
            assert_eq!(
                MINE.held(),
                held,
                "the second run took and returned pooled buffers"
            );
            assert!(second == reference, "the bytes differ on the reused buffer");
        });
    }

    /// A photo that needs a resize takes the resized pixels from the pool and
    /// offers them back once its patches are laid out: on an empty pool the
    /// resized pixels' buffer is back behind the run, and on an empty pool and
    /// on a pool whose buffers hold the sentinel two photos of two sizes in a
    /// row write the bytes of the photo resized on fresh buffers, on the wire
    /// path and on the patch-bytes path. The reference's resize takes nothing
    /// from the pool, which fills every buffer it hands out with the sentinel
    /// in a debug build: a byte the pooled resize leaves unwritten differs.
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
            // 700x500 resizes its height alone; 610x650 then resizes both
            // axes into the buffer the first photo handed back.
            for (width, height) in [(700, 500), (610, 650)] {
                let image = gradient(width, height, 9);
                let batch = processor.plan_image_batch(&[&image]).expect("planned");
                let plan = &batch.plans[0];
                assert!(plan.needs_resize);
                let resized = plan.target_width as usize * plan.target_height as usize * 3;
                // The photo at the target's size needs no resize of its own.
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
        vision::execution::on_caller,
    };

    /// An image whose every byte is a hash of its offset, so a byte taken
    /// from another row, column or channel reads another value in all but
    /// about one place in 256.
    fn hashed(width: usize, height: usize) -> DynamicImage {
        hashed_from(width, height, 0)
    }

    /// [`hashed`] with the offsets counted from `seed`, for a second frame.
    fn hashed_from(width: usize, height: usize, seed: usize) -> DynamicImage {
        DynamicImage::ImageRgb8(RgbImage::from_fn(width as u32, height as u32, |x, y| {
            let at = seed + (y as usize * width + x as usize) * 3;
            image::Rgb([0, 1, 2].map(|c| (((at + c) as u64 * 2_654_435_761) >> 13) as u8))
        }))
    }

    /// The patch bytes by their definition, one index at a time: block by
    /// block of the merged grid, its sub-patches in order, each as its three
    /// channels, each channel as `temporal` copies of its `patch` rows of
    /// `patch` pixels.
    fn reference_patches(
        rgb: &[u8],
        width: usize,
        grid: (usize, usize),
        (patch, merge, temporal): (usize, usize, usize),
    ) -> Vec<u8> {
        reference_clip_patches(&vec![rgb; temporal], width, grid, (patch, merge))
    }

    /// [`reference_patches`] of a clip: temporal copy `t` of each channel
    /// reads frame `t`.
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

    /// Both image patch layouts, the patch bytes and the one-pass wire in
    /// each float dtype, against [`reference_patches`] and the norm's table
    /// words: patch sides that take every split a band chooses (a call a row
    /// under eight pixels, in-place steps from eight to fifteen, every one of
    /// them, one call from sixteen) and one wider than the wire's planes on
    /// the stack, merge and temporal sizes of one to three, grids of one
    /// block and of several, and two grids large enough to be split into
    /// bands, each laid out on the caller's thread and again through the
    /// pool, which splits them where it has threads to spare.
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
            // Each channel's run of `temporal * patch * patch` cells.
            let run = temporal * patch * patch;
            // The wire each dtype owes, built once for both threads.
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

    /// The three layouts of one sub-patch grid at `patch` with merge 2 and
    /// temporal 2, laid out on the caller's thread: the image patch bytes,
    /// the image wire in bfloat16, and the video patch bytes of a clip of two
    /// frames.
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

    /// Every patch side from 1 to 33, on the image patch bytes, the image
    /// wire and the video layout, against the layout's definition, which is
    /// what a split a row writes.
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

    /// The split each layout takes at every patch side from 1 to 40, where no
    /// byte tells them apart: a call a row under eight pixels (image layouts;
    /// the video layout takes one call there as before), in-place steps from
    /// eight to fifteen — one eight-pixel step a row at eight, one
    /// sixteen-pixel step a row at fourteen whenever 48 bytes remain (falling
    /// back to two eight-pixel steps only on each frame's bottom-right last
    /// row), and two eight-pixel steps a row for the rest — and one call from
    /// sixteen. Only this test sees the path: side 8 sent to the row loop,
    /// side 15 to the whole split, the video layout's short band calling
    /// `split_rows`, a fourteen-pixel caller slicing off the trailing bytes,
    /// or the short split going back to a call a row writes the same bytes,
    /// and every byte test passes.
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
            // Each layout splits 2 x 4 sub-patches; the image patch bytes split
            // each temporal copy, the wire and the video one plane a frame.
            let calls = |split| match split {
                SubPatchSplit::Rows => 0,
                _ => 8 * 2 + 8 + 8 * 2,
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
            // The vector kernels run where AVX2 is left to the runtime test
            // (`kernel_or_plain!`); a build with AVX2 on for all of its code
            // runs the plain form, which takes no eight-pixel step.
            let kernels = cfg!(all(target_arch = "x86_64", not(target_feature = "avx2")))
                && RgbSplitter::detect().is_vector();
            let steps = if kernels && image == SubPatchSplit::Short {
                if patch == 14 {
                    // Only the final row of each frame's bottom-right sub-patch
                    // has fewer than 48 bytes left and takes the two 8-pixel steps
                    // (image bytes: 2 copies, image wire: 1, video: 2 frames = 5).
                    5 * 2
                } else {
                    short * patch * if patch > SHORT_RUN { 2 } else { 1 }
                }
            } else {
                // A row of eight to fifteen pixels split a call a row
                // takes the same steps inside `split`; none here.
                0
            };
            assert_eq!(
                after.eight_steps - before.eight_steps,
                steps,
                "patch {patch}: in-place eight-pixel steps"
            );
            // The split of one run is entered once a row by the image
            // layouts' row loop (the patch bytes' two temporal copies and
            // the wire, eight sub-patches each) and by nothing from eight
            // pixels up: a short split that called it a row would take the
            // same eight-pixel steps and count as the same short calls.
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

    /// Patch-14 temporal-2 bfloat16 twin wire matches two-pass float output
    /// into dirty (`0xA5`) buffers, across boundary patch sizes (`13, 14, 15,
    /// 16`), temporal counts (`1, 2, 3`), wire dtypes, strip/tiny/mixed
    /// batches, and zero-row / zero-column refusals.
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
                let want = expected_floats.encoder_input.write_as(dtype);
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
        // Strips (1xN, Nx1, 1x1), mixed-size batch, and zero-sided refusals.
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

    /// Pins [`WireWriter::BF16_AFFINE_TWIN_MAX_WIRE_BYTES`]: an image strictly
    /// under the bound (`1344x1036`, `16,708,608 B`) takes the fused twin road,
    /// while one strictly over it (`1568x896`, `16,859,136 B`) stays on the
    /// streaming base road; both write bit-identical bytes into dirty (`0xA5`)
    /// buffers.
    #[test]
    fn patch14_temporal2_bf16_twin_wire_respects_size_bound() {
        use crate::pixel_convert::twin14_probe;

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
            let (calls, dirty) = on_caller(|| {
                let before = twin14_probe::count();
                let mut dirty = vec![0xA5u8; len];
                p14.patchify_image_rgb_wire_with(&image, grid_h, grid_w, &mut dirty, &writer)
                    .unwrap();
                (twin14_probe::count() - before, dirty)
            });
            let expected_calls = if expect_twin { grid_h * grid_w * 3 } else { 0 };
            assert_eq!(
                calls, expected_calls,
                "road mismatch for {w}x{h} (wire={len})"
            );
            assert_eq!(dirty, want, "bytes mismatch for {w}x{h}");
        }
    }

    /// Derives the largest `qwen_vl` picture at or under the literal 16 MiB
    /// bound under `smart_resize`'s 200:1 aspect cap (`1,782` merged `28x28`
    /// blocks = `924x1,512`, `16,765,056 B`, since `1,783` is prime and
    /// `28x49,924` exceeds 200:1) and the smallest over it (`1,784` blocks =
    /// `224x6,244`, `16,783,872 B`), pins the constant to `16 << 20`, verifies
    /// per-picture dispatch on batches, and confirms a `ThreeOp`-only norm
    /// stays off the twin road across every case.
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
            // Confirm `max_blocks` (`1,783`, prime) cannot pass `smart_resize`.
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

            // Batch 1: two pictures each under 16 MiB (9,633,792 B) whose sum
            // exceeds 16 MiB (19,267,584 B) -> both take the twin road.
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

            // Also verify parallel pool execution on the batch matches two-pass bytes.
            let got_pool = proc
                .preprocess_wire(&[&half_a, &half_b], EncoderDtype::BFloat16)
                .unwrap()
                .unwrap()
                .encoder_input
                .write_as(EncoderDtype::BFloat16);
            assert_eq!(got_pool, want_all_under, "{name} pool batch all-under");

            // Batch 2: one picture over 16 MiB and two small pictures under it ->
            // only the two under-bound pictures take the twin road.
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

    /// Pins `QwenRunWriter::write_run_twin`'s default implementation so it writes
    /// the first copy and repeats it into every remaining copy over dirty bytes.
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
}
