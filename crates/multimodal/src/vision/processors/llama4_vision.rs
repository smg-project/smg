//! LLaMA 4 Vision image processor: tile-based, with a canvas of tiles picked per image; behind more
//! than one tile, a global view of the whole image follows the canvas.

#[cfg(all(
    target_arch = "x86_64",
    not(all(target_feature = "avx2", target_feature = "f16c"))
))]
use std::sync::OnceLock;
use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
};

use image::{imageops::FilterType, DynamicImage, GenericImageView};
use ndarray::Array4;

#[cfg(all(
    target_arch = "x86_64",
    not(all(target_feature = "avx2", target_feature = "f16c"))
))]
use crate::pixel_convert::StepsF16Formula;
use crate::{
    buffer_pool,
    encoder_inputs::{EncoderDtype, EncoderInput, PixelNorm},
    pixel_convert::{Bf16Steps, PatchGrid, StepsWriter},
    vision::{
        execution,
        preprocessor_config::PreProcessorConfig,
        processor::{ModelSpecificValue, PreprocessedEncoderInputs, VisionPreProcessor},
        rgb_runs::RgbSplitter,
        scratch,
        transforms::{self, TransformError},
    },
};

pub(crate) const LLAMA4_MEAN: [f64; 3] = [0.5, 0.5, 0.5];

pub(crate) const LLAMA4_STD: [f64; 3] = [0.5, 0.5, 0.5];

pub(crate) const TILE_SIZE: u32 = 336;

pub(crate) const DEFAULT_MAX_PATCHES: usize = 16;

pub(crate) const PATCH_SIZE: usize = 14;

pub(crate) const DEFAULT_TOKENS_PER_TILE: usize = (TILE_SIZE as usize / PATCH_SIZE).pow(2) / 4;

#[cfg(all(
    target_arch = "x86_64",
    not(all(target_feature = "avx2", target_feature = "f16c"))
))]
type StepsF16Key = (u32, [u32; 3], [u32; 3]);

/// Lazy per-processor cache of the `float16` steps formula verdict; cloning resets.
#[cfg(all(
    target_arch = "x86_64",
    not(all(target_feature = "avx2", target_feature = "f16c"))
))]
#[derive(Debug, Default)]
struct Llama4F16Road(OnceLock<(StepsF16Key, Option<StepsF16Formula>)>);

#[cfg(all(
    target_arch = "x86_64",
    not(all(target_feature = "avx2", target_feature = "f16c"))
))]
impl Clone for Llama4F16Road {
    fn clone(&self) -> Self {
        Self::default()
    }
}

#[cfg(all(
    target_arch = "x86_64",
    not(all(target_feature = "avx2", target_feature = "f16c"))
))]
impl Llama4F16Road {
    fn key(steps: &Bf16Steps) -> StepsF16Key {
        (
            steps.factor.to_bits(),
            steps.mean.map(f32::to_bits),
            steps.std.map(f32::to_bits),
        )
    }

    fn get_or_init(&self, steps: &Bf16Steps) -> Option<StepsF16Formula> {
        let key = Self::key(steps);
        let (cached, formula) = self.0.get_or_init(|| {
            #[cfg(test)]
            tests::F16_VERDICT_CALLS.with(|c| c.set(c.get() + 1));
            (key, StepsF16Formula::reproducing(steps))
        });
        (*cached == key).then_some(*formula).flatten()
    }
}

/// LLaMA 4 Vision image processor.
#[derive(Debug, Clone)]
pub struct Llama4VisionProcessor {
    tile_size: u32,
    max_patches: usize,
    resize_to_max_canvas: bool,
    /// Embedding positions one tile takes in the prompt: its patches behind
    /// the pixel shuffle. The feature count is counted in them.
    tokens_per_tile: usize,
    mean: [f64; 3],
    std: [f64; 3],
    max_patches_refusal: Cow<'static, str>,
    #[cfg(all(
        target_arch = "x86_64",
        not(all(target_feature = "avx2", target_feature = "f16c"))
    ))]
    f16_road: Llama4F16Road,
}

impl Default for Llama4VisionProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Llama4VisionProcessor {
    pub(crate) fn new() -> Self {
        Self {
            tile_size: TILE_SIZE,
            max_patches: DEFAULT_MAX_PATCHES,
            resize_to_max_canvas: false,
            tokens_per_tile: DEFAULT_TOKENS_PER_TILE,
            mean: LLAMA4_MEAN,
            std: LLAMA4_STD,
            max_patches_refusal: "max_image_tiles must be positive".into(),
            #[cfg(all(
                target_arch = "x86_64",
                not(all(target_feature = "avx2", target_feature = "f16c"))
            ))]
            f16_road: Llama4F16Road::default(),
        }
    }

    /// The processor of `config`: its typed keys, then the canvas keys it carries in `extra`.
    pub fn from_preprocessor_config(config: &PreProcessorConfig) -> Self {
        Self::from_typed_keys(config).with_canvas_keys(config)
    }

    fn from_typed_keys(config: &PreProcessorConfig) -> Self {
        Self {
            tile_size: config
                .size
                .as_ref()
                .and_then(|s| s.get("height").copied())
                .unwrap_or(TILE_SIZE),
            max_patches: config.max_image_tiles.unwrap_or(DEFAULT_MAX_PATCHES),
            resize_to_max_canvas: false,
            tokens_per_tile: DEFAULT_TOKENS_PER_TILE,
            mean: config
                .image_mean
                .as_ref()
                .map(|v| [v[0], v[1], v[2]])
                .unwrap_or(LLAMA4_MEAN),
            std: config
                .image_std
                .as_ref()
                .map(|v| [v[0], v[1], v[2]])
                .unwrap_or(LLAMA4_STD),
            max_patches_refusal: "max_image_tiles must be positive".into(),
            #[cfg(all(
                target_arch = "x86_64",
                not(all(target_feature = "avx2", target_feature = "f16c"))
            ))]
            f16_road: Llama4F16Road::default(),
        }
    }

    /// Sets the embedding positions a tile takes: the figure the model's prompt expansion writes,
    /// which follows the pixel shuffle ratio of the model config.
    pub(crate) fn with_tokens_per_tile(mut self, tokens_per_tile: usize) -> Self {
        self.tokens_per_tile = tokens_per_tile;
        self
    }

    pub(crate) fn validate(&self) -> Result<(), TransformError> {
        let refusal = if self.tile_size == 0 {
            "size.height must be positive"
        } else if self.max_patches == 0 {
            self.max_patches_refusal.as_ref()
        } else {
            return Ok(());
        };
        Err(TransformError::ShapeError(format!("Llama 4 {refusal}")))
    }

    /// A `max_patches` that is no count is kept as zero for [`validate`](Self::validate) to refuse
    /// by key and value: a silent default would lay out another canvas than the model's processor.
    fn with_canvas_keys(mut self, config: &PreProcessorConfig) -> Self {
        match config.extra_usize("max_patches") {
            Ok(None) => {}
            Ok(Some(max_patches)) => {
                self.max_patches = max_patches;
                self.max_patches_refusal = "max_patches must be positive".into();
            }
            Err(value) => {
                self.max_patches = 0;
                self.max_patches_refusal =
                    format!("max_patches must be a positive integer, got {value}").into();
            }
        }
        if let Some(fill) = config.extra.get("resize_to_max_canvas") {
            self.resize_to_max_canvas = python_truth(fill);
        }
        self
    }

    fn get_factors(n: usize) -> HashSet<usize> {
        let mut factors = HashSet::new();
        for i in 1..=(n as f64).sqrt() as usize {
            if n.is_multiple_of(i) {
                factors.insert(i);
                factors.insert(n / i);
            }
        }
        factors
    }

    fn find_supported_resolutions(&self) -> Vec<(u32, u32)> {
        let mut resolutions = Vec::new();
        let tile = self.tile_size;

        for chunk_size in (1..=self.max_patches).rev() {
            let factors = Self::get_factors(chunk_size);
            for &factor in &factors {
                let h_tiles = factor;
                let w_tiles = chunk_size / factor;
                resolutions.push((h_tiles as u32 * tile, w_tiles as u32 * tile));
            }
        }

        resolutions
    }

    fn get_max_res_without_distortion(
        image_size: (u32, u32),
        target_size: (u32, u32),
    ) -> (u32, u32) {
        let (orig_h, orig_w) = image_size;
        let (target_h, target_w) = target_size;

        let scale_w = target_w as f64 / orig_w as f64;
        let scale_h = target_h as f64 / orig_h as f64;

        if scale_w < scale_h {
            let new_w = target_w;
            let new_h = (orig_h as f64 * scale_w).floor() as u32;
            (new_h.min(target_h), new_w)
        } else {
            let new_h = target_h;
            let new_w = (orig_w as f64 * scale_h).floor() as u32;
            (new_h, new_w.min(target_w))
        }
    }

    fn get_best_fit(&self, image_size: (u32, u32)) -> (u32, u32) {
        let resolutions = self.find_supported_resolutions();
        let (orig_h, orig_w) = image_size;

        let scales_and_resolutions: Vec<(f64, (u32, u32))> = resolutions
            .iter()
            .map(|&(target_h, target_w)| {
                let scale_w = target_w as f64 / orig_w as f64;
                let scale_h = target_h as f64 / orig_h as f64;
                let scale = scale_w.min(scale_h);
                (scale, (target_h, target_w))
            })
            .collect();

        let upscaling: Vec<_> = scales_and_resolutions
            .iter()
            .filter(|(s, _)| *s >= 1.0)
            .copied()
            .collect();

        let selected_scale = if upscaling.is_empty() {
            scales_and_resolutions
                .iter()
                .filter(|(s, _)| *s < 1.0)
                .map(|(s, _)| *s)
                .fold(f64::NEG_INFINITY, f64::max)
        } else if self.resize_to_max_canvas {
            upscaling
                .iter()
                .map(|(s, _)| *s)
                .fold(f64::NEG_INFINITY, f64::max)
        } else {
            upscaling
                .iter()
                .map(|(s, _)| *s)
                .fold(f64::INFINITY, f64::min)
        };

        let candidates: Vec<_> = scales_and_resolutions
            .iter()
            .filter(|(s, _)| (*s - selected_scale).abs() < 1e-9)
            .map(|(_, res)| *res)
            .collect();

        if candidates.len() > 1 {
            *candidates
                .iter()
                .min_by_key(|(h, w)| h * w)
                .unwrap_or(&candidates[0])
        } else {
            candidates[0]
        }
    }

    fn plan(&self, (orig_w, orig_h): (u32, u32)) -> Plan {
        let image_size = (orig_h, orig_w);
        let tile = self.tile_size;
        let (target_h, target_w) = self.get_best_fit(image_size);

        // Upscaling stops at one tile unless the canvas is to be filled.
        let resize_target = if self.resize_to_max_canvas {
            (target_h, target_w)
        } else {
            (
                target_h.min(orig_h.max(tile)),
                target_w.min(orig_w.max(tile)),
            )
        };
        let (new_h, new_w) = Self::get_max_res_without_distortion(image_size, resize_target);

        Plan {
            resized: (new_w.max(1), new_h.max(1)),
            grid: ((target_h / tile) as usize, (target_w / tile) as usize),
        }
    }

    fn plans(&self, images: &[&DynamicImage]) -> Vec<Plan> {
        images
            .iter()
            .map(|image| self.plan(image.dimensions()))
            .collect()
    }

    /// The reference processor rescales by `1 / 255` and normalizes in `bfloat16`, one rounded step
    /// after another, whatever dtype the engine then casts to.
    fn steps(&self) -> Bf16Steps {
        Bf16Steps {
            factor: 1.0 / 255.0,
            mean: self.mean.map(|mean| mean as f32),
            std: self.std.map(|std| std as f32),
        }
    }

    /// The nearest a `PixelNorm` comes to [`Self::steps`], whose values the wire holds; at the
    /// default mean and std the two are within half a byte step.
    fn norm(&self) -> PixelNorm {
        let tile = self.tile_size as usize;
        PixelNorm {
            scale: 1.0,
            offset: self.mean.map(|mean| mean as f32 * 255.0),
            divisor: self.std.map(|std| std as f32 * 255.0),
            channel_block: tile * tile,
        }
    }

    #[inline(always)]
    fn resized_views<'a>(
        &self,
        image: &'a DynamicImage,
        plan: &Plan,
    ) -> (Cow<'a, [u8]>, Option<Vec<u8>>) {
        let (width, height) = plan.resized;
        let global = (self.tile_size, self.tile_size);
        if image.dimensions() == plan.resized {
            let (_, _, rgb) = transforms::rgb_bytes(image);
            let view = plan.has_global().then(|| {
                execution::on_caller(|| {
                    transforms::resize_bilinear_torch_aa_rgb_bytes(
                        &rgb, width, height, global.0, global.1,
                    )
                })
            });
            (rgb, view)
        } else if plan.has_global() {
            let [resized, view] = resized_rgb(image, [plan.resized, global]);
            (Cow::Owned(resized), Some(view))
        } else {
            let [resized] = resized_rgb(image, [plan.resized]);
            (Cow::Owned(resized), None)
        }
    }

    fn write_image(&self, image: &DynamicImage, plan: &Plan, mut run: impl FnMut(usize, &[u8])) {
        let tile = self.tile_size as usize;
        let (width, height) = plan.resized;
        let (resized, view) = self.resized_views(image, plan);
        let size = (width as usize, height as usize);
        tile_blocks(&resized, size, plan.grid, tile, &mut run);
        if let Cow::Owned(resized) = resized {
            buffer_pool::recycle(resized);
        }
        if let Some(view) = view {
            tile_blocks(&view, (tile, tile), (1, 1), tile, &mut run);
            buffer_pool::recycle(view);
        }
    }

    /// `wire` must be exactly `plan.tiles() * 3 * block_bytes` bytes long.
    #[inline(never)]
    fn write_image_patches(
        &self,
        image: &DynamicImage,
        plan: &Plan,
        block_bytes: usize,
        wire: &mut [u8],
        mut write: impl FnMut(&mut [u8], &[u8], &PatchGrid),
    ) {
        let tile = self.tile_size as usize;
        let (width, height) = plan.resized;
        let size = (width as usize, height as usize);
        let (resized, view) = self.resized_views(image, plan);
        let main_bytes = plan.grid.0 * plan.grid.1 * 3 * block_bytes;
        let (main_dst, global_dst) = wire.split_at_mut(main_bytes);
        let main_layout = PatchGrid {
            image: size,
            grid: (plan.grid.1, plan.grid.0),
            patch: tile,
        };
        write(main_dst, &resized, &main_layout);
        if let Cow::Owned(resized) = resized {
            buffer_pool::recycle(resized);
        }
        if let Some(view) = view {
            let global_layout = PatchGrid {
                image: (tile, tile),
                grid: (1, 1),
                patch: tile,
            };
            write(global_dst, &view, &global_layout);
            buffer_pool::recycle(view);
        }
    }

    #[inline]
    fn write_batch_patches(
        &self,
        images: &[&DynamicImage],
        plans: &[Plan],
        block_bytes: usize,
        wire: &mut [u8],
        mut write: impl FnMut(&mut [u8], &[u8], &PatchGrid),
    ) -> usize {
        let mut written = 0;
        for (image, plan) in images.iter().zip(plans) {
            let image_bytes = plan.tiles() * 3 * block_bytes;
            self.write_image_patches(
                image,
                plan,
                block_bytes,
                &mut wire[written..written + image_bytes],
                &mut write,
            );
            written += image_bytes;
        }
        written
    }

    fn outputs(
        &self,
        images: &[&DynamicImage],
        plans: &[Plan],
        encoder_input: EncoderInput,
    ) -> PreprocessedEncoderInputs {
        let aspect_ratios = plans
            .iter()
            .flat_map(|plan| [plan.grid.0 as i64, plan.grid.1 as i64])
            .collect();
        let mut model_specific = HashMap::new();
        model_specific.insert(
            "aspect_ratios".to_string(),
            ModelSpecificValue::IntTensor {
                data: aspect_ratios,
                shape: vec![images.len(), 2],
            },
        );
        model_specific.insert(
            "patches_per_image".to_string(),
            ModelSpecificValue::int_1d(plans.iter().map(|plan| plan.tiles() as i64).collect()),
        );

        PreprocessedEncoderInputs {
            encoder_input,
            feature_token_counts: plans
                .iter()
                .map(|plan| self.calculate_num_tokens_for_aspect_ratio(plan.grid))
                .collect(),
            item_sizes: images.iter().map(|image| image.dimensions()).collect(),
            model_specific,
        }
    }

    pub(crate) fn calculate_num_tokens_for_aspect_ratio(
        &self,
        aspect_ratio: (usize, usize),
    ) -> usize {
        let (h_tiles, w_tiles) = aspect_ratio;
        let num_tiles = h_tiles * w_tiles;
        let total_tiles = if num_tiles > 1 {
            num_tiles + 1
        } else {
            num_tiles
        };
        total_tiles * self.tokens_per_tile
    }
}

#[derive(Debug, Clone, Copy)]
struct Plan {
    /// Width and height the image is resized to, inside its canvas.
    resized: (u32, u32),
    grid: (usize, usize),
}

impl Plan {
    fn has_global(&self) -> bool {
        self.grid.0 * self.grid.1 > 1
    }

    fn tiles(&self) -> usize {
        self.grid.0 * self.grid.1 + usize::from(self.has_global())
    }
}

// Limits for the exact resizer where `bilinear_torch_aa_trails_generic` holds; the target cap is
// the default canvas, and the two targets are the resized image and its global tile.
const EXACT_RESIZE_MAX_SOURCE_PIXELS: u64 = 8192 * 8192;
const EXACT_RESIZE_MAX_SOURCE_SIDE: u32 = 16_384;
const EXACT_RESIZE_MAX_TARGET_PIXELS: u64 = DEFAULT_MAX_PATCHES as u64 * (TILE_SIZE as u64).pow(2);
const EXACT_RESIZE_MAX_TARGETS: usize = 2;
const _: () = assert!(EXACT_RESIZE_MAX_TARGET_PIXELS == 1_806_336);

#[cfg(test)]
mod resize_path_hits {
    use std::cell::Cell;

    thread_local! {
        pub(super) static EXACT: Cell<usize> = const { Cell::new(0) };
        pub(super) static GENERIC: Cell<usize> = const { Cell::new(0) };
    }
}

fn within_exact_bilinear_limits_shape(
    rgb_or_rgba: bool,
    in_w: u32,
    in_h: u32,
    targets: &[(u32, u32)],
) -> bool {
    rgb_or_rgba
        && in_w > 0
        && in_h > 0
        && in_w <= EXACT_RESIZE_MAX_SOURCE_SIDE
        && in_h <= EXACT_RESIZE_MAX_SOURCE_SIDE
        && u64::from(in_w).saturating_mul(u64::from(in_h)) <= EXACT_RESIZE_MAX_SOURCE_PIXELS
        && !targets.is_empty()
        && targets.len() <= EXACT_RESIZE_MAX_TARGETS
        && targets.iter().all(|&(ow, oh)| {
            ow > 0
                && oh > 0
                && u64::from(ow).saturating_mul(u64::from(oh)) <= EXACT_RESIZE_MAX_TARGET_PIXELS
        })
}

fn use_exact_bilinear_with(
    image: &DynamicImage,
    targets: &[(u32, u32)],
    trails_generic: bool,
) -> bool {
    let (in_w, in_h) = image.dimensions();
    if in_w == 0 || in_h == 0 || targets.is_empty() {
        return false;
    }
    let rgb_or_rgba = matches!(
        image,
        DynamicImage::ImageRgb8(_) | DynamicImage::ImageRgba8(_)
    );
    within_exact_bilinear_limits_shape(rgb_or_rgba, in_w, in_h, targets) || !trails_generic
}

/// Matches torchvision's `uint8` BILINEAR, except that an empty side or target list, and an image
/// outside the fixed limits for which [`transforms::bilinear_torch_aa_trails_generic`] holds (a
/// color image above four megapixels on the AVX2 rows), take the generic resizer.
fn resized_rgb<const N: usize>(image: &DynamicImage, targets: [(u32, u32); N]) -> [Vec<u8>; N] {
    if !use_exact_bilinear_with(
        image,
        &targets,
        transforms::bilinear_torch_aa_trails_generic(image),
    ) {
        #[cfg(test)]
        resize_path_hits::GENERIC.with(|hits| hits.set(hits.get() + 1));
        return targets.map(|(width, height)| {
            match transforms::resize(image, width, height, FilterType::Triangle) {
                DynamicImage::ImageRgb8(rgb) => rgb.into_raw(),
                resized => transforms::rgb_bytes(&resized).2.into_owned(),
            }
        });
    }
    #[cfg(test)]
    resize_path_hits::EXACT.with(|hits| hits.set(hits.get() + 1));
    execution::on_caller(|| transforms::resize_bilinear_torch_aa_image(image, targets))
}

fn tile_blocks(
    rgb: &[u8],
    (width, height): (usize, usize),
    (rows, columns): (usize, usize),
    tile: usize,
    mut run: impl FnMut(usize, &[u8]),
) {
    let splitter = RgbSplitter::detect();
    let block = tile * tile;
    // A pooled buffer: a full tile covers it, a partial one clears its margin.
    let mut bytes = buffer_pool::take(3 * block);
    for tile_y in 0..rows {
        for tile_x in 0..columns {
            let left = (tile_x * tile).min(width);
            let top = (tile_y * tile).min(height);
            let (inside, filled) = ((width - left).min(tile), (height - top).min(tile));
            let (r, rest) = bytes.split_at_mut(block);
            let (g, b) = rest.split_at_mut(block);
            for y in 0..filled {
                let row = &rgb[((top + y) * width + left) * 3..][..inside * 3];
                let at = y * tile..y * tile + inside;
                splitter.split(row, &mut r[at.clone()], &mut g[at.clone()], &mut b[at]);
            }
            if inside < tile || filled < tile {
                clear_tile_margin(&mut bytes, tile, inside, filled);
            }
            for (channel, of_channel) in bytes.chunks_exact(block).enumerate() {
                run(channel, of_channel);
            }
        }
    }
    buffer_pool::recycle(bytes);
}

/// Zeroes only the uncovered right columns and bottom rows of a partial tile
/// buffer after the covered `inside` x `filled` pixels have been split.
#[cold]
#[inline(never)]
fn clear_tile_margin(bytes: &mut [u8], tile: usize, inside: usize, filled: usize) {
    let block = tile * tile;
    if inside == 0 || filled == 0 {
        bytes.fill(0);
        return;
    }
    for plane in bytes.chunks_exact_mut(block) {
        if inside < tile {
            for row in plane[..filled * tile].chunks_exact_mut(tile) {
                row[inside..].fill(0);
            }
        }
        if filled < tile {
            plane[filled * tile..].fill(0);
        }
    }
}

/// The model's processor tests `resize_to_max_canvas` by Python truth, so a string or a number
/// there fills the canvas as `true` does.
fn python_truth(value: &serde_json::Value) -> bool {
    use serde_json::Value;
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64() != Some(0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(fields) => !fields.is_empty(),
    }
}

fn refused(reason: impl std::fmt::Display) -> TransformError {
    TransformError::ReserveRefused(format!("cannot reserve Llama 4 patch output: {reason}"))
}

fn output_len(factors: &[usize]) -> Result<usize, TransformError> {
    factors
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .ok_or_else(|| refused("its size overflows usize"))
}

impl VisionPreProcessor for Llama4VisionProcessor {
    fn default_mean(&self) -> [f64; 3] {
        self.mean
    }

    fn default_std(&self) -> [f64; 3] {
        self.std
    }

    fn preprocess(
        &self,
        images: &[&DynamicImage],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        TransformError::if_empty(images)?;

        let plans = self.plans(images);
        let tile = self.tile_size as usize;
        let tiles: usize = plans.iter().map(Plan::tiles).sum();
        let table = self.steps().table_f32();
        // Every image's tiles land in the one buffer the engine reads:
        // [total_tiles, C, H, W], no batch dimension, no zero-padding.
        let mut data =
            scratch::try_take_f32_cap(output_len(&[tiles, 3, tile, tile])?).map_err(refused)?;
        for (image, plan) in images.iter().zip(&plans) {
            self.write_image(image, plan, |channel, bytes| {
                let table = &table[channel];
                data.extend(bytes.iter().map(|&byte| table[usize::from(byte)]));
            });
        }

        let encoder_input = Array4::from_shape_vec((tiles, 3, tile, tile), data)
            .map_err(|e| TransformError::ShapeError(format!("Failed to shape tiles: {e}")))?;
        Ok(self.outputs(images, &plans, encoder_input.into()))
    }

    fn preprocess_wire(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        enum Road {
            #[cfg(all(
                target_arch = "x86_64",
                not(all(target_feature = "avx2", target_feature = "f16c"))
            ))]
            F16(StepsF16Formula),
            Steps(StepsWriter),
        }

        let steps = self.steps();
        #[cfg(all(
            target_arch = "x86_64",
            not(all(target_feature = "avx2", target_feature = "f16c"))
        ))]
        let road = match (dtype == EncoderDtype::Float16)
            .then(|| self.f16_road.get_or_init(&steps))
            .flatten()
        {
            Some(formula) => Road::F16(formula),
            None => Road::Steps(StepsWriter::new(&steps, dtype)?),
        };
        #[cfg(not(all(
            target_arch = "x86_64",
            not(all(target_feature = "avx2", target_feature = "f16c"))
        )))]
        let road = Road::Steps(StepsWriter::new(&steps, dtype)?);

        if images.is_empty() {
            return Some(Err(TransformError::EmptyBatch));
        }

        let plans = self.plans(images);
        let tile = self.tile_size as usize;
        let tiles: usize = plans.iter().map(Plan::tiles).sum();
        let element_size = match &road {
            #[cfg(all(
                target_arch = "x86_64",
                not(all(target_feature = "avx2", target_feature = "f16c"))
            ))]
            Road::F16(_) => 2,
            Road::Steps(writer) => writer.element_size(),
        };
        // A pooled buffer: its bytes are a previous request's until the tiles
        // are written, and the tiles cover it.
        let reserved = output_len(&[tile, tile, element_size]).and_then(|block_bytes| {
            let len = output_len(&[tiles, 3, block_bytes])?;
            Ok((block_bytes, buffer_pool::try_take(len).map_err(refused)?))
        });
        let (block_bytes, mut wire) = match reserved {
            Ok(reserved) => reserved,
            Err(error) => return Some(Err(error)),
        };
        let written = match &road {
            #[cfg(all(
                target_arch = "x86_64",
                not(all(target_feature = "avx2", target_feature = "f16c"))
            ))]
            Road::F16(formula) => self.write_batch_patches(
                images,
                &plans,
                block_bytes,
                &mut wire,
                |dst, rgb, layout| {
                    formula.write_patches(dst, rgb, layout);
                },
            ),
            Road::Steps(writer) => {
                if let Some(patch_writer) = writer.patch_writer() {
                    self.write_batch_patches(
                        images,
                        &plans,
                        block_bytes,
                        &mut wire,
                        |dst, rgb, layout| {
                            patch_writer.write_patches(dst, rgb, layout);
                        },
                    )
                } else if let Some(patch_writer) = writer.f32_patch_writer() {
                    self.write_batch_patches(
                        images,
                        &plans,
                        block_bytes,
                        &mut wire,
                        |dst, rgb, layout| {
                            patch_writer.write_patches(dst, rgb, layout);
                        },
                    )
                } else {
                    let mut written = 0;
                    for (image, plan) in images.iter().zip(&plans) {
                        self.write_image(image, plan, |channel, bytes| {
                            writer.write_run(
                                &mut wire[written..written + block_bytes],
                                bytes,
                                channel,
                            );
                            written += block_bytes;
                        });
                    }
                    written
                }
            }
        };
        debug_assert_eq!(written, wire.len(), "the tiles cover the wire");

        Some(
            EncoderInput::wire(wire, dtype, vec![tiles, 3, tile, tile], self.norm())
                .map(|encoder_input| self.outputs(images, &plans, encoder_input))
                .map_err(TransformError::ShapeError),
        )
    }

    fn calculate_num_tokens(&self, width: u32, height: u32) -> Result<usize, TransformError> {
        let image_size = (height, width);
        let target_size = self.get_best_fit(image_size);

        let tile = self.tile_size as usize;
        let num_tiles_h = target_size.0 as usize / tile;
        let num_tiles_w = target_size.1 as usize / tile;

        Ok(self.calculate_num_tokens_for_aspect_ratio((num_tiles_h, num_tiles_w)))
    }

    fn model_name(&self) -> &'static str {
        "llama4-vision"
    }

    fn get_processed_size(&self) -> Option<(u32, u32)> {
        None
    }
}

#[cfg(test)]
mod tests {
    use image::{GrayImage, Rgb, RgbaImage};

    use super::*;
    use crate::test_support::{assert_same_bytes, create_test_image, lcg_bytes, lcg_rgb_image};

    #[test]
    fn test_llama4_vision_processor_default() {
        let processor = Llama4VisionProcessor::new();
        assert_eq!(processor.tile_size, TILE_SIZE);
        assert_eq!(processor.max_patches, DEFAULT_MAX_PATCHES);
        assert_eq!(processor.mean, LLAMA4_MEAN);
        assert_eq!(processor.std, LLAMA4_STD);
    }

    #[test]
    fn test_get_factors() {
        let factors = Llama4VisionProcessor::get_factors(12);
        assert!(factors.contains(&1));
        assert!(factors.contains(&2));
        assert!(factors.contains(&3));
        assert!(factors.contains(&4));
        assert!(factors.contains(&6));
        assert!(factors.contains(&12));
        assert_eq!(factors.len(), 6);
    }

    #[test]
    fn test_find_supported_resolutions() {
        let processor = Llama4VisionProcessor {
            max_patches: 4,
            ..Llama4VisionProcessor::new()
        };
        let resolutions = processor.find_supported_resolutions();

        let expected: Vec<(u32, u32)> = vec![
            (336, 336),  // 1x1
            (336, 672),  // 1x2
            (672, 336),  // 2x1
            (336, 1008), // 1x3
            (1008, 336), // 3x1
            (672, 672),  // 2x2
            (336, 1344), // 1x4
            (1344, 336), // 4x1
        ];

        for exp in expected {
            assert!(
                resolutions.contains(&exp),
                "Expected resolution {exp:?} not found"
            );
        }
    }

    #[test]
    fn test_get_best_fit_square() {
        let processor = Llama4VisionProcessor::new();
        let best = processor.get_best_fit((500, 500));
        assert!(best.0 == best.1 || (best.0 as i32 - best.1 as i32).abs() <= 336);
    }

    #[test]
    fn test_get_best_fit_wide() {
        let processor = Llama4VisionProcessor::new();
        let best = processor.get_best_fit((300, 900));
        assert!(best.1 >= best.0);
    }

    #[test]
    fn test_get_best_fit_tall() {
        let processor = Llama4VisionProcessor::new();
        let best = processor.get_best_fit((900, 300));
        assert!(best.0 >= best.1);
    }

    #[test]
    fn test_preprocess_square_image() {
        let processor = Llama4VisionProcessor::new();

        let image = create_test_image(500, 500, Rgb([128, 128, 128]));
        let result = processor.preprocess(&[&image]).unwrap();

        assert_eq!(result.encoder_input.ndim(), 4);
        assert_eq!(result.feature_token_counts.len(), 1);
        assert!(result.feature_token_counts[0] > 0);

        let flat = result.encoder_input_flat();
        assert!(flat.iter().all(|&v| (-1.5..=1.5).contains(&v)));
    }

    #[test]
    fn test_preprocess_wide_image() {
        let processor = Llama4VisionProcessor::new();

        let image = create_test_image(1000, 300, Rgb([128, 128, 128]));
        let result = processor.preprocess(&[&image]).unwrap();

        assert_eq!(result.encoder_input.ndim(), 4);
        assert_eq!(result.feature_token_counts.len(), 1);
        let aspect_ratios = result.model_specific.get("aspect_ratios").unwrap();
        if let ModelSpecificValue::IntTensor { data, .. } = aspect_ratios {
            let h_tiles = data[0];
            let w_tiles = data[1];
            assert!(w_tiles >= h_tiles);
        }
    }

    #[test]
    fn test_preprocess_multiple_images() {
        let processor = Llama4VisionProcessor::new();

        let images = [
            create_test_image(500, 500, Rgb([100, 100, 100])),
            create_test_image(800, 400, Rgb([150, 150, 150])),
        ];

        let result = processor
            .preprocess(&images.iter().collect::<Vec<_>>())
            .unwrap();

        assert_eq!(result.encoder_input.ndim(), 4);
        assert_eq!(result.feature_token_counts.len(), 2);
        assert_eq!(result.item_sizes.len(), 2);
        assert!(result.encoder_input.shape()[0] >= 2);
    }

    #[test]
    fn test_global_tile_added_for_multiple_tiles() {
        let processor = Llama4VisionProcessor::new();

        let image = create_test_image(1000, 1000, Rgb([128, 128, 128]));
        let result = processor.preprocess(&[&image]).unwrap();

        let aspect_ratios = result.model_specific.get("aspect_ratios").unwrap();
        if let ModelSpecificValue::IntTensor { data, .. } = aspect_ratios {
            let h_tiles = data[0] as usize;
            let w_tiles = data[1] as usize;
            let num_tiles = h_tiles * w_tiles;

            if num_tiles > 1 {
                let shape = result.encoder_input.shape();
                assert_eq!(shape[0], num_tiles + 1);
            }
        }
    }

    #[test]
    fn test_model_name() {
        let processor = Llama4VisionProcessor::new();
        assert_eq!(processor.model_name(), "llama4-vision");
    }

    #[test]
    fn test_normalization_values() {
        let processor = Llama4VisionProcessor::new();
        assert_eq!(processor.default_mean(), [0.5, 0.5, 0.5]);
        assert_eq!(processor.default_std(), [0.5, 0.5, 0.5]);
    }

    #[test]
    fn test_token_count_calculation() {
        let processor = Llama4VisionProcessor::new();
        assert_eq!(processor.calculate_num_tokens_for_aspect_ratio((1, 1)), 144);
        assert_eq!(processor.calculate_num_tokens_for_aspect_ratio((2, 2)), 720);
        assert_eq!(processor.calculate_num_tokens_for_aspect_ratio((1, 2)), 432);
    }

    #[test]
    fn an_empty_batch_is_refused_as_empty_batch() {
        let processor = Llama4VisionProcessor::new();
        let result = processor.preprocess(&[]);
        assert!(matches!(result, Err(TransformError::EmptyBatch)));
        assert!(matches!(
            processor.preprocess_wire(&[], EncoderDtype::BFloat16),
            Some(Err(TransformError::EmptyBatch))
        ));
    }

    #[test]
    fn the_wire_equals_the_two_pass_bytes() {
        let processor = Llama4VisionProcessor::new();
        let image = |width, height| {
            DynamicImage::ImageRgb8(image::RgbImage::from_fn(width, height, |x, y| {
                Rgb([(x % 251) as u8, (y % 241) as u8, ((x + y) % 239) as u8])
            }))
        };
        let images = [image(1024, 768), image(672, 336), image(200, 300)];
        let refs: Vec<&DynamicImage> = images.iter().collect();
        let two_pass = processor.preprocess(&refs).unwrap();
        for dtype in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float16,
            EncoderDtype::Float32,
        ] {
            let wire = processor.preprocess_wire(&refs, dtype).unwrap().unwrap();
            assert_eq!(wire.encoder_input.shape(), two_pass.encoder_input.shape());
            assert!(
                wire.encoder_input.write_as(dtype) == two_pass.encoder_input.write_as(dtype),
                "{dtype}: the one-pass wire differs from the two-pass bytes"
            );
            assert_eq!(wire.feature_token_counts, two_pass.feature_token_counts);
            for (key, value) in &two_pass.model_specific {
                assert_eq!(
                    format!("{:?}", wire.model_specific[key]),
                    format!("{value:?}")
                );
            }
        }
    }

    #[cfg(all(
        target_arch = "x86_64",
        not(all(target_feature = "avx2", target_feature = "f16c"))
    ))]
    thread_local! {
        pub(super) static F16_VERDICT_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    #[test]
    fn float16_wire_matches_oracle_across_planner_grids_and_dirty_pool() {
        use crate::{
            encoder_inputs::f16c_kernel_runs,
            pixel_convert::tests::{f16_oracle, steps_f16_probe},
        };

        let make_img = |w: u32, h: u32| {
            DynamicImage::ImageRgb8(image::RgbImage::from_fn(w, h, |x, y| {
                Rgb([
                    ((x * 13 + y * 7) % 256) as u8,
                    ((x * 5 + y * 17) % 256) as u8,
                    ((x * 19 + y * 3) % 256) as u8,
                ])
            }))
        };
        let processor = Llama4VisionProcessor {
            tile_size: 28,
            max_patches: 6,
            ..Llama4VisionProcessor::new()
        };
        let expect_formula = f16c_kernel_runs();

        let mut seen_grids = HashSet::new();
        #[cfg(all(
            target_arch = "x86_64",
            not(all(target_feature = "avx2", target_feature = "f16c"))
        ))]
        let verdict_before = F16_VERDICT_CALLS.with(std::cell::Cell::get);
        for (w, h) in [
            (20u32, 20u32),
            (28, 28),
            (50, 28),
            (28, 50),
            (50, 50),
            (80, 28),
            (28, 80),
            (80, 50),
            (50, 80),
            (110, 28),
            (28, 110),
            (140, 28),
            (28, 140),
            (168, 28),
            (28, 168),
        ] {
            let img = make_img(w, h);
            let plan = processor.plan((w, h));
            seen_grids.insert((plan.grid, plan.has_global()));
            let two_pass = processor.preprocess(&[&img]).unwrap();
            let oracle = f16_oracle(&two_pass.encoder_input);
            assert_eq!(
                two_pass.encoder_input.write_as(EncoderDtype::Float16),
                oracle,
                "{w}x{h}: two-pass write_as(Float16) mismatch"
            );
            let hits_before = steps_f16_probe::count();
            let wire =
                execution::on_caller(|| processor.preprocess_wire(&[&img], EncoderDtype::Float16))
                    .unwrap()
                    .unwrap();
            let hits = steps_f16_probe::count() - hits_before;
            let expected_calls = 1 + usize::from(plan.has_global());
            assert_eq!(
                hits,
                if expect_formula { expected_calls } else { 0 },
                "{w}x{h} grid={:?}: formula hit count",
                plan.grid
            );
            assert_eq!(
                wire.encoder_input.pixel_norm(),
                Some(processor.norm()),
                "{w}x{h} grid={:?}: pixel_norm mismatch",
                plan.grid
            );
            assert_eq!(
                wire.encoder_input.write_as(EncoderDtype::Float16),
                oracle,
                "{w}x{h} grid={:?}: float16 wire mismatch",
                plan.grid
            );
        }
        assert!(
            seen_grids.contains(&((1, 1), false)) && seen_grids.len() >= 10,
            "planner must hit 1x1 without global and multi-tile grids with global: {seen_grids:?}"
        );
        #[cfg(all(
            target_arch = "x86_64",
            not(all(target_feature = "avx2", target_feature = "f16c"))
        ))]
        {
            assert_eq!(
                F16_VERDICT_CALLS.with(std::cell::Cell::get) - verdict_before,
                1,
                "repeated requests on one processor must evaluate verdict once"
            );
            let cloned = processor.clone();
            let img = make_img(28, 28);
            let _ = cloned
                .preprocess_wire(&[&img], EncoderDtype::Float16)
                .unwrap()
                .unwrap();
            assert_eq!(
                F16_VERDICT_CALLS.with(std::cell::Cell::get) - verdict_before,
                2,
                "cloning processor must reset cached verdict"
            );
        }
        // Full 336x336 tiles cross buffer_pool::SMALLEST so 0xA5 buffers genuinely enter the pool.
        static DIRTY_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        let full_proc = Llama4VisionProcessor::new();
        for (w, h) in [(200u32, 300u32), (300, 200), (500, 200)] {
            let img = make_img(w, h);
            let plan = full_proc.plan((w, h));
            let dirty_len = plan.tiles() * 3 * TILE_SIZE as usize * TILE_SIZE as usize * 2;
            assert!(
                dirty_len >= buffer_pool::SMALLEST,
                "{w}x{h}: must enter buffer_pool"
            );
            let expected_cap = dirty_len.next_power_of_two();
            let two_pass = full_proc.preprocess(&[&img]).unwrap();
            let oracle = f16_oracle(&two_pass.encoder_input);
            buffer_pool::with_pool(&DIRTY_POOL, || {
                let mut dirty = buffer_pool::take(dirty_len);
                dirty.fill(0xA5);
                let dirty_ptr = dirty.as_ptr();
                buffer_pool::recycle(dirty);
                assert_eq!(
                    DIRTY_POOL.held(),
                    expected_cap,
                    "{w}x{h}: 0xA5 buffer not pooled"
                );
                assert_eq!(
                    DIRTY_POOL.trim_if_quiet(),
                    0,
                    "{w}x{h}: stage 0xA5 buffer in aside"
                );
                let hits_before = steps_f16_probe::count();
                let wire = execution::on_caller(|| {
                    full_proc.preprocess_wire(&[&img], EncoderDtype::Float16)
                })
                .unwrap()
                .unwrap();
                assert_eq!(
                    DIRTY_POOL.trim_if_quiet(),
                    0,
                    "{w}x{h}: preprocess_wire must pop the {expected_cap}-byte 0xA5 slot from aside (held={})",
                    DIRTY_POOL.held()
                );
                if !plan.has_global() {
                    let tile_cap = buffer_pool::allocation_capacity(
                        TILE_SIZE as usize * TILE_SIZE as usize * 3,
                    );
                    let expected_scratch = if cfg!(target_arch = "x86_64") {
                        2 * buffer_pool::SMALLEST + if expect_formula { 0 } else { tile_cap }
                    } else if expect_formula {
                        0
                    } else {
                        tile_cap
                    };
                    assert_eq!(
                        DIRTY_POOL.held(),
                        expected_scratch,
                        "{w}x{h}: scratch held after wire took {expected_cap}-byte 0xA5 slot"
                    );
                }
                match &wire.encoder_input {
                    EncoderInput::Wire { bytes, .. } => assert_eq!(
                        bytes.as_ptr(),
                        dirty_ptr,
                        "{w}x{h}: wire must reuse the 0xA5-poisoned pooled buffer"
                    ),
                    other => panic!("{w}x{h}: expected EncoderInput::Wire, got {other:?}"),
                }
                let expected_calls = 1 + usize::from(plan.has_global());
                assert_eq!(
                    steps_f16_probe::count() - hits_before,
                    if expect_formula { expected_calls } else { 0 },
                    "{w}x{h}: pooled formula hit count"
                );
                assert_eq!(
                    wire.encoder_input.pixel_norm(),
                    Some(full_proc.norm()),
                    "{w}x{h}: pooled pixel_norm mismatch"
                );
                let joined =
                    EncoderInput::concat(&[&wire.encoder_input, &wire.encoder_input]).unwrap();
                assert_eq!(
                    joined.pixel_norm(),
                    Some(full_proc.norm()),
                    "{w}x{h}: concat pixel_norm mismatch"
                );
                assert_eq!(
                    wire.encoder_input.write_as(EncoderDtype::Float16),
                    oracle,
                    "{w}x{h}: dirty pooled float16 wire mismatch"
                );
                drop(wire);
                let overflow_proc = Llama4VisionProcessor {
                    tile_size: u32::MAX,
                    max_patches: 1,
                    ..Llama4VisionProcessor::new()
                };
                let held_before = DIRTY_POOL.held();
                let bf16_err = overflow_proc
                    .preprocess_wire(&[&img], EncoderDtype::BFloat16)
                    .unwrap()
                    .unwrap_err();
                let f16_err = overflow_proc
                    .preprocess_wire(&[&img], EncoderDtype::Float16)
                    .unwrap()
                    .unwrap_err();
                assert_eq!(
                    format!("{f16_err:?}"),
                    format!("{bf16_err:?}"),
                    "{w}x{h}: overflow refusal must match BFloat16 in kind and text"
                );
                assert_eq!(
                    DIRTY_POOL.held(),
                    held_before,
                    "{w}x{h}: overflow refusal must not take pooled buffer"
                );
                let _ = DIRTY_POOL.trim_if_quiet() + DIRTY_POOL.trim_if_quiet();
            });
        }
        assert!(matches!(
            processor.preprocess_wire(&[], EncoderDtype::Float16),
            Some(Err(TransformError::EmptyBatch))
        ));
    }

    #[test]
    fn float16_wire_key_fields_and_non_reproducing_fallback() {
        use crate::pixel_convert::tests::{f16_oracle, steps_f16_probe};

        #[cfg(all(
            target_arch = "x86_64",
            not(all(target_feature = "avx2", target_feature = "f16c"))
        ))]
        {
            let base_steps = Llama4VisionProcessor::new().steps();
            let primed = Llama4F16Road::default();
            assert_eq!(
                primed.get_or_init(&base_steps).is_some(),
                crate::encoder_inputs::f16c_kernel_runs()
            );
            let single_field_changes = [
                Bf16Steps {
                    factor: 1.0 / 127.0,
                    ..base_steps
                },
                Bf16Steps {
                    mean: [0.25, base_steps.mean[1], base_steps.mean[2]],
                    ..base_steps
                },
                Bf16Steps {
                    mean: [base_steps.mean[0], 0.25, base_steps.mean[2]],
                    ..base_steps
                },
                Bf16Steps {
                    mean: [base_steps.mean[0], base_steps.mean[1], 0.25],
                    ..base_steps
                },
                Bf16Steps {
                    std: [0.25, base_steps.std[1], base_steps.std[2]],
                    ..base_steps
                },
                Bf16Steps {
                    std: [base_steps.std[0], 0.25, base_steps.std[2]],
                    ..base_steps
                },
                Bf16Steps {
                    std: [base_steps.std[0], base_steps.std[1], 0.25],
                    ..base_steps
                },
            ];
            for (field_idx, other) in single_field_changes.iter().enumerate() {
                assert!(
                    primed.get_or_init(other).is_none(),
                    "StepsF16Key field {field_idx} mismatch must decline cached formula"
                );
            }
        }

        let imagenet = Llama4VisionProcessor {
            tile_size: 28,
            max_patches: 4,
            mean: [0.485, 0.456, 0.406],
            std: [0.229, 0.224, 0.225],
            ..Llama4VisionProcessor::new()
        };
        let img = DynamicImage::ImageRgb8(image::RgbImage::from_fn(50, 40, |x, y| {
            Rgb([
                ((x * 13 + y * 7) % 256) as u8,
                ((x * 5 + y * 17) % 256) as u8,
                ((x * 19 + y * 3) % 256) as u8,
            ])
        }));
        let two_pass = imagenet.preprocess(&[&img]).unwrap();
        let oracle = f16_oracle(&two_pass.encoder_input);
        #[cfg(all(
            target_arch = "x86_64",
            not(all(target_feature = "avx2", target_feature = "f16c"))
        ))]
        let verdict_before = F16_VERDICT_CALLS.with(std::cell::Cell::get);
        for other_dtype in [EncoderDtype::BFloat16, EncoderDtype::Float32] {
            let _ = imagenet
                .preprocess_wire(&[&img], other_dtype)
                .unwrap()
                .unwrap();
        }
        #[cfg(all(
            target_arch = "x86_64",
            not(all(target_feature = "avx2", target_feature = "f16c"))
        ))]
        assert_eq!(
            F16_VERDICT_CALLS.with(std::cell::Cell::get) - verdict_before,
            0,
            "non-float16 wires must not evaluate float16 verdict"
        );
        let hits_before = steps_f16_probe::count();
        for call in 0..2 {
            let wire =
                execution::on_caller(|| imagenet.preprocess_wire(&[&img], EncoderDtype::Float16))
                    .unwrap()
                    .unwrap();
            assert_eq!(
                steps_f16_probe::count() - hits_before,
                0,
                "call {call}: non-reproducing norm must not run StepsF16Formula"
            );
            assert_eq!(
                wire.encoder_input.pixel_norm(),
                Some(imagenet.norm()),
                "call {call}: non-reproducing norm pixel_norm mismatch"
            );
            assert_eq!(
                wire.encoder_input.write_as(EncoderDtype::Float16),
                oracle,
                "call {call}: non-reproducing norm float16 wire mismatch"
            );
        }
        #[cfg(all(
            target_arch = "x86_64",
            not(all(target_feature = "avx2", target_feature = "f16c"))
        ))]
        assert_eq!(
            F16_VERDICT_CALLS.with(std::cell::Cell::get) - verdict_before,
            1,
            "declined verdict must be cached across repeated float16 requests"
        );
    }

    fn tile_bytes(image: &DynamicImage) -> Vec<u8> {
        tile_bytes_within(image, DEFAULT_MAX_PATCHES)
    }

    fn tile_bytes_within(image: &DynamicImage, max_patches: usize) -> Vec<u8> {
        let processor = Llama4VisionProcessor {
            tile_size: 8,
            max_patches,
            ..Llama4VisionProcessor::new()
        };
        let mut bytes = Vec::new();
        let plan = processor.plan(image.dimensions());
        processor.write_image(image, &plan, |_, channel| bytes.extend_from_slice(channel));
        bytes
    }

    #[test]
    fn a_resized_image_holds_the_reference_bytes() {
        let scaled_up: [u8; 192] = [
            68, 174, 153, 17, 42, 20, 64, 162, 123, 137, 153, 165, 158, 140, 147, 170, 116, 87, 87,
            128, 198, 161, 141, 154, 123, 87, 49, 41, 151, 111, 107, 159, 209, 166, 115, 72, 63,
            68, 125, 216, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            50, 162, 174, 91, 148, 215, 190, 91, 93, 114, 98, 69, 179, 227, 203, 133, 117, 117,
            103, 97, 213, 206, 148, 78, 141, 127, 129, 156, 222, 154, 95, 74, 187, 95, 104, 209,
            196, 97, 113, 237, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 84, 63, 114, 221, 223, 90, 31, 66, 174, 95, 105, 201, 217, 166, 130, 125, 199, 113,
            119, 212, 197, 194, 167, 122, 147, 130, 159, 217, 173, 161, 133, 92, 58, 164, 214, 186,
            160, 95, 69, 86, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0,
        ];
        let wide_global_view: [u8; 192] = [
            107, 111, 83, 54, 182, 186, 193, 90, 141, 142, 140, 129, 163, 93, 134, 118, 143, 195,
            145, 141, 113, 82, 138, 125, 154, 152, 177, 176, 131, 91, 122, 130, 155, 124, 145, 181,
            155, 143, 116, 122, 134, 159, 120, 165, 164, 179, 107, 89, 134, 163, 216, 183, 197,
            134, 76, 74, 223, 126, 143, 113, 162, 194, 174, 178, 180, 82, 186, 191, 82, 145, 73,
            41, 118, 132, 152, 106, 157, 134, 71, 64, 162, 193, 120, 138, 169, 145, 162, 163, 194,
            195, 144, 131, 110, 116, 156, 183, 144, 159, 173, 83, 99, 120, 124, 149, 109, 130, 175,
            77, 148, 120, 119, 132, 155, 106, 163, 134, 175, 71, 100, 152, 6, 38, 112, 130, 208,
            242, 129, 189, 128, 126, 90, 104, 126, 77, 119, 235, 114, 84, 88, 127, 64, 118, 171,
            227, 123, 39, 95, 94, 64, 120, 137, 94, 151, 50, 86, 128, 63, 117, 97, 132, 165, 96,
            110, 125, 50, 84, 94, 195, 133, 128, 146, 85, 64, 71, 126, 152, 68, 114, 132, 113, 117,
            138, 147, 105, 63, 53, 151, 87, 138, 143, 75, 167,
        ];
        let tall_global_view: [u8; 192] = [
            76, 18, 128, 170, 131, 113, 161, 180, 159, 143, 144, 156, 172, 163, 111, 80, 148, 142,
            96, 121, 181, 182, 117, 138, 131, 128, 81, 59, 138, 227, 173, 79, 74, 106, 113, 92,
            129, 197, 191, 145, 139, 154, 181, 139, 148, 189, 148, 187, 167, 104, 162, 156, 134,
            135, 124, 152, 54, 41, 108, 184, 159, 67, 51, 114, 129, 100, 159, 205, 189, 135, 121,
            213, 167, 110, 116, 87, 84, 91, 48, 133, 162, 102, 149, 111, 104, 126, 69, 131, 144,
            85, 98, 68, 53, 84, 100, 92, 142, 152, 171, 139, 105, 116, 141, 130, 155, 107, 124,
            167, 183, 164, 142, 157, 156, 126, 133, 166, 148, 104, 123, 162, 124, 164, 163, 130,
            111, 90, 33, 32, 104, 165, 173, 148, 107, 93, 144, 191, 71, 171, 196, 128, 86, 123,
            171, 194, 148, 148, 162, 169, 124, 105, 198, 223, 168, 154, 123, 153, 193, 174, 109,
            110, 104, 155, 133, 153, 173, 121, 53, 152, 62, 135, 110, 127, 113, 51, 58, 165, 109,
            123, 145, 101, 107, 149, 127, 222, 132, 196, 144, 120, 162, 186, 127, 107,
        ];
        assert_same_bytes(
            &tile_bytes(&lcg_rgb_image(6, 4, 21)),
            &scaled_up,
            "6x4 scaled up to 8x5",
        );
        let wide = tile_bytes(&lcg_rgb_image(13, 7, 22));
        assert_same_bytes(
            &wide[wide.len() - 192..],
            &wide_global_view,
            "the global view of 13x7",
        );
        let tall = tile_bytes(&lcg_rgb_image(7, 13, 25));
        assert_same_bytes(
            &tall[tall.len() - 192..],
            &tall_global_view,
            "the global view of 7x13",
        );
    }

    #[test]
    fn an_image_scaled_down_into_two_tiles_holds_the_reference_bytes() {
        let tiles_and_global_view: [u8; 576] = [
            156, 165, 145, 133, 144, 135, 126, 129, 105, 97, 124, 125, 100, 109, 103, 153, 141,
            152, 141, 121, 94, 115, 115, 127, 143, 123, 127, 134, 136, 132, 133, 92, 149, 149, 116,
            151, 144, 167, 154, 116, 159, 156, 131, 144, 172, 165, 152, 132, 126, 149, 119, 116,
            115, 137, 140, 153, 135, 128, 102, 117, 163, 121, 125, 142, 102, 107, 96, 139, 137,
            129, 143, 134, 86, 102, 117, 127, 148, 120, 136, 108, 140, 144, 146, 141, 152, 136,
            120, 125, 110, 147, 136, 149, 153, 137, 133, 102, 121, 153, 124, 154, 145, 104, 140,
            131, 139, 148, 114, 104, 116, 102, 103, 144, 120, 125, 114, 95, 133, 135, 109, 127,
            119, 129, 131, 109, 151, 127, 119, 113, 92, 112, 133, 154, 109, 124, 148, 121, 150,
            140, 129, 108, 96, 118, 115, 116, 122, 108, 123, 151, 123, 115, 151, 123, 99, 111, 110,
            112, 125, 110, 110, 128, 113, 135, 85, 119, 135, 144, 116, 146, 141, 136, 137, 126,
            123, 131, 107, 134, 118, 156, 148, 148, 115, 137, 124, 128, 154, 154, 111, 127, 168,
            163, 126, 140, 148, 98, 107, 106, 123, 170, 0, 0, 144, 105, 111, 134, 121, 117, 0, 0,
            146, 131, 118, 111, 104, 99, 0, 0, 107, 108, 149, 132, 136, 115, 0, 0, 108, 93, 120,
            71, 121, 152, 0, 0, 106, 118, 136, 103, 115, 149, 0, 0, 114, 89, 101, 98, 102, 139, 0,
            0, 123, 128, 102, 138, 148, 126, 0, 0, 111, 93, 122, 137, 139, 138, 0, 0, 92, 109, 133,
            117, 107, 144, 0, 0, 98, 108, 135, 119, 145, 111, 0, 0, 124, 145, 161, 119, 116, 141,
            0, 0, 112, 140, 126, 136, 119, 98, 0, 0, 136, 108, 116, 139, 123, 124, 0, 0, 115, 103,
            97, 140, 146, 148, 0, 0, 132, 116, 104, 165, 116, 150, 0, 0, 129, 138, 148, 149, 126,
            142, 0, 0, 109, 136, 129, 123, 147, 150, 0, 0, 127, 112, 77, 102, 125, 129, 0, 0, 151,
            137, 114, 100, 104, 94, 0, 0, 149, 140, 124, 131, 137, 105, 0, 0, 103, 92, 116, 149,
            123, 127, 0, 0, 92, 102, 111, 139, 117, 128, 0, 0, 102, 118, 137, 139, 127, 135, 0, 0,
            162, 143, 139, 132, 135, 109, 109, 147, 103, 121, 109, 108, 147, 111, 126, 117, 149,
            136, 105, 116, 134, 128, 112, 102, 136, 126, 134, 132, 101, 118, 139, 125, 148, 131,
            150, 157, 114, 103, 95, 133, 156, 137, 165, 155, 123, 121, 114, 132, 139, 123, 118,
            140, 136, 95, 98, 123, 132, 109, 143, 126, 135, 118, 127, 140, 104, 109, 137, 137, 123,
            105, 134, 136, 93, 117, 138, 129, 102, 114, 120, 125, 140, 144, 147, 126, 115, 112,
            126, 131, 126, 142, 151, 132, 113, 147, 129, 130, 134, 138, 140, 124, 125, 130, 131,
            108, 145, 114, 112, 103, 140, 112, 133, 121, 125, 109, 124, 120, 122, 102, 130, 145,
            124, 125, 136, 121, 120, 116, 141, 133, 100, 137, 125, 133, 129, 139, 145, 133, 145,
            126, 102, 116, 113, 129, 129, 146, 112, 130, 129, 132, 127, 105, 100, 124, 102, 112,
            121, 108, 138, 134, 103, 101, 121, 101, 137, 127, 144, 138, 130, 119, 141, 133, 128,
            118, 117, 100, 137, 124, 137, 150, 129, 129, 112, 102, 128, 123, 152, 122, 157, 143,
            123, 119, 137, 130,
        ];
        assert_same_bytes(
            &tile_bytes_within(&lcg_rgb_image(37, 21, 43), 2),
            &tiles_and_global_view,
            "37x21 scaled down to 14x8 in two tiles",
        );
    }

    #[test]
    fn an_image_with_alpha_is_resized_as_its_rgb_bytes() {
        let scaled_up: [u8; 192] = [
            234, 207, 174, 182, 150, 78, 140, 194, 164, 125, 80, 136, 149, 121, 146, 167, 143, 112,
            77, 136, 160, 149, 141, 136, 179, 173, 167, 182, 177, 152, 127, 110, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 41,
            100, 177, 223, 238, 236, 233, 17, 85, 172, 148, 166, 225, 182, 144, 24, 99, 188, 105,
            109, 200, 151, 105, 21, 77, 142, 62, 72, 172, 152, 128, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 71, 74, 83, 143, 126,
            31, 36, 47, 44, 93, 152, 102, 73, 65, 61, 58, 104, 155, 209, 101, 52, 58, 100, 132,
            232, 237, 235, 142, 69, 14, 140, 243, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ];
        let image = RgbaImage::from_raw(5, 3, lcg_bytes(5 * 3 * 4, 27)).expect("image size");
        assert_same_bytes(
            &tile_bytes(&DynamicImage::ImageRgba8(image)),
            &scaled_up,
            "5x3 with alpha scaled up to 8x4",
        );
    }

    #[test]
    fn a_grey_image_is_written_as_its_rgb_conversion() {
        for (width, height) in [(6, 4), (13, 7), (700, 600)] {
            let levels = lcg_bytes((width * height) as usize, 31);
            let grey = GrayImage::from_raw(width, height, levels).expect("image size");
            let grey = DynamicImage::ImageLuma8(grey);
            assert_same_bytes(
                &tile_bytes(&grey),
                &tile_bytes(&DynamicImage::ImageRgb8(grey.to_rgb8())),
                &format!("{width}x{height} grey"),
            );
        }
    }

    #[test]
    fn an_image_with_an_empty_side_writes_a_black_tile() {
        for (width, height) in [(0, 5), (5, 0)] {
            assert_same_bytes(
                &tile_bytes(&DynamicImage::new_rgb8(width, height)),
                &[0; 192],
                &format!("{width}x{height}"),
            );
        }
    }

    #[test]
    fn the_tile_blocks_are_the_canvas_pixel_by_pixel() {
        let (width, height, tile, (rows, columns)) = (7, 7, 3, (3, 4));
        let rgb: Vec<u8> = (1..=251).cycle().take(width * height * 3).collect();
        let mut got = Vec::new();
        tile_blocks(
            &rgb,
            (width, height),
            (rows, columns),
            tile,
            |channel, bytes| {
                got.push((channel, bytes.to_vec()));
            },
        );
        let mut want = Vec::new();
        for tile_y in 0..rows {
            for tile_x in 0..columns {
                for channel in 0..3 {
                    let block: Vec<u8> = (0..tile * tile)
                        .map(|i| (tile_x * tile + i % tile, tile_y * tile + i / tile))
                        .map(|(x, y)| {
                            if x < width && y < height {
                                rgb[(y * width + x) * 3 + channel]
                            } else {
                                0
                            }
                        })
                        .collect();
                    want.push((channel, block));
                }
            }
        }
        assert_eq!(got, want);
    }

    #[test]
    fn the_tile_blocks_buffer_goes_back_to_the_pool() {
        static MINE: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        let tile = 336;
        let (width, height) = (tile + 64, tile);
        let rgb = vec![1u8; width * height * 3];
        let mut blocks = Vec::new();
        buffer_pool::with_pool(&MINE, || {
            tile_blocks(&rgb, (width, height), (1, 2), tile, |_, bytes| {
                blocks.push(bytes.to_vec());
            });
        });
        assert!(blocks[..3].iter().flatten().all(|&byte| byte == 1));
        for row in blocks[3..].iter().flat_map(|block| block.chunks(tile)) {
            assert!(row[..64].iter().all(|&byte| byte == 1));
            assert!(row[64..].iter().all(|&byte| byte == 0));
        }
        // Three channels of a 336x336 tile, 338,688 bytes: the 512 KiB class.
        assert_eq!(MINE.held(), 512 << 10);
    }

    #[test]
    fn the_resized_bytes_go_back_to_the_pool() {
        static MINE: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        let processor = Llama4VisionProcessor::new();
        let image = lcg_rgb_image(1500, 1100, 7);
        let plan = processor.plan(image.dimensions());
        assert!(plan.has_global() && plan.resized != image.dimensions());
        buffer_pool::with_pool(&MINE, || processor.write_image(&image, &plan, |_, _| {}));
        let (width, height) = plan.resized;
        let resized = buffer_pool::allocation_capacity(width as usize * height as usize * 3);
        // Off x86-64 the resize rows allocate vectors of their exact length, which the pool does
        // not keep: the tile buffer alone is its own.
        let held = if cfg!(target_arch = "x86_64") {
            (1 << 20) + 2 * (512 << 10) + resized
        } else {
            512 << 10
        };
        assert_eq!(MINE.held(), held);
    }

    #[test]
    fn exact_bilinear_limits_decide_consistently_and_pin_both_paths() {
        use std::cell::Cell;

        use image::{
            GrayAlphaImage, GrayImage, ImageBuffer, Luma, Rgb32FImage, RgbImage, Rgba, RgbaImage,
        };

        let counts = || {
            (
                resize_path_hits::EXACT.with(Cell::get),
                resize_path_hits::GENERIC.with(Cell::get),
            )
        };
        let call_with_counts = |img: &DynamicImage, t: (u32, u32)| -> (Vec<u8>, (usize, usize)) {
            let (e0, g0) = counts();
            let [out] = resized_rgb(img, [t]);
            let (e1, g1) = counts();
            (out, (e1 - e0, g1 - g0))
        };

        let std_2t = &[(1344, 1344), (336, 336)];
        assert!(!within_exact_bilinear_limits_shape(true, 0, 100, std_2t));
        assert!(!within_exact_bilinear_limits_shape(true, 100, 0, std_2t));
        assert!(!within_exact_bilinear_limits_shape(true, 4096, 2304, &[]));
        assert!(!within_exact_bilinear_limits_shape(
            true,
            4096,
            2304,
            &[(0, 336)]
        ));
        assert!(!within_exact_bilinear_limits_shape(
            true,
            4096,
            2304,
            &[(336, 0)]
        ));
        assert!(!within_exact_bilinear_limits_shape(
            true,
            u32::MAX,
            1,
            std_2t
        ));
        assert!(!within_exact_bilinear_limits_shape(
            true,
            1,
            u32::MAX,
            std_2t
        ));
        assert!(!within_exact_bilinear_limits_shape(
            true,
            u32::MAX,
            u32::MAX,
            std_2t
        ));
        assert!(within_exact_bilinear_limits_shape(true, 8192, 8192, std_2t));
        assert!(!within_exact_bilinear_limits_shape(
            true, 8065, 8321, std_2t
        ));
        assert!(within_exact_bilinear_limits_shape(
            true, 16_384, 250, std_2t
        ));
        assert!(!within_exact_bilinear_limits_shape(
            true, 16_385, 250, std_2t
        ));
        assert!(within_exact_bilinear_limits_shape(
            true, 250, 16_384, std_2t
        ));
        assert!(!within_exact_bilinear_limits_shape(
            true, 250, 16_385, std_2t
        ));
        assert!(within_exact_bilinear_limits_shape(
            true,
            4096,
            2304,
            &[(1344, 1344)]
        ));
        assert!(!within_exact_bilinear_limits_shape(
            true,
            4096,
            2304,
            &[(1_806_337, 1)]
        ));
        assert!(!within_exact_bilinear_limits_shape(
            true,
            4096,
            2304,
            &[(1, 1_806_337)]
        ));
        assert!(within_exact_bilinear_limits_shape(
            true,
            4096,
            2304,
            &[(336, 336); 2]
        ));
        let (fits, over) = ((1344, 1344), (1344, 1345));
        for mixed in [[fits, over], [over, fits]] {
            assert!(!within_exact_bilinear_limits_shape(
                true, 4096, 2304, &mixed
            ));
        }
        for wrapping_target in [(65_536, 65_536), (65_537, 65_536), (u32::MAX, u32::MAX)] {
            assert!(!within_exact_bilinear_limits_shape(
                true,
                4096,
                2304,
                &[wrapping_target]
            ));
            assert!(!within_exact_bilinear_limits_shape(
                true,
                4096,
                2304,
                &[(336, 336), wrapping_target]
            ));
        }
        assert!(!within_exact_bilinear_limits_shape(
            true,
            4096,
            2304,
            &[(336, 336); 3]
        ));
        assert!(!within_exact_bilinear_limits_shape(
            false, 4096, 2304, std_2t
        ));

        let rgb_4mp = lcg_rgb_image(2001, 2000, 11);
        let targets = [(1344, 1343), (336, 336)];
        for trails in [false, true] {
            assert!(use_exact_bilinear_with(&rgb_4mp, &targets, trails));
            assert_eq!(
                use_exact_bilinear_with(&rgb_4mp, &[(1_806_337, 1)], trails),
                !trails
            );
            assert_eq!(
                use_exact_bilinear_with(&rgb_4mp, &[(336, 336); 3], trails),
                !trails
            );
        }
        let (e0, g0) = counts();
        let resized = resized_rgb(&rgb_4mp, targets);
        let (e1, g1) = counts();
        assert_eq!((e1 - e0, g1 - g0), (1, 0));
        let (_, _, rgb_raw) = transforms::rgb_bytes(&rgb_4mp);
        for (bytes, (out_w, out_h)) in resized.iter().zip(targets) {
            let expected =
                transforms::resize_bilinear_torch_aa_rgb_bytes(&rgb_raw, 2001, 2000, out_w, out_h);
            assert_same_bytes(bytes, &expected, "RGB8 above 4 MP takes exact bilinear");
        }

        let rgba_4mp = DynamicImage::ImageRgba8(RgbaImage::from_fn(2001, 2000, |x, y| {
            let [r, g, b] = rgb_4mp.as_rgb8().unwrap().get_pixel(x, y).0;
            Rgba([r, g, b, ((x ^ y) & 0xff) as u8])
        }));
        for trails in [false, true] {
            assert!(use_exact_bilinear_with(&rgba_4mp, &[(336, 336)], trails));
        }
        let (rgba_out, delta) = call_with_counts(&rgba_4mp, (336, 336));
        assert_eq!(delta, (1, 0));
        assert_same_bytes(
            &rgba_out,
            &resized[1],
            "RGBA8 above 4 MP takes exact bilinear",
        );

        let lumaa_at_4mp = DynamicImage::ImageLumaA8(GrayAlphaImage::new(2000, 2000));
        assert!(!transforms::bilinear_torch_aa_trails_generic(&lumaa_at_4mp));
        assert_eq!(call_with_counts(&lumaa_at_4mp, (336, 336)).1, (1, 0));

        let other_formats: [(&str, DynamicImage); 5] = [
            (
                "luma8",
                DynamicImage::ImageLuma8(GrayImage::from_fn(2001, 2000, |x, y| {
                    Luma([((x.wrapping_mul(17) ^ y.wrapping_mul(31)) & 0xff) as u8])
                })),
            ),
            (
                "lumaa8",
                DynamicImage::ImageLumaA8(GrayAlphaImage::new(2001, 2000)),
            ),
            (
                "rgb16",
                DynamicImage::ImageRgb16(ImageBuffer::<Rgb<u16>, Vec<u16>>::new(2001, 2000)),
            ),
            (
                "rgba16",
                DynamicImage::ImageRgba16(ImageBuffer::<Rgba<u16>, Vec<u16>>::new(2001, 2000)),
            ),
            (
                "rgb32f",
                DynamicImage::ImageRgb32F(Rgb32FImage::new(16, 16)),
            ),
        ];
        for (name, img) in &other_formats {
            for trails in [false, true] {
                assert_eq!(
                    use_exact_bilinear_with(img, &[(336, 336)], trails),
                    !trails,
                    "{name} must follow main's residual decision for trails={trails}"
                );
            }
            let trails = transforms::bilinear_torch_aa_trails_generic(img);
            let want = if trails { (0, 1) } else { (1, 0) };
            let (out, delta) = call_with_counts(img, (336, 336));
            assert_eq!(delta, want, "{name} live path counter");
            assert_eq!(out.len(), 336 * 336 * 3);
        }

        for (w, h) in [(16_384, 250), (250, 16_384)] {
            let img = DynamicImage::ImageRgb8(RgbImage::new(w, h));
            assert_eq!(call_with_counts(&img, (336, 336)).1, (1, 0));
        }
        for (w, h) in [(16_385, 250), (250, 16_385)] {
            let img = DynamicImage::ImageRgb8(RgbImage::new(w, h));
            for trails in [false, true] {
                assert_eq!(
                    use_exact_bilinear_with(&img, &[(336, 336)], trails),
                    !trails
                );
            }
            let want = if transforms::bilinear_torch_aa_trails_generic(&img) {
                (0, 1)
            } else {
                (1, 0)
            };
            assert_eq!(call_with_counts(&img, (336, 336)).1, want);
        }

        let trails_rgb = transforms::bilinear_torch_aa_trails_generic(&rgb_4mp);
        let want_res = if trails_rgb { (0, 1) } else { (1, 0) };
        assert_eq!(call_with_counts(&rgb_4mp, (1344, 1344)).1, (1, 0));
        assert_eq!(call_with_counts(&rgb_4mp, (1344, 1345)).1, want_res);
        let (e0, g0) = counts();
        let _ = resized_rgb(&rgb_4mp, [(336, 336); 3]);
        let (e1, g1) = counts();
        assert_eq!((e1 - e0, g1 - g0), want_res);

        let (e0, g0) = counts();
        let empty: [Vec<u8>; 0] = resized_rgb(&rgb_4mp, []);
        let (e1, g1) = counts();
        assert!(empty.is_empty());
        assert_eq!((e1 - e0, g1 - g0), (0, 1));
        let zero_w = DynamicImage::ImageRgb8(RgbImage::new(0, 10));
        let (z_out, delta) = call_with_counts(&zero_w, (336, 336));
        assert_eq!(delta, (0, 1));
        assert_eq!(z_out.len(), 336 * 336 * 3);
    }

    #[test]
    fn a_patch_output_that_cannot_be_reserved_is_an_error() {
        let processor = Llama4VisionProcessor {
            tile_size: 1 << 30,
            max_patches: 1,
            ..Llama4VisionProcessor::new()
        };
        let image = create_test_image(1, 1, Rgb([0, 0, 0]));
        let wire = |images: &[&DynamicImage]| {
            processor
                .preprocess_wire(images, EncoderDtype::BFloat16)
                .expect("a narrow wire")
        };

        for result in [
            wire(&[&image]),
            wire(&[&image; 3]),
            processor.preprocess(&[&image]),
        ] {
            assert!(
                matches!(&result, Err(TransformError::ReserveRefused(message))
                    if message
                        .strip_prefix("cannot reserve Llama 4 patch output: ")
                        .is_some_and(|cause| !cause.is_empty())),
                "{result:?}"
            );
        }
    }

    const REFERENCE_BF16: [u16; 256] = [
        0xbf80, 0xbf7e, 0xbf7c, 0xbf7a, 0xbf78, 0xbf76, 0xbf74, 0xbf72, 0xbf70, 0xbf6e, 0xbf6c,
        0xbf6a, 0xbf68, 0xbf66, 0xbf64, 0xbf62, 0xbf60, 0xbf5e, 0xbf5c, 0xbf5a, 0xbf58, 0xbf56,
        0xbf54, 0xbf52, 0xbf50, 0xbf4e, 0xbf4c, 0xbf4a, 0xbf48, 0xbf46, 0xbf44, 0xbf42, 0xbf40,
        0xbf3e, 0xbf3c, 0xbf3a, 0xbf38, 0xbf36, 0xbf34, 0xbf32, 0xbf30, 0xbf2e, 0xbf2c, 0xbf2a,
        0xbf28, 0xbf26, 0xbf24, 0xbf22, 0xbf20, 0xbf1e, 0xbf1c, 0xbf1a, 0xbf18, 0xbf16, 0xbf14,
        0xbf12, 0xbf10, 0xbf0e, 0xbf0c, 0xbf0a, 0xbf08, 0xbf06, 0xbf04, 0xbf02, 0xbefe, 0xbefa,
        0xbef6, 0xbef2, 0xbeee, 0xbeea, 0xbee6, 0xbee2, 0xbede, 0xbeda, 0xbed6, 0xbed2, 0xbece,
        0xbeca, 0xbec6, 0xbec2, 0xbebe, 0xbeba, 0xbeb6, 0xbeb2, 0xbeae, 0xbeaa, 0xbea6, 0xbea2,
        0xbe9e, 0xbe9a, 0xbe96, 0xbe92, 0xbe8e, 0xbe8a, 0xbe86, 0xbe82, 0xbe7c, 0xbe74, 0xbe6c,
        0xbe64, 0xbe5c, 0xbe54, 0xbe4c, 0xbe44, 0xbe3c, 0xbe34, 0xbe2c, 0xbe24, 0xbe1c, 0xbe14,
        0xbe0c, 0xbe04, 0xbdf8, 0xbde8, 0xbdd8, 0xbdc8, 0xbdb8, 0xbda8, 0xbd98, 0xbd88, 0xbd70,
        0xbd50, 0xbd30, 0xbd10, 0xbce0, 0xbca0, 0xbc40, 0xbb80, 0x3c00, 0x3c80, 0x3cc0, 0x3d00,
        0x3d20, 0x3d40, 0x3d60, 0x3d80, 0x3d90, 0x3da0, 0x3db0, 0x3dc0, 0x3dd0, 0x3de0, 0x3df0,
        0x3e00, 0x3e08, 0x3e10, 0x3e18, 0x3e20, 0x3e28, 0x3e30, 0x3e38, 0x3e40, 0x3e48, 0x3e50,
        0x3e58, 0x3e60, 0x3e68, 0x3e70, 0x3e78, 0x3e80, 0x3e84, 0x3e88, 0x3e8c, 0x3e90, 0x3e94,
        0x3e98, 0x3e9c, 0x3ea0, 0x3ea4, 0x3ea8, 0x3eac, 0x3eb0, 0x3eb4, 0x3eb8, 0x3ebc, 0x3ec0,
        0x3ec4, 0x3ec8, 0x3ecc, 0x3ed0, 0x3ed4, 0x3ed8, 0x3edc, 0x3ee0, 0x3ee4, 0x3ee8, 0x3eec,
        0x3ef0, 0x3ef4, 0x3ef8, 0x3efc, 0x3f00, 0x3f02, 0x3f04, 0x3f06, 0x3f08, 0x3f0a, 0x3f0c,
        0x3f0e, 0x3f10, 0x3f12, 0x3f14, 0x3f16, 0x3f18, 0x3f1a, 0x3f1c, 0x3f1e, 0x3f20, 0x3f22,
        0x3f24, 0x3f26, 0x3f28, 0x3f2a, 0x3f2c, 0x3f2e, 0x3f30, 0x3f32, 0x3f34, 0x3f36, 0x3f38,
        0x3f3a, 0x3f3c, 0x3f3e, 0x3f40, 0x3f42, 0x3f44, 0x3f46, 0x3f48, 0x3f4a, 0x3f4c, 0x3f4e,
        0x3f50, 0x3f52, 0x3f54, 0x3f56, 0x3f58, 0x3f5a, 0x3f5c, 0x3f5e, 0x3f60, 0x3f62, 0x3f64,
        0x3f66, 0x3f68, 0x3f6a, 0x3f6c, 0x3f6e, 0x3f70, 0x3f72, 0x3f74, 0x3f76, 0x3f78, 0x3f7a,
        0x3f7c, 0x3f7e, 0x3f80,
    ];

    const REFERENCE_F16: [u16; 256] = [
        0xbc00, 0xbbf0, 0xbbe0, 0xbbd0, 0xbbc0, 0xbbb0, 0xbba0, 0xbb90, 0xbb80, 0xbb70, 0xbb60,
        0xbb50, 0xbb40, 0xbb30, 0xbb20, 0xbb10, 0xbb00, 0xbaf0, 0xbae0, 0xbad0, 0xbac0, 0xbab0,
        0xbaa0, 0xba90, 0xba80, 0xba70, 0xba60, 0xba50, 0xba40, 0xba30, 0xba20, 0xba10, 0xba00,
        0xb9f0, 0xb9e0, 0xb9d0, 0xb9c0, 0xb9b0, 0xb9a0, 0xb990, 0xb980, 0xb970, 0xb960, 0xb950,
        0xb940, 0xb930, 0xb920, 0xb910, 0xb900, 0xb8f0, 0xb8e0, 0xb8d0, 0xb8c0, 0xb8b0, 0xb8a0,
        0xb890, 0xb880, 0xb870, 0xb860, 0xb850, 0xb840, 0xb830, 0xb820, 0xb810, 0xb7f0, 0xb7d0,
        0xb7b0, 0xb790, 0xb770, 0xb750, 0xb730, 0xb710, 0xb6f0, 0xb6d0, 0xb6b0, 0xb690, 0xb670,
        0xb650, 0xb630, 0xb610, 0xb5f0, 0xb5d0, 0xb5b0, 0xb590, 0xb570, 0xb550, 0xb530, 0xb510,
        0xb4f0, 0xb4d0, 0xb4b0, 0xb490, 0xb470, 0xb450, 0xb430, 0xb410, 0xb3e0, 0xb3a0, 0xb360,
        0xb320, 0xb2e0, 0xb2a0, 0xb260, 0xb220, 0xb1e0, 0xb1a0, 0xb160, 0xb120, 0xb0e0, 0xb0a0,
        0xb060, 0xb020, 0xafc0, 0xaf40, 0xaec0, 0xae40, 0xadc0, 0xad40, 0xacc0, 0xac40, 0xab80,
        0xaa80, 0xa980, 0xa880, 0xa700, 0xa500, 0xa200, 0x9c00, 0x2000, 0x2400, 0x2600, 0x2800,
        0x2900, 0x2a00, 0x2b00, 0x2c00, 0x2c80, 0x2d00, 0x2d80, 0x2e00, 0x2e80, 0x2f00, 0x2f80,
        0x3000, 0x3040, 0x3080, 0x30c0, 0x3100, 0x3140, 0x3180, 0x31c0, 0x3200, 0x3240, 0x3280,
        0x32c0, 0x3300, 0x3340, 0x3380, 0x33c0, 0x3400, 0x3420, 0x3440, 0x3460, 0x3480, 0x34a0,
        0x34c0, 0x34e0, 0x3500, 0x3520, 0x3540, 0x3560, 0x3580, 0x35a0, 0x35c0, 0x35e0, 0x3600,
        0x3620, 0x3640, 0x3660, 0x3680, 0x36a0, 0x36c0, 0x36e0, 0x3700, 0x3720, 0x3740, 0x3760,
        0x3780, 0x37a0, 0x37c0, 0x37e0, 0x3800, 0x3810, 0x3820, 0x3830, 0x3840, 0x3850, 0x3860,
        0x3870, 0x3880, 0x3890, 0x38a0, 0x38b0, 0x38c0, 0x38d0, 0x38e0, 0x38f0, 0x3900, 0x3910,
        0x3920, 0x3930, 0x3940, 0x3950, 0x3960, 0x3970, 0x3980, 0x3990, 0x39a0, 0x39b0, 0x39c0,
        0x39d0, 0x39e0, 0x39f0, 0x3a00, 0x3a10, 0x3a20, 0x3a30, 0x3a40, 0x3a50, 0x3a60, 0x3a70,
        0x3a80, 0x3a90, 0x3aa0, 0x3ab0, 0x3ac0, 0x3ad0, 0x3ae0, 0x3af0, 0x3b00, 0x3b10, 0x3b20,
        0x3b30, 0x3b40, 0x3b50, 0x3b60, 0x3b70, 0x3b80, 0x3b90, 0x3ba0, 0x3bb0, 0x3bc0, 0x3bd0,
        0x3be0, 0x3bf0, 0x3c00,
    ];

    const TILE: usize = 336;

    fn every_level() -> DynamicImage {
        DynamicImage::ImageRgb8(image::RgbImage::from_fn(
            TILE as u32,
            TILE as u32,
            |x, _| Rgb([x as u8, (x + 85) as u8, (x + 170) as u8]),
        ))
    }

    fn level(index: usize) -> usize {
        (index % TILE + 85 * (index / (TILE * TILE))) % 256
    }

    fn wire_bytes(dtype: EncoderDtype) -> Vec<u8> {
        let wire = Llama4VisionProcessor::new()
            .preprocess_wire(&[&every_level()], dtype)
            .unwrap()
            .unwrap();
        wire.encoder_input.write_as(dtype).to_vec()
    }

    #[test]
    fn the_float_tensor_holds_the_reference_values() {
        let floats = Llama4VisionProcessor::new()
            .preprocess(&[&every_level()])
            .unwrap();
        let floats = floats.encoder_input.as_f32();
        assert_eq!(floats.len(), 3 * TILE * TILE);
        for (index, value) in floats.iter().enumerate() {
            assert_eq!(
                value.to_bits(),
                u32::from(REFERENCE_BF16[level(index)]) << 16,
                "float tensor, element {index}"
            );
        }
    }

    fn two_byte_wire_holds(dtype: EncoderDtype, reference: &[u16; 256]) {
        let bytes = wire_bytes(dtype);
        assert_eq!(bytes.len(), 2 * 3 * TILE * TILE);
        for (index, word) in bytes.as_chunks::<2>().0.iter().enumerate() {
            assert_eq!(
                u16::from_le_bytes(*word),
                reference[level(index)],
                "{dtype} wire, element {index}"
            );
        }
    }

    #[test]
    fn the_bfloat16_wire_holds_the_reference_values() {
        two_byte_wire_holds(EncoderDtype::BFloat16, &REFERENCE_BF16);
    }

    #[test]
    fn the_float16_wire_holds_the_reference_values() {
        two_byte_wire_holds(EncoderDtype::Float16, &REFERENCE_F16);
    }

    #[test]
    fn the_float32_wire_holds_the_reference_values() {
        let bytes = wire_bytes(EncoderDtype::Float32);
        assert_eq!(bytes.len(), 4 * 3 * TILE * TILE);
        for (index, word) in bytes.as_chunks::<4>().0.iter().enumerate() {
            assert_eq!(
                u32::from_le_bytes(*word),
                u32::from(REFERENCE_BF16[level(index)]) << 16,
                "float32 wire, element {index}"
            );
        }
    }

    #[test]
    fn the_fused_formula_differs_from_the_reference_by_form() {
        use crate::encoder_inputs::{f32_to_bf16_bits, f32_to_f16_bits};
        let fused = Llama4VisionProcessor::new().norm().table_f32()[0];
        let differing = |same: &dyn Fn(f32, usize) -> bool| {
            (0..256).filter(|&level| !same(fused[level], level)).count()
        };
        let bf16 = differing(&|value, level| f32_to_bf16_bits(value) == REFERENCE_BF16[level]);
        let f16 = differing(&|value, level| f32_to_f16_bits(value) == REFERENCE_F16[level]);
        let f32s =
            differing(&|value, level| value.to_bits() == u32::from(REFERENCE_BF16[level]) << 16);
        assert_eq!((bf16, f16, f32s), (128, 240, 254));
    }

    fn processor_of(config: serde_json::Value) -> Llama4VisionProcessor {
        let config = PreProcessorConfig::from_value(config).unwrap();
        Llama4VisionProcessor::from_preprocessor_config(&config)
    }

    #[test]
    fn the_normalization_follows_the_config_mean_and_std() {
        let set = processor_of(serde_json::json!({
            "image_mean": [0.25, 0.5, 0.75],
            "image_std": [0.125, 0.25, 0.375]
        }));
        assert_eq!(set.mean, [0.25, 0.5, 0.75]);
        assert_eq!(set.std, [0.125, 0.25, 0.375]);

        let unset = processor_of(serde_json::json!({}));
        assert_eq!((unset.mean, unset.std), (LLAMA4_MEAN, LLAMA4_STD));
    }

    #[test]
    fn a_set_config_reads_its_canvas_keys() {
        use serde_json::json;
        let rows = [
            (json!({}), (337, 336), (1, 2), 3),
            (json!({"max_patches": 1}), (337, 336), (1, 1), 1),
            (json!({}), (673, 337), (2, 3), 7),
            (json!({"max_patches": 4}), (673, 337), (2, 2), 5),
            (json!({"max_patches": 4.0}), (673, 337), (2, 2), 5),
            (json!({"max_image_tiles": 4}), (673, 337), (2, 2), 5),
            (
                json!({"max_patches": 16, "max_image_tiles": 4}),
                (673, 337),
                (2, 3),
                7,
            ),
            (json!({}), (64, 64), (1, 1), 1),
            (json!({"resize_to_max_canvas": false}), (64, 64), (1, 1), 1),
            (json!({"resize_to_max_canvas": true}), (64, 64), (4, 4), 17),
            (
                json!({"resize_to_max_canvas": true}),
                (336, 336),
                (4, 4),
                17,
            ),
        ];
        for (config, size, grid, tiles) in rows {
            let processor = processor_of(config.clone());
            processor.validate().unwrap();
            let plan = processor.plan(size);
            assert_eq!(
                (plan.grid, plan.tiles()),
                (grid, tiles),
                "{config} {size:?}"
            );
        }
        let resized = |config| processor_of(config).plan((64, 64)).resized;
        assert_eq!(resized(json!({})), (336, 336));
        assert_eq!(resized(json!({"resize_to_max_canvas": true})), (1344, 1344));
    }

    #[test]
    fn resize_to_max_canvas_is_read_by_its_truth() {
        use serde_json::json;
        let fills = [
            json!(true),
            json!("true"),
            json!("false"),
            json!(1),
            json!([0]),
        ];
        let keeps = [
            json!(false),
            json!(null),
            json!(0),
            json!(0.0),
            json!(""),
            json!([]),
            json!({}),
        ];
        let rows = fills
            .into_iter()
            .map(|value| (value, (4, 4), 17))
            .chain(keeps.into_iter().map(|value| (value, (1, 1), 1)));
        for (value, grid, tiles) in rows {
            let processor = processor_of(json!({"resize_to_max_canvas": value.clone()}));
            processor.validate().unwrap();
            let plan = processor.plan((64, 64));
            assert_eq!((plan.grid, plan.tiles()), (grid, tiles), "{value}");
        }
    }

    #[test]
    fn a_max_patches_that_is_no_count_is_refused_by_name() {
        use serde_json::json;
        let refusal = |config| processor_of(config).validate().unwrap_err().to_string();
        for value in [json!("4"), json!(-1), json!(4.5), json!(null)] {
            let message = refusal(json!({"max_patches": value.clone(), "max_image_tiles": 4}));
            let named = format!("Llama 4 max_patches must be a positive integer, got {value}");
            assert!(message.contains(&named), "{value}: {message}");
        }
        let message = refusal(json!({"max_patches": 0, "max_image_tiles": 4}));
        assert!(
            message.contains("Llama 4 max_patches must be positive"),
            "{message}"
        );
        let message = refusal(json!({"max_image_tiles": 0}));
        assert!(
            message.contains("Llama 4 max_image_tiles must be positive"),
            "{message}"
        );
    }

    #[test]
    fn llama4_gathered_wire_matches_two_pass_across_sizes_colors_dtypes_batches_and_refusals() {
        use image::{GrayAlphaImage, ImageBuffer, Luma, LumaA, RgbImage, Rgba};

        let processor = Llama4VisionProcessor::new();
        let assert_eq_two_pass = |images: &[&DynamicImage], label: &str| {
            let two_pass = processor.preprocess(images).expect(label);
            assert!(
                processor
                    .preprocess_wire(images, EncoderDtype::Uint8)
                    .is_none(),
                "{label}: uint8 stays None"
            );
            for dtype in [
                EncoderDtype::BFloat16,
                EncoderDtype::Float16,
                EncoderDtype::Float32,
            ] {
                let one_pass = processor
                    .preprocess_wire(images, dtype)
                    .expect("float dtype returns Some")
                    .expect(label);
                assert_eq!(
                    one_pass.encoder_input.shape(),
                    two_pass.encoder_input.shape(),
                    "{label} ({dtype}) shape"
                );
                assert_eq!(
                    one_pass.feature_token_counts, two_pass.feature_token_counts,
                    "{label} ({dtype}) tokens"
                );
                assert_eq!(
                    one_pass.item_sizes, two_pass.item_sizes,
                    "{label} ({dtype}) item_sizes"
                );
                assert_same_bytes(
                    &one_pass.encoder_input.write_as(dtype),
                    &two_pass.encoder_input.write_as(dtype),
                    &format!("{label} ({dtype}) wire bytes"),
                );
            }
        };

        for (w, h) in [
            (1u32, 1u32),
            (2, 2),
            (17, 17),
            (335, 335),
            (336, 336),
            (337, 337),
            (672, 672),
            (1000, 1),
            (1, 1000),
        ] {
            let img = lcg_rgb_image(w, h, w.wrapping_mul(31) ^ h);
            assert_eq_two_pass(&[&img], &format!("size_{w}x{h}"));
        }

        let (w, h) = (37u32, 29u32);
        let variants = [
            (
                "L8",
                DynamicImage::ImageLuma8(GrayImage::from_fn(w, h, |x, y| {
                    Luma([((x * 19 + y * 11) & 255) as u8])
                })),
            ),
            (
                "L16",
                DynamicImage::ImageLuma16(ImageBuffer::from_fn(w, h, |x, y| {
                    Luma([((x * 1009 + y * 57) & 65535) as u16])
                })),
            ),
            (
                "LA8",
                DynamicImage::ImageLumaA8(GrayAlphaImage::from_fn(w, h, |x, y| {
                    LumaA([((x * 13 + y) & 255) as u8, ((x + y * 31) & 255) as u8])
                })),
            ),
            (
                "LA16",
                DynamicImage::ImageLumaA16(ImageBuffer::from_fn(w, h, |x, y| {
                    LumaA([(x * 601 + y) as u16, (x + y * 709) as u16])
                })),
            ),
            ("RGB8", lcg_rgb_image(w, h, 7)),
            (
                "RGBA8",
                DynamicImage::ImageRgba8(RgbaImage::from_fn(w, h, |x, y| {
                    Rgba([x as u8, y as u8, (x ^ y) as u8, 200])
                })),
            ),
            (
                "RGB16",
                DynamicImage::ImageRgb16(ImageBuffer::from_fn(w, h, |x, y| {
                    Rgb([(x * 419) as u16, (y * 613) as u16, ((x + y) * 257) as u16])
                })),
            ),
            (
                "RGBA16",
                DynamicImage::ImageRgba16(ImageBuffer::from_fn(w, h, |x, y| {
                    Rgba([(x * 419) as u16, (y * 613) as u16, 2048, 65535])
                })),
            ),
            (
                "RGB32F",
                DynamicImage::ImageRgb32F(ImageBuffer::from_fn(w, h, |x, y| {
                    Rgb([x as f32 / 37.0, y as f32 / 29.0, 0.5])
                })),
            ),
            (
                "RGBA32F",
                DynamicImage::ImageRgba32F(ImageBuffer::from_fn(w, h, |x, y| {
                    Rgba([x as f32 / 37.0, y as f32 / 29.0, 0.25, 0.75])
                })),
            ),
        ];
        for (name, img) in &variants {
            assert_eq_two_pass(&[img], name);
        }

        let batch_imgs: Vec<DynamicImage> = [
            (1, 1),
            (17, 17),
            (335, 335),
            (336, 336),
            (337, 337),
            (672, 336),
            (336, 672),
            (100, 30),
            (30, 100),
            (200, 200),
        ]
        .into_iter()
        .enumerate()
        .map(|(i, (bw, bh))| lcg_rgb_image(bw, bh, i as u32 + 10))
        .collect();
        let refs2: Vec<&DynamicImage> = batch_imgs[2..4].iter().collect();
        let refs10: Vec<&DynamicImage> = batch_imgs.iter().collect();
        assert_eq_two_pass(&refs2, "mixed_batch_2");
        assert_eq_two_pass(&refs10, "mixed_batch_10");

        let exp_empty = processor.preprocess(&[]).expect_err("empty batch refuses");
        for dtype in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float16,
            EncoderDtype::Float32,
        ] {
            let got = processor
                .preprocess_wire(&[], dtype)
                .expect("float dtype returns Some")
                .expect_err("empty batch refuses");
            assert_eq!(got.to_string(), exp_empty.to_string());
        }
        let good = lcg_rgb_image(336, 336, 99);
        let empty_w = DynamicImage::ImageRgb8(RgbImage::new(0, 5));
        let empty_h = DynamicImage::ImageRgb8(RgbImage::new(5, 0));
        assert_eq_two_pass(&[&empty_w, &good], "empty_first");
        assert_eq_two_pass(&[&good, &empty_h, &good], "empty_middle");
        assert_eq_two_pass(&[&good, &empty_w], "empty_last");
    }

    #[test]
    fn every_partial_tile_clears_only_its_margin_on_dirty_buffers() {
        let check_margin = |tile: usize, inside: usize, filled: usize| {
            let block = tile * tile;
            let mut buf = vec![0xA5u8; 3 * block];
            for ch in 0..3 {
                for y in 0..filled {
                    for x in 0..inside {
                        buf[ch * block + y * tile + x] =
                            ((ch * 31 + y * 7 + x * 3) % 250 + 1) as u8;
                    }
                }
            }
            clear_tile_margin(&mut buf, tile, inside, filled);
            for ch in 0..3 {
                for y in 0..tile {
                    for x in 0..tile {
                        let want = if inside > 0 && filled > 0 && x < inside && y < filled {
                            ((ch * 31 + y * 7 + x * 3) % 250 + 1) as u8
                        } else {
                            0
                        };
                        assert_eq!(
                            buf[ch * block + y * tile + x],
                            want,
                            "clear_tile_margin tile={tile} inside={inside} filled={filled} ({x},{y}) ch={ch}"
                        );
                    }
                }
            }
        };
        for tile in [1usize, 3, 16] {
            for inside in 0..=tile {
                for filled in 0..=tile {
                    check_margin(tile, inside, filled);
                }
            }
        }
        for (inside, filled) in [
            (0, 0),
            (0, 336),
            (336, 0),
            (1, 336),
            (335, 336),
            (336, 1),
            (336, 335),
            (1, 1),
            (335, 335),
            (336, 336),
        ] {
            check_margin(336, inside, filled);
        }

        let check_canvas = |tile: usize,
                            (rows, cols): (usize, usize),
                            width: usize,
                            height: usize,
                            seed_pool: bool| {
            if seed_pool {
                let mut dirty = buffer_pool::take(3 * tile * tile);
                dirty.fill(0xA5);
                buffer_pool::recycle(dirty);
            }
            let rgb: Vec<u8> = (0..width * height * 3)
                .map(|i| ((i * 37 + 13) % 251 + 1) as u8)
                .collect();
            let mut got = Vec::with_capacity(rows * cols * 3 * tile * tile);
            tile_blocks(&rgb, (width, height), (rows, cols), tile, |_, bytes| {
                got.extend_from_slice(bytes);
            });
            let block = tile * tile;
            assert_eq!(got.len(), rows * cols * 3 * block);
            for ty in 0..rows {
                for tx in 0..cols {
                    let base = (ty * cols + tx) * 3 * block;
                    for y in 0..tile {
                        let py = ty * tile + y;
                        for x in 0..tile {
                            let px = tx * tile + x;
                            let want = if px < width && py < height {
                                let at = (py * width + px) * 3;
                                [rgb[at], rgb[at + 1], rgb[at + 2]]
                            } else {
                                [0, 0, 0]
                            };
                            for (ch, w) in want.into_iter().enumerate() {
                                let actual = got[base + ch * block + y * tile + x];
                                assert_eq!(
                                    actual, w,
                                    "tile={tile} {width}x{height} ({tx},{ty}) ({x},{y}) ch={ch}"
                                );
                            }
                        }
                    }
                }
            }
        };

        for tile in [3usize, 16] {
            let side = 3 * tile;
            for width in 0..=side {
                for height in 0..=side {
                    check_canvas(tile, (3, 3), width, height, false);
                }
            }
        }
        // Runs under an isolated test pool so parallel tests cannot steal the seeded 0xA5 buffer.
        static TEST_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        buffer_pool::with_pool(&TEST_POOL, || {
            for (grid, w, h) in [
                ((1, 1), 336, 336),
                ((1, 1), 335, 336),
                ((1, 1), 1, 336),
                ((1, 1), 336, 335),
                ((1, 1), 336, 1),
                ((1, 1), 335, 335),
                ((1, 1), 1, 1),
                ((2, 2), 672, 504),
                ((2, 2), 500, 672),
                ((2, 2), 335, 335),
                ((2, 2), 0, 0),
            ] {
                check_canvas(336, grid, w, h, true);
            }
        });
    }
}
