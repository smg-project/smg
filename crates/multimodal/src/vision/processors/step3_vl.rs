//! The Step3-VL image processor: a global view and sliding-window crops, after the serving engine's
//! own processor module; the checkpoints ship no `preprocessor_config.json`.

use std::{borrow::Cow, collections::HashMap};

use image::{DynamicImage, RgbImage};
use ndarray::Array4;
use serde_json::Value;

use super::llava::{CLIP_MEAN, CLIP_STD};
use crate::{
    buffer_pool::{self, PooledFrame},
    vision::{
        processor::{ModelSpecificValue, PreprocessedEncoderInputs, VisionPreProcessor},
        rgb_runs::RgbSplitter,
        scratch,
        transforms::{self, TransformError},
        PreProcessorConfig,
    },
};

pub(crate) const IMAGE_SIZE: u32 = 728;
pub(crate) const PATCH_SIZE: u32 = 504;
const MAX_IMAGE_SIZE: u32 = 3024;
const NORM_MEAN: [f64; 3] = CLIP_MEAN;
const NORM_STD: [f64; 3] = CLIP_STD;
const NORM_MEAN_F32: [f32; 3] = [
    NORM_MEAN[0] as f32,
    NORM_MEAN[1] as f32,
    NORM_MEAN[2] as f32,
];
const NORM_STD_F32: [f32; 3] = [NORM_STD[0] as f32, NORM_STD[1] as f32, NORM_STD[2] as f32];
/// The feature tokens of the global view.
pub const IMAGE_FEATURE_TOKENS: usize = 169;
pub const PATCH_FEATURE_TOKENS: usize = 81;
/// The per-image maximum the serving engine publishes for the family: the prompt layout of a 3024 x
/// 3024 image, structural tokens included. A plan past it is refused: the engine admits one only
/// within its batched-token budget, and under a smaller budget it never schedules, a stall the
/// gateway cannot see.
pub(crate) const MAX_IMAGE_TOKENS: usize = 3164;
/// Selects the inclusive crop window boundary: a 728 px long side keeps the small-image rule; the
/// gateway sets it for a worker whose engine reads the rule so.
pub const INCLUSIVE_WINDOW_KEY: &str = "step3_vl_inclusive_window";

/// The crops, flat across the batch: `[P, 3, 504, 504]`.
pub const PATCH_PIXEL_VALUES: &str = "patch_pixel_values";
/// The crop count per image: `[N]`.
pub const NUM_PATCHES: &str = "num_patches";
/// One flag per crop, set after every crop row but the last: `[P]`.
pub const PATCH_NEWLINE_MASK: &str = "patch_newline_mask";

/// The crop window of one image and the grid it cuts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CropGrid {
    pub window: u32,
    pub source: (u32, u32),
    pub columns: usize,
    pub rows: usize,
}

/// The padding, global view and crop grid the family's rule plans for one decoded image size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CropPlan {
    pub square: Option<u32>,
    pub view: (u32, u32),
    pub crops: Option<CropGrid>,
}

impl CropPlan {
    /// The number of crops of the image; zero when the plan has no crop grid.
    pub fn num_patches(&self) -> usize {
        self.crops.map_or(0, |grid| grid.columns * grid.rows)
    }

    pub(crate) fn num_newlines(&self) -> usize {
        self.crops.map_or(0, |grid| grid.rows - 1)
    }

    /// The tokens one image expands to: every crop between its start and end tokens, a newline
    /// after every row but the last, the view between its own start and end tokens.
    pub fn num_tokens(&self) -> usize {
        self.num_patches() * (PATCH_FEATURE_TOKENS + 2)
            + IMAGE_FEATURE_TOKENS
            + 2
            + self.num_newlines()
    }

    pub(crate) fn num_features(&self) -> usize {
        self.num_patches() * PATCH_FEATURE_TOKENS + IMAGE_FEATURE_TOKENS
    }
}

fn square_side(width: u32, height: u32) -> Option<u32> {
    let ratio = f64::from(width) / f64::from(height);
    (width.min(height) < 32 && (ratio > 4.0 || ratio < 0.25)).then(|| width.max(height))
}

/// Both sides are truncated, as the reference's `int()` truncates them.
fn capped_size(width: u32, height: u32) -> (u32, u32) {
    let long = width.max(height);
    if long <= MAX_IMAGE_SIZE {
        return (width, height);
    }
    let scale = f64::from(MAX_IMAGE_SIZE) / f64::from(long);
    (
        (f64::from(width) * scale) as u32,
        (f64::from(height) * scale) as u32,
    )
}

fn window_size(long: u32, short: u32, inclusive_window: bool) -> u32 {
    let ratio = f64::from(long) / f64::from(short);
    if long < IMAGE_SIZE || (inclusive_window && long == IMAGE_SIZE) {
        if ratio > 1.5 {
            short
        } else {
            0
        }
    } else if ratio > 4.0 {
        short.min(PATCH_SIZE)
    } else {
        PATCH_SIZE
    }
}

fn crop_axis(length: u32, window: u32) -> u32 {
    let ratio = f64::from(length) / f64::from(window);
    if ratio < 1.0 {
        return length;
    }
    let whole = length / window;
    let fraction = ratio - f64::from(whole);
    window * if fraction > 0.2 { whole + 1 } else { whole }
}

fn window_starts(length: u32, window: u32) -> Vec<u32> {
    let count = if length <= window {
        1
    } else {
        (f64::from(length - window) / f64::from(window) + 1.0).ceil() as u32
    };
    let mut starts: Vec<u32> = (0..count).map(|i| window * i).collect();
    if let Some(last) = starts.last_mut() {
        if count > 1 && *last + window > length {
            *last = length - window;
        }
    }
    starts
}

/// The Step3-VL image processor.
#[derive(Debug, Clone)]
pub struct Step3VLProcessor {
    enable_patch: bool,
    inclusive_window: bool,
    table: [[f32; 256]; 3],
}

impl Default for Step3VLProcessor {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
thread_local! {
    static DIRECT_CROP_SPLIT_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[inline]
fn direct_crop_path_supported() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Bit-exact with `transforms::to_tensor_then_normalize_table`: keep the divide-subtract-divide
/// order, as a reciprocal or FMA form changes `f32` bits.
#[cfg_attr(
    target_arch = "x86_64",
    multiversion::multiversion(targets("x86_64+avx2"))
)]
fn extend_normalized_channel(channel: &[u8], mean: f32, std: f32, out: &mut Vec<f32>) {
    out.reserve(channel.len());
    let (chunks, rest) = channel.as_chunks::<32>();
    for chunk in chunks {
        let mut stage = [0.0_f32; 32];
        for (dst, &byte) in stage.iter_mut().zip(chunk) {
            *dst = (f32::from(byte) / 255.0_f32 - mean) / std;
        }
        out.extend_from_slice(&stage);
    }
    for &byte in rest {
        out.push((f32::from(byte) / 255.0_f32 - mean) / std);
    }
}

#[cold]
#[inline(never)]
fn clear_crop_margin(plane_buf: &mut [u8], side: usize, inside_w: usize, inside_h: usize) {
    if inside_w < side {
        for dy in 0..inside_h {
            plane_buf[dy * side + inside_w..(dy + 1) * side].fill(0);
        }
    }
    if inside_h < side {
        plane_buf[inside_h * side..side * side].fill(0);
    }
}

/// Split one crop directly from the resized RGB buffer into reusable planar scratch and append
/// bit-exact normalized channels without allocating an intermediate crop image.
fn split_and_normalize_crop(
    splitter: RgbSplitter,
    cut_raw: &[u8],
    (cut_w, cut_h): (usize, usize),
    (x, y): (usize, usize),
    side: usize,
    scratch: &mut [u8],
    crops: &mut Vec<f32>,
) {
    #[cfg(test)]
    DIRECT_CROP_SPLIT_CALLS.with(|c| c.set(c.get() + 1));
    let plane = side * side;
    let (r, rest) = scratch[..3 * plane].split_at_mut(plane);
    let (g, b) = rest.split_at_mut(plane);
    let inside_w = cut_w.saturating_sub(x).min(side);
    let inside_h = cut_h.saturating_sub(y).min(side);
    for dy in 0..inside_h {
        let row = &cut_raw[((y + dy) * cut_w + x) * 3..][..inside_w * 3];
        let at = dy * side..dy * side + inside_w;
        splitter.split(row, &mut r[at.clone()], &mut g[at.clone()], &mut b[at]);
    }
    if inside_w < side || inside_h < side {
        clear_crop_margin(r, side, inside_w, inside_h);
        clear_crop_margin(g, side, inside_w, inside_h);
        clear_crop_margin(b, side, inside_w, inside_h);
    }
    extend_normalized_channel(r, NORM_MEAN_F32[0], NORM_STD_F32[0], crops);
    extend_normalized_channel(g, NORM_MEAN_F32[1], NORM_STD_F32[1], crops);
    extend_normalized_channel(b, NORM_MEAN_F32[2], NORM_STD_F32[2], crops);
}

impl Step3VLProcessor {
    /// The processor as the reference builds it from its constants, crops on.
    pub fn new() -> Self {
        Self::with_crops(true)
    }

    pub(crate) fn with_crops(enable_patch: bool) -> Self {
        Self {
            enable_patch,
            inclusive_window: false,
            table: transforms::to_tensor_then_normalize_table(&NORM_MEAN, &NORM_STD),
        }
    }

    /// The family ships no preprocessor config and the reference reads none; the one key read from
    /// it is [`INCLUSIVE_WINDOW_KEY`], which the gateway sets.
    pub(crate) fn from_configs(config: &Value, preprocessor_config: &PreProcessorConfig) -> Self {
        let enable_patch = config
            .get("vision_config")
            .and_then(|vision| vision.get("enable_patch"))
            .and_then(Value::as_bool)
            .unwrap_or(true);
        Self {
            inclusive_window: preprocessor_config
                .get_extra::<bool>(INCLUSIVE_WINDOW_KEY)
                .unwrap_or(false),
            ..Self::with_crops(enable_patch)
        }
    }

    /// The plan of a `width` x `height` image: the pad, the view and the crop grid the reference's
    /// rule derives from the size alone.
    pub fn plan(&self, width: u32, height: u32) -> CropPlan {
        let square = square_side(width, height);
        let (padded_w, padded_h) = square.map_or((width, height), |side| (side, side));
        let view = capped_size(padded_w, padded_h);
        let (long, short) = (view.0.max(view.1), view.0.min(view.1));
        let window = if self.enable_patch {
            window_size(long, short, self.inclusive_window)
        } else {
            0
        };
        let crops = (window > 0).then(|| {
            let source = (crop_axis(view.0, window), crop_axis(view.1, window));
            CropGrid {
                window,
                source,
                columns: window_starts(source.0, window).len(),
                rows: window_starts(source.1, window).len(),
            }
        });
        CropPlan {
            square,
            view,
            crops,
        }
    }

    fn checked_plan(&self, width: u32, height: u32) -> Result<CropPlan, TransformError> {
        if width == 0 || height == 0 {
            return Err(TransformError::ShapeError(format!(
                "a {width}x{height} image has no view to resize"
            )));
        }
        let plan = self.plan(width, height);
        if let Some(side) = plan.square {
            // The square is pasted in full before the resize, as the reference does, so it is held
            // to the allocation limit the loader reserves every decoded image against.
            let square = u64::from(side);
            if let Some((bytes, limit)) =
                transforms::buffer_over_decoder_limit(square, square, transforms::RGB_PIXEL_BYTES)
            {
                return Err(TransformError::ShapeError(format!(
                    "a {width}x{height} image pads a {side}x{side} square of {bytes} bytes before its resize, above the {limit} bytes the image decoder admits for one decoded image"
                )));
            }
        }
        if plan.view.0 == 0 || plan.view.1 == 0 {
            return Err(TransformError::ShapeError(format!(
                "a {width}x{height} image is {}x{} under the {MAX_IMAGE_SIZE} px cap: no side to resize",
                plan.view.0, plan.view.1
            )));
        }
        let tokens = plan.num_tokens();
        if tokens > MAX_IMAGE_TOKENS {
            return Err(TransformError::ShapeError(format!(
                "a {width}x{height} image plans {} crops and {tokens} prompt tokens, above the {MAX_IMAGE_TOKENS} the serving engine publishes as its per-image maximum (a {MAX_IMAGE_SIZE}x{MAX_IMAGE_SIZE} image's; a larger item is admitted only under its batched-token budget, a deployment setting)",
                plan.num_patches()
            )));
        }
        Ok(plan)
    }

    fn normalized_square_bytes(
        &self,
        raw: &[u8],
        (width, height): (u32, u32),
        side: u32,
        planes: &mut Vec<f32>,
    ) -> Result<(), TransformError> {
        if (width, height) == (side, side) {
            let (pixels, _) = raw.as_chunks::<3>();
            // Eight pixels a step: an array a step keeps the extend trusted, so every float is
            // written once.
            let (eights, rest) = pixels.as_chunks::<8>();
            for (channel, table) in self.table.iter().enumerate() {
                let value = |pixel: [u8; 3]| table[usize::from(pixel[channel])];
                planes.extend(eights.iter().flat_map(|eight| eight.map(value)));
                planes.extend(rest.iter().map(|&pixel| value(pixel)));
            }
        } else {
            transforms::resize_bilinear_torch_aa_normalized(
                raw,
                width,
                height,
                side,
                side,
                &self.table,
                planes,
            )?;
        }
        Ok(())
    }

    fn resize_pil_pooled(
        raw: &[u8],
        src: (u32, u32),
        dst: (u32, u32),
    ) -> Result<Option<PooledFrame>, TransformError> {
        if src == dst {
            return Ok(None);
        }
        let len = (dst.0 as usize)
            .checked_mul(dst.1 as usize)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| {
                TransformError::ShapeError(format!(
                    "PIL bilinear RGB resize {}x{} overflows buffer size",
                    dst.0, dst.1
                ))
            })?;
        let mut frame = PooledFrame(buffer_pool::take_kept(len));
        transforms::resize_bilinear_pil_rgb_pooled_into(raw, src, dst, &mut frame.0)?;
        Ok(Some(frame))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "direct crop split helper receives grid geometry and reusable scratch"
    )]
    fn write_crops_with_splitter(
        &self,
        splitter: RgbSplitter,
        use_direct: bool,
        cut_raw: &[u8],
        (cut_w, cut_h): (u32, u32),
        grid: CropGrid,
        scratch: Option<&mut [u8]>,
        crops: &mut Vec<f32>,
        newlines: &mut Vec<i64>,
    ) -> Result<(), TransformError> {
        let black = [0_u8; 3];
        let columns = window_starts(grid.source.0, grid.window);
        let rows = window_starts(grid.source.1, grid.window);
        let side = PATCH_SIZE as usize;
        let mut direct = scratch
            .filter(|buf| use_direct && grid.window == PATCH_SIZE && buf.len() >= 3 * side * side);
        for (row, &y) in rows.iter().enumerate() {
            for (column, &x) in columns.iter().enumerate() {
                if let Some(buf) = direct.as_deref_mut() {
                    split_and_normalize_crop(
                        splitter,
                        cut_raw,
                        (cut_w as usize, cut_h as usize),
                        (x as usize, y as usize),
                        side,
                        buf,
                        crops,
                    );
                } else {
                    let crop = transforms::crop_rgb_bytes(
                        cut_raw,
                        cut_w,
                        cut_h,
                        x,
                        y,
                        grid.window,
                        grid.window,
                    );
                    let crop = if crop.dimensions() == (grid.window, grid.window) {
                        crop
                    } else {
                        transforms::paste_rgb(&crop, grid.window, grid.window, 0, 0, black)
                    };
                    self.normalized_square_bytes(
                        transforms::rgb_pixels(&crop),
                        crop.dimensions(),
                        PATCH_SIZE,
                        crops,
                    )?;
                }
                newlines.push(i64::from(
                    column + 1 == columns.len() && row + 1 < rows.len(),
                ));
            }
        }
        Ok(())
    }

    fn process(
        &self,
        image: &DynamicImage,
        plan: CropPlan,
        views: &mut Vec<f32>,
        crops: &mut Vec<f32>,
        newlines: &mut Vec<i64>,
    ) -> Result<(), TransformError> {
        // An RGB8 input is borrowed in its own container, which may be longer
        // than its pixels: every read of its bytes below ends at them.
        let source: Cow<'_, RgbImage> = match image {
            DynamicImage::ImageRgb8(rgb) => Cow::Borrowed(rgb),
            other => Cow::Owned(other.to_rgb8()),
        };
        let black = [0_u8; 3];
        let padded = match plan.square {
            Some(side) => Cow::Owned(transforms::paste_rgb(&source, side, side, 0, 0, black)),
            None => source,
        };
        let view_frame = Self::resize_pil_pooled(
            transforms::rgb_pixels(&padded),
            padded.dimensions(),
            plan.view,
        )?;
        let (view_raw, view_dim) = match &view_frame {
            Some(frame) => (frame.0.as_slice(), plan.view),
            None => (transforms::rgb_pixels(&padded), padded.dimensions()),
        };
        self.normalized_square_bytes(view_raw, view_dim, IMAGE_SIZE, views)?;

        if let Some(grid) = plan.crops {
            let cut_frame = Self::resize_pil_pooled(view_raw, view_dim, grid.source)?;
            let (cut_raw, cut_dim) = match &cut_frame {
                Some(frame) => (frame.0.as_slice(), grid.source),
                None => (view_raw, view_dim),
            };
            let side = PATCH_SIZE as usize;
            let use_direct = direct_crop_path_supported();
            // Deliberately fall back to the bit-identical scalar path on pool reserve refusal,
            // matching the existing per-crop allocation path.
            let mut crop_scratch = (use_direct && grid.window == PATCH_SIZE)
                .then(|| buffer_pool::try_take(3 * side * side).ok().map(PooledFrame))
                .flatten();
            self.write_crops_with_splitter(
                RgbSplitter::detect(),
                use_direct,
                cut_raw,
                cut_dim,
                grid,
                crop_scratch.as_mut().map(|frame| frame.0.as_mut_slice()),
                crops,
                newlines,
            )?;
        }
        Ok(())
    }
}

impl VisionPreProcessor for Step3VLProcessor {
    fn supports_per_image_preprocessing(&self) -> bool {
        true
    }

    fn default_mean(&self) -> [f64; 3] {
        NORM_MEAN
    }

    fn default_std(&self) -> [f64; 3] {
        NORM_STD
    }

    fn preprocess(
        &self,
        images: &[&DynamicImage],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        TransformError::if_empty(images)?;
        let side = IMAGE_SIZE as usize;
        let view_len = 3 * side * side;
        let patch = PATCH_SIZE as usize;
        // Every plan is checked, and the buffers sized from them, before any pixel moves: a refused
        // image costs nothing.
        let plans = images
            .iter()
            .map(|image| self.checked_plan(image.width(), image.height()))
            .collect::<Result<Vec<_>, _>>()?;
        let total_crops: usize = plans.iter().map(CropPlan::num_patches).sum();
        // A sent batch returns only its views' storage and a take gets the smallest kept buffer
        // that holds its ask, so the larger ask takes first.
        let views_len = images.len() * view_len;
        let crops_len = total_crops * 3 * patch * patch;
        let (mut views, mut crops) = if crops_len > views_len {
            let crops = scratch::take_f32_cap(crops_len);
            (scratch::take_f32_cap(views_len), crops)
        } else {
            let views = scratch::take_f32_cap(views_len);
            let crops = if total_crops == 0 {
                Vec::new()
            } else {
                scratch::take_f32_cap(crops_len)
            };
            (views, crops)
        };
        let mut newlines = Vec::with_capacity(total_crops);
        let mut counts = Vec::with_capacity(images.len());
        let mut features = Vec::with_capacity(images.len());
        let mut sizes = Vec::with_capacity(images.len());
        for (image, plan) in images.iter().zip(&plans) {
            self.process(image, *plan, &mut views, &mut crops, &mut newlines)?;
            counts.push(plan.num_patches() as i64);
            features.push(plan.num_features());
            sizes.push((image.width(), image.height()));
        }
        let encoder_input = Array4::from_shape_vec((images.len(), 3, side, side), views)
            .map_err(|error| TransformError::ShapeError(error.to_string()))?;
        let model_specific = HashMap::from([
            (
                PATCH_PIXEL_VALUES.to_string(),
                ModelSpecificValue::Tensor {
                    data: crops,
                    shape: vec![total_crops, 3, patch, patch],
                },
            ),
            (
                NUM_PATCHES.to_string(),
                ModelSpecificValue::IntTensor {
                    data: counts,
                    shape: vec![images.len()],
                },
            ),
            (
                PATCH_NEWLINE_MASK.to_string(),
                ModelSpecificValue::IntTensor {
                    data: newlines,
                    shape: vec![total_crops],
                },
            ),
        ]);
        Ok(PreprocessedEncoderInputs {
            encoder_input: encoder_input.into(),
            feature_token_counts: features,
            item_sizes: sizes,
            model_specific,
        })
    }

    /// The features of a `width` x `height` image, the count `preprocess`
    /// reports for it: the image tokens of its layout, not the layout's length.
    fn calculate_num_tokens(&self, width: u32, height: u32) -> Result<usize, TransformError> {
        Ok(self.checked_plan(width, height)?.num_features())
    }

    fn model_name(&self) -> &'static str {
        "step3_vl"
    }

    fn get_processed_size(&self) -> Option<(u32, u32)> {
        Some((IMAGE_SIZE, IMAGE_SIZE))
    }
}

#[cfg(test)]
mod tests {
    use image::{Rgb, RgbImage};
    use serde_json::json;

    use super::*;
    use crate::test_support::lcg_rgb_image;

    fn plan(width: u32, height: u32) -> CropPlan {
        Step3VLProcessor::new().plan(width, height)
    }

    const MAX_FEATURES: usize = 36 * PATCH_FEATURE_TOKENS + IMAGE_FEATURE_TOKENS;

    #[test]
    fn the_plan_counts_the_references_crops_newlines_and_tokens() {
        for (width, height, crops, newlines, tokens) in [
            (1, 1, 0, 0, 171),
            (7, 5, 0, 0, 171),
            (64, 48, 0, 0, 171),
            (640, 480, 0, 0, 171),
            (727, 500, 0, 0, 171),
            (728, 728, 4, 1, 504),
            (1024, 768, 4, 1, 504),
            (1920, 1080, 8, 1, 836),
            (600, 300, 2, 0, 337),
            (1000, 300, 2, 0, 337),
            (2000, 40, 50, 0, 4321),
            (40, 2000, 50, 49, 4370),
            (4000, 15, 36, 5, 3164),
            (10000, 10, 36, 5, 3164),
            (3, 900, 4, 1, 504),
            (4096, 2304, 24, 3, 2166),
            (3840, 2160, 24, 3, 2166),
            (8192, 8192, 36, 5, 3164),
        ] {
            let plan = plan(width, height);
            assert_eq!(plan.num_patches(), crops, "{width}x{height} crops");
            assert_eq!(plan.num_newlines(), newlines, "{width}x{height} newlines");
            assert_eq!(plan.num_tokens(), tokens, "{width}x{height} tokens");
            let features = crops * PATCH_FEATURE_TOKENS + IMAGE_FEATURE_TOKENS;
            assert_eq!(plan.num_features(), features, "{width}x{height} features");
            let counted = Step3VLProcessor::new().calculate_num_tokens(width, height);
            if tokens > MAX_IMAGE_TOKENS {
                assert!(counted.is_err(), "{width}x{height} refused");
            } else {
                assert_eq!(counted.unwrap(), features, "{width}x{height} counted");
            }
        }
    }

    #[test]
    fn the_plan_derives_the_references_sizes() {
        assert_eq!(
            plan(4000, 15),
            CropPlan {
                square: Some(4000),
                view: (3024, 3024),
                crops: Some(CropGrid {
                    window: 504,
                    source: (3024, 3024),
                    columns: 6,
                    rows: 6,
                }),
            }
        );
        assert_eq!(
            plan(1920, 1080),
            CropPlan {
                square: None,
                view: (1920, 1080),
                crops: Some(CropGrid {
                    window: 504,
                    source: (2016, 1008),
                    columns: 4,
                    rows: 2,
                }),
            }
        );
        assert_eq!(
            plan(1000, 300),
            CropPlan {
                square: None,
                view: (1000, 300),
                crops: Some(CropGrid {
                    window: 504,
                    source: (1008, 300),
                    columns: 2,
                    rows: 1,
                }),
            }
        );
        assert_eq!(
            plan(2000, 40),
            CropPlan {
                square: None,
                view: (2000, 40),
                crops: Some(CropGrid {
                    window: 40,
                    source: (2000, 40),
                    columns: 50,
                    rows: 1,
                }),
            }
        );
        assert_eq!(
            plan(8192, 8192),
            CropPlan {
                square: None,
                view: (3024, 3024),
                crops: Some(CropGrid {
                    window: 504,
                    source: (3024, 3024),
                    columns: 6,
                    rows: 6,
                }),
            }
        );
        assert_eq!(plan(640, 480).crops, None);
    }

    /// The rule compares a floating point fraction with 0.2: 2.2 - 2 reads just over it and rounds
    /// up, 8.2 - 8 just under it and rounds down.
    #[test]
    fn a_side_one_fifth_past_whole_windows_rounds_as_the_fraction_reads() {
        for (width, height, window, source, columns, rows) in [
            (660, 300, 300, (900, 300), 3, 1),
            (300, 660, 300, (300, 900), 1, 3),
            (480, 150, 150, (600, 150), 4, 1),
            (2100, 500, 500, (2500, 500), 5, 1),
            (2460, 300, 300, (2400, 300), 8, 1),
            (661, 300, 300, (900, 300), 3, 1),
            (659, 300, 300, (600, 300), 2, 1),
        ] {
            assert_eq!(
                plan(width, height).crops,
                Some(CropGrid {
                    window,
                    source,
                    columns,
                    rows,
                }),
                "{width}x{height}"
            );
        }
    }

    #[test]
    fn window_starts_follow_the_references_sliding_window() {
        assert_eq!(window_starts(1008, 504), vec![0, 504]);
        assert_eq!(window_starts(1000, 504), vec![0, 496]);
        assert_eq!(window_starts(300, 504), vec![0]);
        assert_eq!(window_starts(504, 504), vec![0]);
        assert_eq!(window_starts(2000, 40).len(), 50);
    }

    #[test]
    fn the_model_config_switches_the_crops_off() {
        let none = PreProcessorConfig::default();
        let processor = Step3VLProcessor::from_configs(
            &json!({"vision_config": {"enable_patch": false}}),
            &none,
        );
        assert!(!processor.enable_patch);
        let plan = processor.plan(1920, 1080);
        assert_eq!(plan.crops, None);
        assert_eq!(plan.num_tokens(), 171);
        assert_eq!(plan.num_features(), IMAGE_FEATURE_TOKENS);
        assert!(Step3VLProcessor::from_configs(&json!({"vision_config": {}}), &none).enable_patch);
    }

    #[test]
    fn a_short_side_under_the_window_reads_black_past_the_image() {
        let processor = Step3VLProcessor::new();
        let image = DynamicImage::ImageRgb8(RgbImage::from_pixel(1000, 300, Rgb([200, 100, 50])));
        let out = processor.preprocess(&[&image]).unwrap();
        assert_eq!(out.encoder_input.shape(), &[1, 3, 728, 728]);
        assert_eq!(
            out.feature_token_counts,
            vec![2 * PATCH_FEATURE_TOKENS + IMAGE_FEATURE_TOKENS]
        );
        assert_eq!(out.item_sizes, vec![(1000, 300)]);
        let Some(ModelSpecificValue::Tensor { data, shape }) =
            out.model_specific.get(PATCH_PIXEL_VALUES)
        else {
            panic!("the crops tensor");
        };
        assert_eq!(shape, &[2, 3, 504, 504]);
        let black = processor.table[0][0];
        let crop_len = 3 * 504 * 504;
        let first = &data[..crop_len];
        assert_eq!(first[0], processor.table[0][200]);
        assert_eq!(first[299 * 504], processor.table[0][200]);
        assert_eq!(first[300 * 504], black);
        assert_eq!(first[503 * 504 + 503], black);
        assert!(matches!(
            out.model_specific.get(NUM_PATCHES),
            Some(ModelSpecificValue::IntTensor { data, shape }) if data == &[2] && shape == &[1]
        ));
        assert!(matches!(
            out.model_specific.get(PATCH_NEWLINE_MASK),
            Some(ModelSpecificValue::IntTensor { data, shape }) if data == &[0, 0] && shape == &[2]
        ));
    }

    #[test]
    fn an_image_of_the_side_appends_its_bytes_through_the_table() {
        let processor = Step3VLProcessor::new();
        for side in 1..=9_u32 {
            let bytes: Vec<u8> = (0..3 * side * side).map(|i| (i * 37 % 256) as u8).collect();
            let rgb = RgbImage::from_raw(side, side, bytes.clone()).unwrap();
            let mut planes = vec![-1.0];
            processor
                .normalized_square_bytes(
                    transforms::rgb_pixels(&rgb),
                    rgb.dimensions(),
                    side,
                    &mut planes,
                )
                .unwrap();
            let pixels = (side * side) as usize;
            assert_eq!(planes.len(), 1 + 3 * pixels, "side {side}");
            assert_eq!(planes[0], -1.0, "side {side}");
            for channel in 0..3 {
                for pixel in 0..pixels {
                    let byte = bytes[3 * pixel + channel];
                    assert_eq!(
                        planes[1 + channel * pixels + pixel].to_bits(),
                        processor.table[channel][usize::from(byte)].to_bits(),
                        "side {side}, channel {channel}, pixel {pixel}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_batch_lays_the_views_and_crops_back_to_back() {
        let processor = Step3VLProcessor::new();
        let small = DynamicImage::ImageRgb8(RgbImage::from_pixel(64, 48, Rgb([10, 20, 30])));
        let frame = DynamicImage::ImageRgb8(RgbImage::from_pixel(1920, 1080, Rgb([40, 50, 60])));
        let out = processor.preprocess(&[&small, &frame]).unwrap();
        assert_eq!(out.encoder_input.shape(), &[2, 3, 728, 728]);
        assert_eq!(
            out.feature_token_counts,
            vec![
                IMAGE_FEATURE_TOKENS,
                8 * PATCH_FEATURE_TOKENS + IMAGE_FEATURE_TOKENS
            ]
        );
        assert!(matches!(
            out.model_specific.get(NUM_PATCHES),
            Some(ModelSpecificValue::IntTensor { data, .. }) if data == &[0, 8]
        ));
        assert!(matches!(
            out.model_specific.get(PATCH_NEWLINE_MASK),
            Some(ModelSpecificValue::IntTensor { data, .. }) if data == &[0, 0, 0, 1, 0, 0, 0, 0]
        ));
        assert!(matches!(
            out.model_specific.get(PATCH_PIXEL_VALUES),
            Some(ModelSpecificValue::Tensor { shape, .. }) if shape == &[8, 3, 504, 504]
        ));
        let single = processor.preprocess(&[&frame]).unwrap();
        let both = out.encoder_input.flat_f32();
        assert_eq!(&both[3 * 728 * 728..], &single.encoder_input.flat_f32()[..]);
    }

    /// An image with no crops still carries the crops tensor, empty, as the
    /// reference emits it, so the engine takes the pixel path.
    #[test]
    fn an_image_without_crops_carries_an_empty_crops_tensor() {
        let image = DynamicImage::ImageRgb8(RgbImage::from_pixel(640, 480, Rgb([1, 2, 3])));
        let out = Step3VLProcessor::new().preprocess(&[&image]).unwrap();
        assert!(matches!(
            out.model_specific.get(PATCH_PIXEL_VALUES),
            Some(ModelSpecificValue::Tensor { data, shape }) if data.is_empty() && shape == &[0, 3, 504, 504]
        ));
        assert!(matches!(
            out.model_specific.get(PATCH_NEWLINE_MASK),
            Some(ModelSpecificValue::IntTensor { data, shape }) if data.is_empty() && shape == &[0]
        ));
    }

    fn processed(
        processor: &Step3VLProcessor,
        image: &DynamicImage,
    ) -> (Vec<f32>, Vec<f32>, Vec<i64>) {
        let (width, height) = (image.width(), image.height());
        let plan = processor.checked_plan(width, height).unwrap();
        let (mut view, mut crops, mut newlines) = (Vec::new(), Vec::new(), Vec::new());
        processor
            .process(image, plan, &mut view, &mut crops, &mut newlines)
            .unwrap();
        (view, crops, newlines)
    }

    fn assert_a_longer_container_processes_as_its_image(width: u32, height: u32, crops: bool) {
        let processor = Step3VLProcessor::with_crops(crops);
        let exact = lcg_rgb_image(width, height, 5);
        let mut container = exact.to_rgb8().into_raw();
        container.extend_from_slice(&[0xAB; 7]);
        let longer = RgbImage::from_raw(width, height, container).unwrap();
        let longer = DynamicImage::ImageRgb8(longer);

        assert_eq!(
            processed(&processor, &longer),
            processed(&processor, &exact)
        );
    }

    #[test]
    fn a_longer_container_gives_the_planes_of_a_view_size_image() {
        assert_a_longer_container_processes_as_its_image(728, 728, false);
    }

    #[test]
    fn a_longer_container_resizes_to_the_view_as_its_image() {
        assert_a_longer_container_processes_as_its_image(600, 400, true);
    }

    #[test]
    fn a_longer_container_resizes_under_the_cap_as_its_image() {
        assert_a_longer_container_processes_as_its_image(3025, 32, false);
    }

    #[test]
    fn a_longer_container_resizes_for_the_crops_as_its_image() {
        assert_a_longer_container_processes_as_its_image(728, 728, true);
    }

    #[test]
    fn an_empty_batch_and_a_zero_sized_image_are_refused() {
        let processor = Step3VLProcessor::new();
        assert!(matches!(
            processor.preprocess(&[]),
            Err(TransformError::EmptyBatch)
        ));
        assert!(processor.calculate_num_tokens(0, 10).is_err());
    }

    #[test]
    fn a_plan_past_the_engines_declared_image_is_refused_before_any_pixel_moves() {
        let processor = Step3VLProcessor::new();
        assert_eq!(processor.plan(3024, 3024).num_tokens(), MAX_IMAGE_TOKENS);
        assert_eq!(
            processor.calculate_num_tokens(3024, 3024).unwrap(),
            MAX_FEATURES
        );
        assert_eq!(processor.plan(3024, 84).num_tokens(), MAX_IMAGE_TOKENS - 5);
        assert_eq!(
            processor.calculate_num_tokens(3024, 84).unwrap(),
            MAX_FEATURES
        );
        let error = processor
            .calculate_num_tokens(6048, 64)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("6048x64")
                && error.contains("95 crops")
                && error.contains("8056 prompt tokens")
                && error.contains("3164"),
            "{error}"
        );
        let error = processor
            .calculate_num_tokens(96768, 32)
            .unwrap_err()
            .to_string();
        assert!(error.contains("3024 crops"), "{error}");
        let error = processor
            .calculate_num_tokens(100_000, 32)
            .unwrap_err()
            .to_string();
        assert!(error.contains("3024x0"), "{error}");
        // The preprocessing refuses the same images, before any tensor is built.
        let thin = DynamicImage::new_rgb8(6048, 64);
        assert!(processor.preprocess(&[&thin]).is_err());
        let edge = DynamicImage::new_rgb8(96_768, 32);
        assert!(processor.preprocess(&[&edge]).is_err());
    }

    #[test]
    fn a_thin_images_square_pad_is_held_to_the_decoders_allocation_limit() {
        let processor = Step3VLProcessor::new();
        let limit = image::Limits::default().max_alloc.unwrap();
        assert_eq!(limit, 512 * 1024 * 1024);
        assert_eq!(processor.plan(10_000, 10).square, Some(10_000));
        assert_eq!(
            processor.calculate_num_tokens(10_000, 10).unwrap(),
            MAX_FEATURES
        );
        // The last square inside the limit (536832387 bytes) and the first past it.
        assert_eq!(
            processor.calculate_num_tokens(13_377, 31).unwrap(),
            MAX_FEATURES
        );
        let error = processor
            .calculate_num_tokens(13_378, 31)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("13378x31")
                && error.contains("13378x13378 square")
                && error.contains("536912652 bytes")
                && error.contains("536870912"),
            "{error}"
        );
        let error = processor
            .calculate_num_tokens(100_000, 31)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("100000x100000 square") && error.contains("30000000000 bytes"),
            "{error}"
        );
        let error = processor
            .calculate_num_tokens(65_535, 31)
            .unwrap_err()
            .to_string();
        assert!(error.contains("12884508675 bytes"), "{error}");
        for (width, height) in [(100_000, 31), (65_535, 31), (31, 100_000)] {
            let strip = DynamicImage::new_rgb8(width, height);
            assert!(processor.preprocess(&[&strip]).is_err(), "{width}x{height}");
        }
    }

    #[test]
    fn pooled_cut_view_and_crop_scratch_reuse_seeded_buffers() {
        use crate::{
            buffer_pool::{allocation_capacity, with_pool, BufferPool},
            test_support::lcg_bytes,
            vision::execution::{on_caller, PARALLEL_MIN_BYTES},
        };
        static SEEDED_CUT_POOL: BufferPool = BufferPool::new();
        static BATCH_POOL: BufferPool = BufferPool::new();
        static VIEW_POOL: BufferPool = BufferPool::new();

        let crops_bits = |mut out: PreprocessedEncoderInputs| -> Vec<u32> {
            match out.model_specific.remove(PATCH_PIXEL_VALUES) {
                Some(ModelSpecificValue::Tensor { data, .. }) => {
                    data.into_iter().map(f32::to_bits).collect()
                }
                other => panic!("unexpected crops tensor: {other:?}"),
            }
        };
        let processor = Step3VLProcessor::new();
        let img_v = DynamicImage::ImageRgb8(
            RgbImage::from_raw(1008, 1009, lcg_bytes(1008 * 1009 * 3, 11)).expect("img_v"),
        );
        let img_h = DynamicImage::ImageRgb8(
            RgbImage::from_raw(1513, 504, lcg_bytes(1513 * 504 * 3, 17)).expect("img_h"),
        );
        let cut_v_bytes = 1008 * 1008 * 3;
        let cut_h_bytes = 1512 * 504 * 3;
        let cut_cap = allocation_capacity(cut_v_bytes);
        assert_eq!(cut_cap, allocation_capacity(cut_h_bytes));

        let ref_cut_v = transforms::resize_bilinear_pil_rgb(
            img_v.as_rgb8().expect("v").as_raw(),
            1008,
            1009,
            1008,
            1008,
        )
        .expect("ref cut v");
        let ref_cut_h = transforms::resize_bilinear_pil_rgb(
            img_h.as_rgb8().expect("h").as_raw(),
            1513,
            504,
            1512,
            504,
        )
        .expect("ref cut h");

        let seeded = vec![0xA5_u8; cut_cap];
        let ptr = seeded.as_ptr();
        SEEDED_CUT_POOL.recycle(seeded);
        assert_eq!(SEEDED_CUT_POOL.trim_if_quiet(), 0);
        let Some(frame) = with_pool(&SEEDED_CUT_POOL, || {
            on_caller(|| {
                Step3VLProcessor::resize_pil_pooled(
                    img_v.as_rgb8().expect("v").as_raw(),
                    (1008, 1009),
                    (1008, 1008),
                )
            })
        })
        .expect("pooled resize ok") else {
            panic!("expected pooled frame");
        };
        assert_eq!(SEEDED_CUT_POOL.held(), 0, "resize must take seeded buffer");
        assert_eq!(frame.0.as_ptr(), ptr, "resize must reuse seeded buffer");
        assert_eq!(frame.0.capacity(), cut_cap);
        assert_eq!(frame.0.as_slice(), ref_cut_v.as_raw().as_slice());
        with_pool(&SEEDED_CUT_POOL, || drop(frame));
        assert_eq!(SEEDED_CUT_POOL.trim_if_quiet(), 0);
        assert_eq!(SEEDED_CUT_POOL.held(), cut_cap);

        let want_batch = with_pool(&BATCH_POOL, || {
            let mut bits = crops_bits(
                processor
                    .preprocess(&[&DynamicImage::ImageRgb8(ref_cut_v)])
                    .expect("ref v"),
            );
            bits.extend_from_slice(&crops_bits(
                processor
                    .preprocess(&[&DynamicImage::ImageRgb8(ref_cut_h)])
                    .expect("ref h"),
            ));
            bits
        });
        let crop_scratch_cap = if host_expects_direct_crop_path() {
            allocation_capacity(3 * PATCH_SIZE as usize * PATCH_SIZE as usize)
        } else {
            0
        };
        assert_eq!(BATCH_POOL.held(), crop_scratch_cap);

        let batch_seeded = vec![0xA5_u8; cut_cap];
        let batch_ptr = batch_seeded.as_ptr();
        BATCH_POOL.recycle(batch_seeded);
        assert_eq!(BATCH_POOL.trim_if_quiet(), 0);
        let batch_out = with_pool(&BATCH_POOL, || {
            on_caller(|| processor.preprocess(&[&img_v, &img_h]))
        })
        .expect("batch preprocess ok");
        assert_eq!(
            (BATCH_POOL.trim_if_quiet(), BATCH_POOL.held()),
            (0, cut_cap + crop_scratch_cap)
        );
        let batch_reused = BATCH_POOL.take(cut_h_bytes);
        assert_eq!(batch_reused.as_ptr(), batch_ptr);
        BATCH_POOL.recycle(batch_reused);
        assert_eq!(crops_bits(batch_out), want_batch, "stale/poisoned cut leak");

        let no_crops = Step3VLProcessor::with_crops(false);
        let view_img = DynamicImage::ImageRgb8(
            RgbImage::from_raw(3025, 252, lcg_bytes(3025 * 252 * 3, 23)).expect("view_img"),
        );
        let view_dim = no_crops.plan(3025, 252).view;
        assert_eq!(no_crops.plan(view_dim.0, view_dim.1).view, view_dim);
        let view_bytes = view_dim.0 as usize * view_dim.1 as usize * 3;
        let ref_view = transforms::resize_bilinear_pil_rgb(
            view_img.as_rgb8().expect("view").as_raw(),
            3025,
            252,
            view_dim.0,
            view_dim.1,
        )
        .expect("ref view");
        let view_bits = |out: PreprocessedEncoderInputs| -> Vec<u32> {
            out.encoder_input
                .as_f32()
                .iter()
                .map(|v| v.to_bits())
                .collect()
        };
        let want_view = with_pool(&VIEW_POOL, || {
            view_bits(
                no_crops
                    .preprocess(&[&DynamicImage::ImageRgb8(ref_view)])
                    .expect("ref view preprocess"),
            )
        });
        assert_eq!(VIEW_POOL.held(), 0);
        let view_seeded = vec![0xA5_u8; allocation_capacity(view_bytes)];
        let view_ptr = view_seeded.as_ptr();
        VIEW_POOL.recycle(view_seeded);
        assert_eq!(VIEW_POOL.trim_if_quiet(), 0);
        let view_out = with_pool(&VIEW_POOL, || {
            on_caller(|| no_crops.preprocess(&[&view_img]))
        })
        .expect("view resize ok");
        assert_eq!(VIEW_POOL.trim_if_quiet(), 0, "view resize must use pool");
        let view_reused = VIEW_POOL.take(view_bytes);
        assert_eq!(view_reused.as_ptr(), view_ptr);
        VIEW_POOL.recycle(view_reused);
        assert_eq!(view_bits(view_out), want_view, "view poison leak");

        let par_src = lcg_bytes(1513 * 1009 * 3, 53);
        let mut par_out = vec![0xA5_u8; 1512 * 1008 * 3];
        assert!(
            transforms::pil_both_work_bytes(par_src.len(), par_out.len(), 2) >= PARALLEL_MIN_BYTES,
            "parallel resize fixture must clear the split floor"
        );
        transforms::resize_bilinear_pil_rgb_pooled_into(
            &par_src,
            (1513, 1009),
            (1512, 1008),
            &mut par_out,
        )
        .expect("parallel pooled resize ok");
        let par_ref = on_caller(|| {
            transforms::resize_bilinear_pil_rgb(&par_src, 1513, 1009, 1512, 1008)
                .expect("parallel ref ok")
                .into_raw()
        });
        assert_eq!(par_out, par_ref);

        static SHORT_CUT_POOL: BufferPool = BufferPool::new();
        let s_img =
            DynamicImage::ImageRgb8(RgbImage::from_raw(40, 700, lcg_bytes(84_000, 59)).expect("s"));
        let s_cut = transforms::resize_bilinear_pil_rgb(
            s_img.as_rgb8().expect("s").as_raw(),
            40,
            700,
            40,
            720,
        )
        .expect("short ref cut");
        let s_want = with_pool(&SHORT_CUT_POOL, || {
            crops_bits(
                processor
                    .preprocess(&[&DynamicImage::ImageRgb8(s_cut)])
                    .expect("short ref"),
            )
        });
        assert_eq!(SHORT_CUT_POOL.held(), 0);
        let s_seed = vec![0xA5_u8; buffer_pool::SMALLEST];
        let s_ptr = s_seed.as_ptr();
        SHORT_CUT_POOL.recycle(s_seed);
        assert_eq!(SHORT_CUT_POOL.trim_if_quiet(), 0);
        let s_out = with_pool(&SHORT_CUT_POOL, || {
            on_caller(|| processor.preprocess(&[&s_img]))
        })
        .expect("s");
        assert_eq!(
            (SHORT_CUT_POOL.trim_if_quiet(), SHORT_CUT_POOL.held()),
            (0, buffer_pool::SMALLEST)
        );
        let s_re = SHORT_CUT_POOL.take_kept(40 * 720 * 3);
        assert_eq!(s_re.as_ptr(), s_ptr);
        SHORT_CUT_POOL.recycle(s_re);
        assert_eq!(crops_bits(s_out), s_want, "short cut poison leak");
    }

    fn host_expects_direct_crop_path() -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            std::is_x86_feature_detected!("avx2")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    #[test]
    fn direct_crop_split_path_pin_edges_fallback_non_avx2_and_poison() {
        use crate::{
            buffer_pool::{allocation_capacity, with_pool, BufferPool},
            test_support::lcg_bytes,
            vision::execution::on_caller,
        };

        let processor = Step3VLProcessor::new();
        let side = PATCH_SIZE as usize;
        let scratch_len = 3 * side * side;
        let scratch_cap = allocation_capacity(scratch_len);
        let direct_supported = host_expects_direct_crop_path();
        let direct_count = || DIRECT_CROP_SPLIT_CALLS.with(std::cell::Cell::get);

        // 1. Direct extend_normalized_channel matches processor.table across all 3 channels x 256
        // bytes and on a non-multiple-of-32 tail (32 + 5 bytes).
        let all_bytes: Vec<u8> = (0..=255_u8).collect();
        for c in 0..3 {
            let mut ch_out = Vec::new();
            extend_normalized_channel(&all_bytes, NORM_MEAN_F32[c], NORM_STD_F32[c], &mut ch_out);
            let want: Vec<u32> = processor.table[c].iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                ch_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want,
                "channel {c} direct normalize must equal processor.table bit-for-bit"
            );
        }
        let tail_in: Vec<u8> = (0..37_u8).map(|i| i.wrapping_mul(7)).collect();
        let mut tail_out = Vec::new();
        extend_normalized_channel(&tail_in, NORM_MEAN_F32[0], NORM_STD_F32[0], &mut tail_out);
        let tail_want: Vec<u32> = tail_in
            .iter()
            .map(|&b| processor.table[0][usize::from(b)].to_bits())
            .collect();
        assert_eq!(
            tail_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            tail_want,
            "extend_normalized_channel tail remainder must match bit-for-bit"
        );

        // 2. Image smaller than one crop (400x300): zero crops, direct path must not run.
        let small = DynamicImage::ImageRgb8(
            RgbImage::from_raw(400, 300, lcg_bytes(400 * 300 * 3, 7)).expect("small"),
        );
        let b0 = direct_count();
        let small_out = processor.preprocess(&[&small]).expect("small ok");
        assert_eq!(
            direct_count() - b0,
            0,
            "no-crop image must not call direct splitter"
        );
        assert!(matches!(
            small_out.model_specific.get(PATCH_PIXEL_VALUES),
            Some(ModelSpecificValue::Tensor { data, .. }) if data.is_empty()
        ));

        // 3. Edge crops (right, bottom, bottom-right corner) + pool-empty fallback + non-AVX2 arm
        // + non-PATCH_SIZE window, pinned bit-for-bit against scalar with poisoned scratch.
        for (cut_w, cut_h, seed) in [
            (1_008_u32, 1_008_u32, 13_u32), // exact 2x2 interior crops
            (700, 620, 19),                 // overlapping sliding-window crops
            (40, 720, 29),                  // width < 504: right margin padding
            (720, 40, 31),                  // height < 504: bottom margin padding
        ] {
            let raw = lcg_bytes(cut_w as usize * cut_h as usize * 3, seed);
            let grid = CropGrid {
                source: (cut_w, cut_h),
                window: PATCH_SIZE,
                columns: window_starts(cut_w, PATCH_SIZE).len(),
                rows: window_starts(cut_h, PATCH_SIZE).len(),
            };
            let expected_crops = grid.columns * grid.rows;

            // Scalar reference (non-AVX2 arm: use_direct = false, scalar splitter).
            let mut ref_crops = Vec::new();
            let mut ref_nl = Vec::new();
            let mut unused_buf = vec![0xA5_u8; scratch_len];
            let b_ref = direct_count();
            processor
                .write_crops_with_splitter(
                    RgbSplitter::scalar(),
                    false,
                    &raw,
                    (cut_w, cut_h),
                    grid,
                    Some(&mut unused_buf),
                    &mut ref_crops,
                    &mut ref_nl,
                )
                .expect("non-avx2 arm ok");
            assert_eq!(
                direct_count() - b_ref,
                0,
                "non-AVX2 arm must stay on scalar path"
            );
            let ref_bits: Vec<u32> = ref_crops.iter().map(|v| v.to_bits()).collect();

            // Pool-empty fallback (scratch = None, even when use_direct = true).
            let mut fb_crops = Vec::new();
            let mut fb_nl = Vec::new();
            let b_fb = direct_count();
            processor
                .write_crops_with_splitter(
                    RgbSplitter::detect(),
                    true,
                    &raw,
                    (cut_w, cut_h),
                    grid,
                    None,
                    &mut fb_crops,
                    &mut fb_nl,
                )
                .expect("pool-empty fallback ok");
            assert_eq!(
                direct_count() - b_fb,
                0,
                "missing scratch frame must fall back to scalar path"
            );
            assert_eq!(
                fb_crops.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                ref_bits
            );
            assert_eq!(fb_nl, ref_nl);

            // Direct path with alternating poisoned scratch (0xA5 and 0x5A): every byte written.
            for poison in [0xA5_u8, 0x5A_u8] {
                let mut poisoned = vec![poison; scratch_len];
                let mut got_crops = Vec::new();
                let mut got_nl = Vec::new();
                let b_dir = direct_count();
                processor
                    .write_crops_with_splitter(
                        RgbSplitter::detect(),
                        true,
                        &raw,
                        (cut_w, cut_h),
                        grid,
                        Some(&mut poisoned),
                        &mut got_crops,
                        &mut got_nl,
                    )
                    .expect("direct crop split ok");
                assert_eq!(
                    direct_count() - b_dir,
                    expected_crops,
                    "direct path must split every crop ({cut_w}x{cut_h})"
                );
                assert_eq!(
                    got_crops.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    ref_bits,
                    "poison={poison:#x} {cut_w}x{cut_h} direct vs scalar mismatch"
                );
                assert_eq!(got_nl, ref_nl);
            }
        }

        // 4. Nonzero origin (x=60, y=50) overhanging both right and bottom edges on 540x530.
        let corner_raw = lcg_bytes(540 * 530 * 3, 35);
        let corner_crop =
            transforms::crop_rgb_bytes(&corner_raw, 540, 530, 60, 50, PATCH_SIZE, PATCH_SIZE);
        let corner_padded =
            transforms::paste_rgb(&corner_crop, PATCH_SIZE, PATCH_SIZE, 0, 0, [0; 3]);
        let mut corner_want = Vec::new();
        processor
            .normalized_square_bytes(
                transforms::rgb_pixels(&corner_padded),
                corner_padded.dimensions(),
                PATCH_SIZE,
                &mut corner_want,
            )
            .expect("corner ref ok");
        let corner_want_bits: Vec<u32> = corner_want.iter().map(|v| v.to_bits()).collect();
        for poison in [0xA5_u8, 0x5A_u8] {
            let mut corner_buf = vec![poison; scratch_len];
            let mut corner_got = Vec::new();
            let b_corner = direct_count();
            split_and_normalize_crop(
                RgbSplitter::detect(),
                &corner_raw,
                (540, 530),
                (60, 50),
                side,
                &mut corner_buf,
                &mut corner_got,
            );
            assert_eq!(direct_count() - b_corner, 1);
            assert_eq!(
                corner_got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                corner_want_bits,
                "nonzero-origin double-overhang mismatch poison={poison:#x}"
            );
        }

        // 5. Non-PATCH_SIZE window must stay on fallback even with scratch and use_direct = true.
        let win_grid = CropGrid {
            source: (600, 600),
            window: 300,
            columns: 2,
            rows: 2,
        };
        let win_raw = lcg_bytes(600 * 600 * 3, 37);
        let mut win_buf = vec![0xA5_u8; scratch_len];
        let mut win_crops = Vec::new();
        let mut win_nl = Vec::new();
        let b_win = direct_count();
        processor
            .write_crops_with_splitter(
                RgbSplitter::detect(),
                true,
                &win_raw,
                (600, 600),
                win_grid,
                Some(&mut win_buf),
                &mut win_crops,
                &mut win_nl,
            )
            .expect("non-patch window ok");
        assert_eq!(
            direct_count() - b_win,
            0,
            "window != PATCH_SIZE must not enter direct splitter"
        );
        assert_eq!(
            win_crops.len(),
            4 * 3 * side * side,
            "fallback must still emit every planned crop"
        );
        assert_eq!(win_nl.len(), 4);

        // 5b. Short scratch falls through to fallback and emits every planned crop.
        let short_grid = CropGrid {
            source: (1_008, 504),
            window: PATCH_SIZE,
            columns: 2,
            rows: 1,
        };
        let short_raw = lcg_bytes(1_008 * 504 * 3, 41);
        let mut short_buf = vec![0xA5_u8; scratch_len - 1];
        let mut short_crops = Vec::new();
        let mut short_nl = Vec::new();
        let b_short = direct_count();
        processor
            .write_crops_with_splitter(
                RgbSplitter::detect(),
                true,
                &short_raw,
                (1_008, 504),
                short_grid,
                Some(&mut short_buf),
                &mut short_crops,
                &mut short_nl,
            )
            .expect("short scratch fallback ok");
        assert_eq!(direct_count() - b_short, 0, "short scratch must use scalar");
        assert_eq!(short_crops.len(), 2 * 3 * side * side);
        assert_eq!(short_nl.len(), 2);

        // 6. End-to-end poisoned-pool preprocess on exact 1008x1008 (zero resize takes):
        // crop scratch is the sole byte-pool take, reusing the seeded 1 MiB frame directly.
        static POISON_CROP_POOL: BufferPool = BufferPool::new();
        static CLEAN_CROP_POOL: BufferPool = BufferPool::new();
        let exact = DynamicImage::ImageRgb8(
            RgbImage::from_raw(1_008, 1_008, lcg_bytes(1_008 * 1_008 * 3, 43)).expect("exact"),
        );
        let exact_plan = processor
            .checked_plan(1_008, 1_008)
            .expect("1008x1008 plan");
        assert!(exact_plan.square.is_none());
        assert_eq!(exact_plan.view, (1_008, 1_008));
        let exact_grid = exact_plan.crops.expect("1008x1008 crops");
        assert_eq!(exact_grid.source, (1_008, 1_008));
        let exact_crops = exact_grid.columns * exact_grid.rows;
        let clean_out = with_pool(&CLEAN_CROP_POOL, || {
            on_caller(|| processor.preprocess(&[&exact]))
        })
        .expect("clean 1008x1008 ok");
        let extract_crop_bits = |out: &PreprocessedEncoderInputs| -> Vec<u32> {
            match out.model_specific.get(PATCH_PIXEL_VALUES) {
                Some(ModelSpecificValue::Tensor { data, .. }) => {
                    data.iter().map(|v| v.to_bits()).collect()
                }
                other => panic!("missing patch_pixel_values: {other:?}"),
            }
        };
        let clean_bits = extract_crop_bits(&clean_out);
        for poison in [0xA5_u8, 0x5A_u8] {
            let _ = POISON_CROP_POOL.trim_if_quiet() + POISON_CROP_POOL.trim_if_quiet();
            let seeded = vec![poison; scratch_cap];
            let seeded_ptr = seeded.as_ptr();
            POISON_CROP_POOL.recycle(seeded);
            assert_eq!(POISON_CROP_POOL.trim_if_quiet(), 0);
            let b_ex = direct_count();
            let ex_out = with_pool(&POISON_CROP_POOL, || {
                on_caller(|| processor.preprocess(&[&exact]))
            })
            .expect("1008x1008 preprocess ok");
            let want_ex_calls = if direct_supported { exact_crops } else { 0 };
            assert_eq!(
                direct_count() - b_ex,
                want_ex_calls,
                "1008x1008 preprocess must take direct splitter on AVX2 only"
            );
            if direct_supported {
                assert_eq!(
                    POISON_CROP_POOL.trim_if_quiet(),
                    0,
                    "crop scratch must take and return the seeded 1 MiB frame"
                );
                let taken = POISON_CROP_POOL.take(scratch_len);
                assert_eq!(
                    taken.as_ptr(),
                    seeded_ptr,
                    "direct path must reuse seeded 1 MiB frame"
                );
                POISON_CROP_POOL.recycle(taken);
            } else {
                assert_eq!(
                    POISON_CROP_POOL.trim_if_quiet(),
                    scratch_cap,
                    "non-AVX2 path must leave seeded 1 MiB frame untouched"
                );
            }
            assert_eq!(
                extract_crop_bits(&ex_out),
                clean_bits,
                "poisoned 1 MiB pool run ({poison:#x}) must match unpoisoned crop floats bit-for-bit"
            );
        }
    }

    #[test]
    fn mid_request_error_returns_taken_buffers_once() {
        use crate::{
            buffer_pool::{allocation_capacity, with_pool, BufferPool},
            test_support::lcg_bytes,
            vision::execution::on_caller,
        };
        static ERR_POOL: BufferPool = BufferPool::new();
        static PREFLIGHT_POOL: BufferPool = BufferPool::new();

        let cap = allocation_capacity(1008 * 1008 * 3);
        let seeded = vec![0xA5_u8; cap];
        let ptr = seeded.as_ptr();
        ERR_POOL.recycle(seeded);
        assert_eq!(ERR_POOL.trim_if_quiet(), 0);
        assert!(with_pool(&ERR_POOL, || {
            on_caller(|| Step3VLProcessor::resize_pil_pooled(&[0_u8; 3], (2, 2), (1008, 1008)))
        })
        .is_err());
        assert_eq!(ERR_POOL.trim_if_quiet(), 0, "guard must return on error");
        assert_eq!(ERR_POOL.held(), cap, "error must return buffer once");
        let reused = ERR_POOL.take(1008 * 1008 * 3);
        assert_eq!(reused.as_ptr(), ptr);
        ERR_POOL.recycle(reused);

        let processor = Step3VLProcessor::new();
        let valid = DynamicImage::ImageRgb8(
            RgbImage::from_raw(1008, 1009, lcg_bytes(1008 * 1009 * 3, 31)).expect("valid"),
        );
        let refused = DynamicImage::new_rgb8(6048, 64);
        PREFLIGHT_POOL.recycle(vec![0xA5_u8; cap]);
        assert_eq!(PREFLIGHT_POOL.trim_if_quiet(), 0);
        assert!(with_pool(&PREFLIGHT_POOL, || {
            on_caller(|| processor.preprocess(&[&valid, &refused]))
        })
        .is_err());
        assert_eq!(
            PREFLIGHT_POOL.trim_if_quiet(),
            cap,
            "a refused batch neither takes nor leaks the seeded buffer"
        );
        assert_eq!(PREFLIGHT_POOL.held(), 0);
    }

    #[test]
    fn roads_without_pil_resize_hold_at_most_the_crop_scratch() {
        use crate::{
            buffer_pool::{with_pool, BufferPool},
            test_support::lcg_bytes,
            vision::execution::on_caller,
        };
        static NOOP_POOL: BufferPool = BufferPool::new();

        let processor = Step3VLProcessor::new();
        let small = DynamicImage::ImageRgb8(
            RgbImage::from_raw(512, 512, lcg_bytes(512 * 512 * 3, 37)).expect("small"),
        );
        let exact = DynamicImage::ImageRgb8(
            RgbImage::from_raw(1008, 504, lcg_bytes(1008 * 504 * 3, 41)).expect("exact"),
        );
        let _ =
            with_pool(&NOOP_POOL, || on_caller(|| processor.preprocess(&[&small]))).expect("ok");
        assert_eq!(NOOP_POOL.held(), 0);
        let _ =
            with_pool(&NOOP_POOL, || on_caller(|| processor.preprocess(&[&exact]))).expect("ok");
        let expected_crop_cap = if host_expects_direct_crop_path() {
            buffer_pool::allocation_capacity(3 * PATCH_SIZE as usize * PATCH_SIZE as usize)
        } else {
            0
        };
        assert_eq!(NOOP_POOL.held(), expected_crop_cap);
    }
}
