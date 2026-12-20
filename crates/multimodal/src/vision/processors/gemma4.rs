//! Gemma 4 image and video preprocessing, a port of transformers' `Gemma4ImageProcessor`
//! (torchvision backend) in the engine's patch-and-position-id form.

use std::borrow::Cow;

use image::{imageops::FilterType, DynamicImage, GenericImageView};
use ndarray::Array3;

use crate::{
    buffer_pool,
    encoder_inputs::{EncoderDtype, EncoderInput, ModelSpecificValue, PixelNorm},
    pixel_convert::{F16FormulaVerdict, StripWriter, WireWriter},
    types::{Modality, RgbFrameRef},
    vision::{
        preprocessor_config::PreProcessorConfig,
        processor::{PreprocessedEncoderInputs, VideoClipOptions, VisionPreProcessor},
        scratch,
        transforms::{
            pil_to_filter, resize_bicubic_torch_aa_rgb, resize_rgb_bytes, rgb_bytes, TransformError,
        },
    },
};

const DEFAULT_PATCH_SIZE: usize = 16;
const DEFAULT_POOLING_KERNEL_SIZE: usize = 3;
const DEFAULT_IMAGE_SOFT_TOKENS: usize = 280;
/// The reference video processor's per-frame budget, which the engine applies to frames.
const DEFAULT_VIDEO_SOFT_TOKENS: usize = 70;
/// The budgets the reference processor accepts (`_SUPPORTED_SOFT_TOKENS`).
const SUPPORTED_SOFT_TOKENS: [usize; 5] = [70, 140, 280, 560, 1120];
const CHANNELS: usize = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Params {
    patch: usize,
    pool: usize,
    max_soft_tokens: usize,
}

impl Params {
    fn from_config(config: &PreProcessorConfig, video: bool) -> Result<Self, TransformError> {
        let patch = config.get_patch_size(DEFAULT_PATCH_SIZE);
        let pool = extra_usize(config, "pooling_kernel_size", DEFAULT_POOLING_KERNEL_SIZE)?;
        // Frames take a video processor config's budget, else the video default; an image
        // config's budget never applies to frames.
        let max_soft_tokens = if video && !config.extra.contains_key("video_processor_type") {
            DEFAULT_VIDEO_SOFT_TOKENS
        } else {
            let default = if video {
                DEFAULT_VIDEO_SOFT_TOKENS
            } else {
                DEFAULT_IMAGE_SOFT_TOKENS
            };
            extra_usize(config, "max_soft_tokens", default)?
        };
        if patch == 0 || pool == 0 {
            return Err(shape(
                "Gemma 4 patch_size and pooling_kernel_size must be positive",
            ));
        }
        if !SUPPORTED_SOFT_TOKENS.contains(&max_soft_tokens) {
            return Err(shape(format!(
                "Gemma 4 max_soft_tokens must be one of {SUPPORTED_SOFT_TOKENS:?}, got {max_soft_tokens}"
            )));
        }
        // One image's patch output in float bytes is the largest size of the
        // geometry: once it fits `usize`, each of its products does.
        [pool, pool, CHANNELS, patch, patch, size_of::<f32>()]
            .into_iter()
            .try_fold(max_soft_tokens, usize::checked_mul)
            .ok_or_else(|| shape("Gemma 4 patch output size overflow"))?;
        Ok(Self {
            patch,
            pool,
            max_soft_tokens,
        })
    }

    fn max_patches(self) -> usize {
        self.max_soft_tokens * self.pool * self.pool
    }

    fn side_mult(self) -> usize {
        self.pool * self.patch
    }

    fn patch_pixels(self) -> usize {
        CHANNELS * self.patch * self.patch
    }

    fn target_size(self, height: usize, width: usize) -> Result<(usize, usize), TransformError> {
        if height == 0 || width == 0 {
            return Err(shape(format!(
                "Gemma 4 cannot resize an empty {width}x{height} image"
            )));
        }
        let side = self.side_mult();
        let target_px = (self.max_patches() * self.patch * self.patch) as f64;
        let factor = (target_px / (height * width) as f64).sqrt();
        let round_down = |ideal: f64| (ideal / side as f64).floor() as usize * side;
        let mut target_h = round_down(factor * height as f64);
        let mut target_w = round_down(factor * width as f64);
        if target_h == 0 && target_w == 0 {
            return Err(shape(format!(
                "Gemma 4 cannot resize {width}x{height} to a multiple of {side} pixels"
            )));
        }
        let max_side = (self.max_patches() / (self.pool * self.pool)) * side;
        if target_h == 0 {
            target_h = side;
            target_w = ((width / height) * side).min(max_side);
        } else if target_w == 0 {
            target_w = side;
            target_h = ((height / width) * side).min(max_side);
        }
        if (target_h * target_w) as f64 > target_px {
            return Err(shape(format!(
                "Gemma 4 resize of {width}x{height} to {target_w}x{target_h} exceeds {} patches",
                self.max_patches()
            )));
        }
        Ok((target_h, target_w))
    }

    fn soft_tokens(self, target: (usize, usize)) -> usize {
        (target.0 / self.patch) * (target.1 / self.patch) / (self.pool * self.pool)
    }

    /// The count and the encode both take their size from here, so they agree with and without
    /// resize.
    fn input_size(
        self,
        do_resize: bool,
        source_h: usize,
        source_w: usize,
    ) -> Result<(usize, usize), TransformError> {
        let (height, width) = if do_resize {
            self.target_size(source_h, source_w)?
        } else {
            (source_h, source_w)
        };
        let side = self.side_mult();
        if height == 0 || width == 0 || !height.is_multiple_of(side) || !width.is_multiple_of(side)
        {
            return Err(shape(format!(
                "Gemma 4 input {width}x{height} is not a multiple of {side} pixels"
            )));
        }
        let num_patches = (height / self.patch) * (width / self.patch);
        if num_patches > self.max_patches() {
            return Err(shape(format!(
                "Gemma 4 input {width}x{height} has {num_patches} patches, above the budget of {}",
                self.max_patches()
            )));
        }
        Ok((height, width))
    }
}

/// An identity normalization is skipped: `x * rescale` is the engine's arithmetic where `(x - 0) /
/// (1 / rescale)` could differ in the last bit.
fn pixel_norm(config: &PreProcessorConfig) -> Result<PixelNorm, TransformError> {
    let rescale = if config.do_rescale.unwrap_or(true) {
        config.rescale_factor.unwrap_or(1.0 / 255.0)
    } else {
        1.0
    };
    let mean = config.image_mean.clone().unwrap_or_else(|| vec![0.0; 3]);
    let std = config.image_std.clone().unwrap_or_else(|| vec![1.0; 3]);
    let identity = mean.iter().all(|value| *value == 0.0) && std.iter().all(|value| *value == 1.0);
    let normalize = config.do_normalize.unwrap_or(false) && !identity;
    if mean.len() < CHANNELS || std.len() < CHANNELS {
        return Err(shape(
            "Gemma 4 image_mean and image_std need three channels",
        ));
    }
    if !rescale.is_finite()
        || (normalize
            && (mean.iter().any(|value| !value.is_finite())
                || std.iter().any(|value| !value.is_finite() || *value == 0.0)))
    {
        return Err(shape(
            "invalid Gemma 4 pixel rescale or normalization values",
        ));
    }
    let norm = if normalize {
        // The reference fuses the rescale into the normalization:
        // `(x - mean / rescale) / (std / rescale)`, in float32.
        let into_bytes = (1.0 / rescale) as f32;
        PixelNorm {
            scale: 1.0,
            offset: std::array::from_fn(|channel| mean[channel] as f32 * into_bytes),
            divisor: std::array::from_fn(|channel| std[channel] as f32 * into_bytes),
            channel_block: 1,
        }
    } else {
        PixelNorm {
            scale: rescale as f32,
            offset: [0.0; 3],
            divisor: [1.0; 3],
            channel_block: 1,
        }
    };
    norm.table_f32()
        .iter()
        .flatten()
        .all(|value| value.is_finite())
        .then_some(norm)
        .ok_or_else(|| shape("Gemma 4 pixel transform overflow"))
}

#[derive(Debug, Clone)]
struct Pixels {
    do_resize: bool,
    filter: FilterType,
    norm: PixelNorm,
    lut: [[f32; 256]; 3],
}

impl Pixels {
    fn from_config(config: &PreProcessorConfig) -> Result<Self, TransformError> {
        let norm = pixel_norm(config)?;
        Ok(Self {
            do_resize: config.do_resize.unwrap_or(true),
            filter: pil_to_filter(config.resampling.or(Some(3))),
            norm,
            lut: norm.table_f32(),
        })
    }

    /// Whether the three channels map a byte to one value (the released
    /// checkpoints: a rescale and no normalization), so a patch row's
    /// interleaved RGB bytes convert as one run of one channel.
    fn one_table(&self) -> bool {
        let PixelNorm {
            offset, divisor, ..
        } = self.norm;
        offset[1..]
            .iter()
            .all(|value| value.to_bits() == offset[0].to_bits())
            && divisor[1..]
                .iter()
                .all(|value| value.to_bits() == divisor[0].to_bits())
    }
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
        let expected = (self.width as usize)
            .saturating_mul(self.height as usize)
            .saturating_mul(CHANNELS);
        if self.data.len() != expected {
            return Err(shape(format!(
                "Gemma 4 RGB frame has {} bytes, expected {expected} for {}x{}",
                self.data.len(),
                self.width,
                self.height
            )));
        }
        Ok(Cow::Borrowed(self.data))
    }
}

struct Layout {
    height: usize,
    width: usize,
    grid_h: usize,
    grid_w: usize,
}

impl Layout {
    fn new(
        source_w: usize,
        source_h: usize,
        params: Params,
        pixels: &Pixels,
    ) -> Result<Self, TransformError> {
        let (height, width) = params.input_size(pixels.do_resize, source_h, source_w)?;
        let (grid_h, grid_w) = (height / params.patch, width / params.patch);
        Ok(Self {
            height,
            width,
            grid_h,
            grid_w,
        })
    }

    fn num_patches(&self) -> usize {
        self.grid_h * self.grid_w
    }

    fn pixels<'a>(
        &self,
        raw: Cow<'a, [u8]>,
        source_w: usize,
        source_h: usize,
        filter: FilterType,
    ) -> Result<Cow<'a, [u8]>, TransformError> {
        if (self.height, self.width) == (source_h, source_w) {
            return Ok(raw);
        }
        let resized = if filter == FilterType::CatmullRom {
            resize_bicubic_torch_aa_rgb(
                raw.as_ref(),
                source_w as u32,
                source_h as u32,
                self.width as u32,
                self.height as u32,
            )?
        } else {
            resize_rgb_bytes(
                raw.as_ref(),
                source_w as u32,
                source_h as u32,
                self.width as u32,
                self.height as u32,
                filter,
            )?
        };
        Ok(Cow::Owned(resized.into_raw()))
    }

    /// `(x, y)` per patch in reading order into `positions`, `-1` for the
    /// padding after them.
    fn write_positions(&self, positions: &mut [i64]) {
        let real = self.num_patches() * 2;
        for (index, position) in positions[..real]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .enumerate()
        {
            position[0] = (index % self.grid_w) as i64;
            position[1] = (index / self.grid_w) as i64;
        }
        positions[real..].fill(-1);
    }
}

/// One image or frame appended to its batch: its patches in reading order,
/// then the zero padding to `max_patches * patch_pixels` values, onto
/// `values`, and its `max_patches * 2` positions onto `positions`; the
/// soft-token count.
fn encode<F: RgbSource>(
    frame: &F,
    params: Params,
    pixels: &Pixels,
    values: &mut Vec<f32>,
    positions: &mut Vec<i64>,
) -> Result<usize, TransformError> {
    let (source_w, source_h) = frame.dimensions();
    let (source_w, source_h) = (source_w as usize, source_h as usize);
    let layout = Layout::new(source_w, source_h, params, pixels)?;
    let patch_pixels = params.patch_pixels();
    let end = values.len() + params.max_patches() * patch_pixels;
    let data = layout.pixels(frame.rgb()?, source_w, source_h, pixels.filter)?;
    let lut = &pixels.lut;
    let row_bytes = layout.width * CHANNELS;
    for patch_y in 0..layout.grid_h {
        for patch_x in 0..layout.grid_w {
            // Patch elements run `[dy][dx][channel]`, the interleaved layout
            // of the source rows (the reference's `(ph, pw, p, p, c)` view).
            for dy in 0..params.patch {
                let source =
                    (patch_y * params.patch + dy) * row_bytes + patch_x * params.patch * CHANNELS;
                let row = &data[source..source + params.patch * CHANNELS];
                values.extend(
                    row.iter()
                        .zip(lut.iter().cycle())
                        .map(|(value, lut)| lut[*value as usize]),
                );
            }
        }
    }
    values.resize(end, 0.0);
    let start = positions.len();
    positions.resize(start + params.max_patches() * 2, 0);
    layout.write_positions(&mut positions[start..]);
    Ok(layout.num_patches() / (params.pool * params.pool))
}

/// [`encode`] straight into the wire: the patches of one image or frame
/// written once in `writer`'s dtype into `band` (the padding patches as
/// zeros after them) and its positions into `positions`; the soft-token
/// count. The channels share one table ([`Pixels::one_table`]), so each
/// patch row's interleaved bytes convert as one run.
fn encode_wire<F: RgbSource, W: StripWriter>(
    frame: &F,
    params: Params,
    pixels: &Pixels,
    writer: &W,
    band: &mut [u8],
    positions: &mut [i64],
) -> Result<usize, TransformError> {
    let (source_w, source_h) = frame.dimensions();
    let (source_w, source_h) = (source_w as usize, source_h as usize);
    let layout = Layout::new(source_w, source_h, params, pixels)?;
    let data = layout.pixels(frame.rgb()?, source_w, source_h, pixels.filter)?;
    let run = params.patch * CHANNELS;
    let run_bytes = run * writer.element_size();
    let row_bytes = layout.width * CHANNELS;
    let mut written = 0;
    for patch_y in 0..layout.grid_h {
        for patch_x in 0..layout.grid_w {
            for dy in 0..params.patch {
                let source = (patch_y * params.patch + dy) * row_bytes + patch_x * run;
                writer.write_run(
                    &mut band[written..written + run_bytes],
                    &data[source..source + run],
                    0,
                );
                written += run_bytes;
            }
        }
    }
    band[written..].fill(0);
    layout.write_positions(positions);
    Ok(layout.num_patches() / (params.pool * params.pool))
}

/// Encode a batch of images or frames along the first dimension.
fn stack<'a, F: RgbSource + 'a>(
    frames: impl ExactSizeIterator<Item = &'a F>,
    params: Params,
    pixels: &Pixels,
) -> Result<(Array3<f32>, ModelSpecificValue, Vec<usize>), TransformError> {
    let count = frames.len();
    let (max_patches, patch_pixels) = (params.max_patches(), params.patch_pixels());
    // Every frame encodes straight into the batch, each element written once
    // into one plain allocation: a zeroed allocation of this size costs the
    // allocator's page faults, and the patches overwrite all of it but the
    // padding. Counted and reserved before the first resize, so a batch too
    // large to count or to reserve is the request's error before that work.
    let elements = max_patches
        .checked_mul(patch_pixels)
        .and_then(|frame| frame.checked_mul(count))
        .ok_or_else(|| {
            TransformError::ReserveRefused("Gemma 4 patch batch size overflow".into())
        })?;
    // From the thread's float pool, where the tensor a sent request wrote out
    // went back.
    let mut values = scratch::try_take_f32_cap(elements).map_err(refused)?;
    let mut positions = Vec::with_capacity(count * max_patches * 2);
    let tokens = frames
        .map(|frame| encode(frame, params, pixels, &mut values, &mut positions))
        .collect::<Result<Vec<_>, _>>()?;
    let tensor = Array3::from_shape_vec((count, max_patches, patch_pixels), values)
        .map_err(|error| shape(format!("failed to build Gemma 4 patches: {error}")))?;
    let positions = ModelSpecificValue::IntTensor {
        data: positions,
        shape: vec![count, max_patches, 2],
    };
    Ok((tensor, positions, tokens))
}

fn preprocess_video_frames<F: RgbSource>(
    frames: &[F],
    params: Params,
    pixels: &Pixels,
) -> Result<PreprocessedEncoderInputs, TransformError> {
    let first = frames.first().ok_or(TransformError::EmptyBatch)?;
    let (width, height) = first.dimensions();
    if frames
        .iter()
        .any(|frame| frame.dimensions() != (width, height))
    {
        return Err(shape("Gemma 4 video frames must have identical dimensions"));
    }
    let (tensor, positions, tokens) = stack(frames.iter(), params, pixels)?;
    Ok(
        PreprocessedEncoderInputs::new(tensor, vec![tokens.iter().sum()], vec![(width, height)])
            .with_extra("pixel_position_ids_videos", positions)
            .with_extra(
                "video_frame_counts",
                ModelSpecificValue::int_1d(vec![frames.len() as i64]),
            ),
    )
}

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
                "Gemma 4 preprocessor key {key} must be a non-negative integer, got {value}"
            ))
        })
}

fn shape(message: impl Into<String>) -> TransformError {
    TransformError::ShapeError(message.into())
}

fn refused(error: std::collections::TryReserveError) -> TransformError {
    TransformError::ReserveRefused(format!("cannot reserve Gemma 4 patch output: {error}"))
}

/// Gemma 4 image and video preprocessor.
#[derive(Debug, Clone)]
pub struct Gemma4Processor {
    modality: Modality,
    params: Params,
    pixels: Pixels,
    f16_formula: F16FormulaVerdict,
}

impl Default for Gemma4Processor {
    fn default() -> Self {
        Self::new()
    }
}

impl Gemma4Processor {
    /// The image processor of the default preprocessor config.
    #[expect(
        clippy::expect_used,
        reason = "the default config pins a supported geometry and an identity normalization"
    )]
    pub fn new() -> Self {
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
                    "Gemma 4 preprocesses images and video, not {other}"
                )))
            }
        };
        let params = Params::from_config(config, video)?;
        let pixels = Pixels::from_config(config)?;
        let f16_formula = F16FormulaVerdict::for_norm(&pixels.norm);
        Ok(Self {
            modality,
            params,
            pixels,
            f16_formula,
        })
    }

    fn params_for(&self, modality: Modality) -> Result<Params, TransformError> {
        if modality == self.modality {
            Ok(self.params)
        } else {
            Err(shape(format!(
                "this Gemma 4 processor was built for {} preprocessing, not {modality}",
                self.modality
            )))
        }
    }

    #[inline(never)]
    fn preprocess_into_wire<W: StripWriter>(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
        writer: &W,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        TransformError::if_empty(images)?;
        let params = self.params_for(Modality::Image)?;
        let (max_patches, patch_pixels) = (params.max_patches(), params.patch_pixels());
        let band_bytes = max_patches * patch_pixels * writer.element_size();
        let wire_len = band_bytes
            .checked_mul(images.len())
            .ok_or_else(|| TransformError::ReserveRefused("Gemma 4 wire size overflow".into()))?;
        // A pooled buffer: its bytes are a previous request's until the bands
        // below, padding included, are written.
        let mut wire = buffer_pool::try_take(wire_len).map_err(refused)?;
        let mut positions = vec![0_i64; images.len() * max_patches * 2];
        let mut tokens = Vec::with_capacity(images.len());
        for ((image, band), positions) in images
            .iter()
            .zip(wire.chunks_exact_mut(band_bytes))
            .zip(positions.chunks_exact_mut(max_patches * 2))
        {
            tokens.push(encode_wire(
                *image,
                params,
                &self.pixels,
                writer,
                band,
                positions,
            )?);
        }
        let encoder_input = EncoderInput::wire(
            wire,
            dtype,
            vec![images.len(), max_patches, patch_pixels],
            self.pixels.norm,
        )
        .map_err(shape)?;
        let sizes = images
            .iter()
            .copied()
            .map(GenericImageView::dimensions)
            .collect();
        Ok(
            PreprocessedEncoderInputs::new(encoder_input, tokens, sizes).with_extra(
                "pixel_position_ids",
                ModelSpecificValue::IntTensor {
                    data: positions,
                    shape: vec![images.len(), max_patches, 2],
                },
            ),
        )
    }
}

impl VisionPreProcessor for Gemma4Processor {
    fn supports_per_image_preprocessing(&self) -> bool {
        true
    }

    fn supports_bf16_batch_cache(&self) -> bool {
        self.pixels.one_table()
    }

    /// Every cache entry includes the full padded patch dimension.
    fn image_input_elements(&self, _width: u32, _height: u32) -> Option<usize> {
        let params = self.params_for(Modality::Image).ok()?;
        params.max_patches().checked_mul(params.patch_pixels())
    }

    fn default_mean(&self) -> [f64; 3] {
        [0.0, 0.0, 0.0]
    }

    fn default_std(&self) -> [f64; 3] {
        [1.0, 1.0, 1.0]
    }

    fn preprocess(
        &self,
        images: &[&DynamicImage],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        TransformError::if_empty(images)?;
        let params = self.params_for(Modality::Image)?;
        let (tensor, positions, tokens) = stack(images.iter().copied(), params, &self.pixels)?;
        let sizes = images
            .iter()
            .copied()
            .map(GenericImageView::dimensions)
            .collect();
        Ok(PreprocessedEncoderInputs::new(tensor, tokens, sizes)
            .with_extra("pixel_position_ids", positions))
    }

    /// The image batch written once in `dtype` through the crate's writer.
    /// `None` for the `uint8` wire (the processor emits floats) and for a
    /// normalization whose channels differ (the interleaved rows cannot
    /// convert as one run; the two-pass path serves).
    fn preprocess_wire(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        if !self.pixels.one_table() {
            return None;
        }
        if dtype == EncoderDtype::Float16 {
            if let Some(formula) = self.f16_formula.formula() {
                return Some(self.preprocess_into_wire(images, EncoderDtype::Float16, &formula));
            }
        }
        let writer = WireWriter::new(&self.pixels.norm, dtype)?;
        Some(self.preprocess_into_wire(images, dtype, &writer))
    }

    fn preprocess_video(
        &self,
        frames: &[DynamicImage],
        _clip: &VideoClipOptions,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        preprocess_video_frames(frames, self.params_for(Modality::Video)?, &self.pixels)
    }

    fn preprocess_video_rgb(
        &self,
        frames: &[RgbFrameRef<'_>],
        _clip: &VideoClipOptions,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        preprocess_video_frames(frames, self.params_for(Modality::Video)?, &self.pixels)
    }

    fn calculate_num_tokens(&self, width: u32, height: u32) -> Result<usize, TransformError> {
        let params = self.params_for(Modality::Image)?;
        let input = params.input_size(self.pixels.do_resize, height as usize, width as usize)?;
        Ok(params.soft_tokens(input))
    }

    fn model_name(&self) -> &'static str {
        "gemma4"
    }

    fn get_processed_size(&self) -> Option<(u32, u32)> {
        None
    }
}

#[cfg(test)]
mod tests {
    use image::{Rgb, RgbImage};

    use super::*;
    use crate::test_support::gradient_rgb;

    const IMAGE_CONFIG: &str = r#"{
        "do_convert_rgb": true, "do_normalize": false, "do_rescale": true, "do_resize": true,
        "image_mean": [0.0, 0.0, 0.0], "image_std": [1.0, 1.0, 1.0],
        "image_processor_type": "Gemma4ImageProcessor", "image_seq_length": 280,
        "max_soft_tokens": 280, "patch_size": 16, "pooling_kernel_size": 3, "resample": 3,
        "rescale_factor": 0.00392156862745098
    }"#;

    const VIDEO_CONFIG: &str = r#"{
        "do_convert_rgb": true, "do_normalize": true, "do_rescale": true, "do_resize": true,
        "do_sample_frames": true, "image_mean": [0.0, 0.0, 0.0], "image_std": [1.0, 1.0, 1.0],
        "max_soft_tokens": 70, "num_frames": 32, "patch_size": 16, "pooling_kernel_size": 3,
        "resample": 3, "rescale_factor": 0.00392156862745098, "return_metadata": false,
        "video_processor_type": "Gemma4VideoProcessor"
    }"#;

    fn image_config() -> PreProcessorConfig {
        PreProcessorConfig::from_json(IMAGE_CONFIG).unwrap()
    }

    fn video_config() -> PreProcessorConfig {
        PreProcessorConfig::from_json(VIDEO_CONFIG).unwrap()
    }

    fn params() -> Params {
        Params::from_config(&image_config(), false).unwrap()
    }

    #[test]
    fn the_resize_filter_follows_the_resample_key() {
        let filter = |resample: Option<u64>| {
            let mut config: serde_json::Value = serde_json::from_str(IMAGE_CONFIG).unwrap();
            let fields = config.as_object_mut().unwrap();
            match resample {
                Some(value) => fields.insert("resample".to_string(), value.into()),
                None => fields.remove("resample"),
            };
            let config = PreProcessorConfig::from_json(&config.to_string()).unwrap();
            Pixels::from_config(&config).unwrap().filter
        };

        assert_eq!(filter(Some(3)), FilterType::CatmullRom);
        assert_eq!(filter(None), FilterType::CatmullRom);
        assert_eq!(filter(Some(2)), FilterType::Triangle);
        assert_eq!(filter(Some(0)), FilterType::Nearest);
    }

    fn solid(width: u32, height: u32, color: [u8; 3]) -> DynamicImage {
        DynamicImage::ImageRgb8(RgbImage::from_pixel(width, height, Rgb(color)))
    }

    #[test]
    fn construction_refuses_a_modality_it_does_not_preprocess() {
        for modality in [Modality::Audio, Modality::ImageEmbeds] {
            assert!(
                Gemma4Processor::from_config_for(&PreProcessorConfig::default(), modality).is_err(),
                "{modality}"
            );
        }
    }

    #[test]
    fn target_sizes_follow_the_reference_rule() {
        let params = params();
        let cases = [
            ((512, 512), (768, 768), 256),
            ((64, 64), (768, 768), 256),
            ((1080, 1920), (576, 1056), 264),
            ((300, 1200), (384, 1584), 264),
            ((1200, 300), (1584, 384), 264),
            ((128, 96), (912, 672), 266),
            ((2000, 3000), (624, 960), 260),
            ((3, 2), (960, 624), 260),
            ((1, 1), (768, 768), 256),
            // The zero-side rule: one block high, the aspect ratio wide, capped at the budget.
            ((10, 3000), (48, 13440), 280),
            ((3000, 10), (13440, 48), 280),
            ((20, 3000), (48, 9792), 204),
        ];
        for ((h, w), (th, tw), tokens) in cases {
            let target = params.target_size(h, w).unwrap();
            assert_eq!(target, (th, tw), "{w}x{h}");
            assert_eq!(params.soft_tokens(target), tokens, "{w}x{h}");
        }
        assert_eq!(params.max_patches(), 2520);
        assert_eq!(params.side_mult(), 48);
        assert!(params.target_size(0, 10).is_err());
    }

    #[test]
    fn video_frames_take_the_video_budget() {
        let video = Params::from_config(&video_config(), true).unwrap();
        assert_eq!(video.max_soft_tokens, 70);
        assert_eq!(video.max_patches(), 630);
        assert_eq!(video.target_size(240, 320).unwrap(), (336, 432));
        assert_eq!(video.soft_tokens((336, 432)), 63);
        let from_image = Params::from_config(&image_config(), true).unwrap();
        assert_eq!(from_image.max_soft_tokens, 70);
        let odd: PreProcessorConfig =
            serde_json::from_value(serde_json::json!({"max_soft_tokens": 100})).unwrap();
        assert!(Params::from_config(&odd, false).is_err());
    }

    #[test]
    fn preprocess_emits_the_engine_contract() {
        let image = solid(512, 512, [255, 0, 51]);
        let out = Gemma4Processor::from_config_for(&image_config(), Modality::Image)
            .unwrap()
            .preprocess(&[&image])
            .unwrap();
        assert_eq!(out.encoder_input.shape(), &[1, 2520, 768]);
        assert_eq!(out.feature_token_counts, vec![256]);
        assert_eq!(out.item_sizes, vec![(512, 512)]);
        let values = out.encoder_input.as_f32();
        let red = 255.0_f32 * (1.0_f32 / 255.0);
        let blue = 51.0_f32 * (1.0_f32 / 255.0);
        assert_eq!(values[[0, 0, 0]], red);
        assert_eq!(values[[0, 0, 1]], 0.0);
        assert_eq!(values[[0, 0, 2]], blue);
        assert_eq!(values[[0, 2303, 767]], blue);
        assert_eq!(values[[0, 2304, 0]], 0.0);
        assert_eq!(values[[0, 2519, 767]], 0.0);
        let ModelSpecificValue::IntTensor { data, shape } =
            &out.model_specific["pixel_position_ids"]
        else {
            panic!("pixel_position_ids must be an int tensor");
        };
        assert_eq!(shape, &[1, 2520, 2]);
        assert_eq!(&data[..6], &[0, 0, 1, 0, 2, 0]);
        assert_eq!(&data[96..100], &[0, 1, 1, 1]);
        assert_eq!(&data[2303 * 2..2304 * 2], &[47, 47]);
        assert!(data[2304 * 2..].iter().all(|&v| v == -1));
    }

    #[test]
    fn the_patch_tensor_equals_its_zero_filled_form() {
        let params = params();
        let side = params.side_mult();
        let (width, height) = (2 * side, side);
        let pixels = gradient_rgb(width, height, 7);
        let frame = DynamicImage::ImageRgb8(
            RgbImage::from_raw(width as u32, height as u32, pixels.clone()).unwrap(),
        );
        let pipeline = Pixels {
            do_resize: false,
            ..Pixels::from_config(&image_config()).unwrap()
        };
        let (mut values, mut positions) = (Vec::new(), Vec::new());
        let tokens = encode(&frame, params, &pipeline, &mut values, &mut positions).unwrap();
        let (patch, patch_pixels) = (params.patch, params.patch_pixels());
        let (grid_w, grid_h) = (width / patch, height / patch);
        let mut expected = vec![0.0_f32; params.max_patches() * patch_pixels];
        for patch_y in 0..grid_h {
            for patch_x in 0..grid_w {
                for dy in 0..patch {
                    for dx in 0..patch {
                        for (channel, lut) in pipeline.lut.iter().enumerate() {
                            let source = ((patch_y * patch + dy) * width + patch_x * patch + dx)
                                * CHANNELS
                                + channel;
                            let index = (patch_y * grid_w + patch_x) * patch_pixels
                                + (dy * patch + dx) * CHANNELS
                                + channel;
                            expected[index] = lut[pixels[source] as usize];
                        }
                    }
                }
            }
        }
        assert_eq!(values, expected);
        assert_eq!(tokens, grid_w * grid_h / (params.pool * params.pool));
    }

    #[test]
    fn batches_stack_images_of_different_sizes() {
        let images = [solid(64, 64, [1, 2, 3]), solid(1920, 1080, [4, 5, 6])];
        let out = Gemma4Processor::from_config_for(&image_config(), Modality::Image)
            .unwrap()
            .preprocess(&images.iter().collect::<Vec<_>>())
            .unwrap();
        assert_eq!(out.encoder_input.shape(), &[2, 2520, 768]);
        assert_eq!(out.feature_token_counts, vec![256, 264]);
        assert_eq!(out.item_sizes, vec![(64, 64), (1920, 1080)]);
        let values = out.encoder_input.as_f32();
        assert_eq!(values[[1, 0, 0]], 4.0 * (1.0_f32 / 255.0));
        assert_eq!(values[[1, 2375, 0]], 4.0 * (1.0_f32 / 255.0));
        assert_eq!(values[[1, 2376, 0]], 0.0);
    }

    #[test]
    fn video_stacks_frames_and_counts_them() {
        let frames = vec![solid(320, 240, [9, 9, 9]); 3];
        let processor = Gemma4Processor::from_config_for(&video_config(), Modality::Video).unwrap();
        let clip = VideoClipOptions::sampled_at(2.0);
        let out = processor.preprocess_video(&frames, &clip).unwrap();
        assert_eq!(out.encoder_input.shape(), &[3, 630, 768]);
        assert_eq!(out.feature_token_counts, vec![3 * 63]);
        assert_eq!(out.item_sizes, vec![(320, 240)]);
        let ModelSpecificValue::IntTensor { data, shape } =
            &out.model_specific["pixel_position_ids_videos"]
        else {
            panic!("pixel_position_ids_videos must be an int tensor");
        };
        assert_eq!(shape, &[3, 630, 2]);
        assert_eq!(&data[566 * 2..567 * 2], &[26, 20]);
        assert_eq!(&data[567 * 2..568 * 2], &[-1, -1]);
        assert_eq!(&data[630 * 2..630 * 2 + 2], &[0, 0]);
        let ModelSpecificValue::IntTensor { data, .. } = &out.model_specific["video_frame_counts"]
        else {
            panic!("video_frame_counts must be an int tensor");
        };
        assert_eq!(data, &[3]);

        let rgb: Vec<Vec<u8>> = frames.iter().map(|f| f.to_rgb8().into_raw()).collect();
        let refs: Vec<RgbFrameRef<'_>> = rgb
            .iter()
            .map(|data| RgbFrameRef {
                width: 320,
                height: 240,
                data,
            })
            .collect();
        let borrowed = processor.preprocess_video_rgb(&refs, &clip).unwrap();
        assert_eq!(
            borrowed.encoder_input.as_f32().as_slice(),
            out.encoder_input.as_f32().as_slice()
        );
        assert_eq!(borrowed.feature_token_counts, out.feature_token_counts);

        let mixed = [solid(320, 240, [0; 3]), solid(321, 240, [0; 3])];
        assert!(processor.preprocess_video(&mixed, &clip).is_err());
        assert!(processor.preprocess_video(&[], &clip).is_err());
    }

    #[test]
    fn construction_refuses_a_config_the_parameters_cannot_read() {
        let mut config = image_config();
        config.extra.insert(
            "pooling_kernel_size".to_string(),
            serde_json::json!("three"),
        );
        let constructed = Gemma4Processor::from_config_for(&config, Modality::Image)
            .err()
            .unwrap()
            .to_string();
        let read = Params::from_config(&config, false).unwrap_err().to_string();
        assert_eq!(constructed, read);
    }

    #[test]
    fn token_counts_and_degenerate_inputs() {
        let processor = Gemma4Processor::from_config_for(&image_config(), Modality::Image).unwrap();
        assert_eq!(processor.calculate_num_tokens(512, 512).unwrap(), 256);
        assert_eq!(processor.calculate_num_tokens(1920, 1080).unwrap(), 264);
        assert_eq!(processor.calculate_num_tokens(3000, 10).unwrap(), 280);
        assert!(processor.calculate_num_tokens(0, 10).is_err());
        assert_eq!(processor.model_name(), "gemma4");
        assert!(processor.supports_per_image_preprocessing());
        assert_eq!(processor.get_processed_size(), None);
        assert!(processor.preprocess(&[]).is_err());
        // No resize: the input must already be block-aligned and within budget.
        let no_resize: PreProcessorConfig =
            serde_json::from_value(serde_json::json!({"do_resize": false})).unwrap();
        let no_resize = Gemma4Processor::from_config_for(&no_resize, Modality::Image).unwrap();
        assert!(no_resize.preprocess(&[&solid(100, 100, [0; 3])]).is_err());
        let aligned = no_resize.preprocess(&[&solid(96, 48, [0; 3])]).unwrap();
        assert_eq!(aligned.feature_token_counts, vec![2]);
        // The size-only count takes the same source size as the encode.
        assert_eq!(no_resize.calculate_num_tokens(96, 48).unwrap(), 2);
        assert!(no_resize.calculate_num_tokens(100, 100).is_err());
        // Aligned but over the budget of 2520 patches (180 x 60 = 10,800).
        assert!(no_resize
            .preprocess(&[&solid(48 * 60, 48 * 20, [0; 3])])
            .is_err());
    }

    #[test]
    fn non_identity_normalization_is_fused_like_the_reference() {
        let config: PreProcessorConfig = serde_json::from_value(serde_json::json!({
            "do_normalize": true, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]
        }))
        .unwrap();
        let lut = pixel_norm(&config).unwrap().table_f32();
        assert_eq!(lut[0][255], (255.0_f32 - 127.5) / 127.5);
        assert_eq!(lut[1][0], -1.0);
        let identity = pixel_norm(&video_config()).unwrap().table_f32();
        assert_eq!(identity[2][255], 255.0_f32 * (1.0_f32 / 255.0));
        let bad: PreProcessorConfig = serde_json::from_value(
            serde_json::json!({"do_normalize": true, "image_mean": [0.0, 0.0, 0.0], "image_std": [0.0, 1.0, 1.0]}),
        )
        .unwrap();
        assert!(pixel_norm(&bad).is_err());
    }

    fn gradient(width: u32, height: u32, seed: usize) -> DynamicImage {
        let pixels = gradient_rgb(width as usize, height as usize, seed);
        DynamicImage::ImageRgb8(RgbImage::from_raw(width, height, pixels).unwrap())
    }

    #[test]
    fn the_wire_equals_the_two_pass_bytes() {
        let processor = Gemma4Processor::from_config_for(&image_config(), Modality::Image).unwrap();
        let images = [
            gradient(640, 480, 3),
            gradient(1920, 1080, 5),
            gradient(96, 48, 9),
            gradient(768, 768, 7),
        ];
        for dtype in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float16,
            EncoderDtype::Float32,
        ] {
            for refs in [
                vec![&images[0]],
                vec![&images[3]],
                vec![&images[1], &images[2], &images[3], &images[0]],
            ] {
                let neutral = processor.preprocess(&refs).unwrap();
                let wire = processor
                    .preprocess_wire(&refs, dtype)
                    .expect("a float wire is written in one pass")
                    .unwrap();
                assert_eq!(wire.encoder_input.shape(), neutral.encoder_input.shape());
                assert_eq!(
                    wire.encoder_input.write_as(dtype),
                    neutral.encoder_input.write_as(dtype),
                    "{dtype}, {} images",
                    refs.len()
                );
                assert_eq!(wire.feature_token_counts, neutral.feature_token_counts);
                assert_eq!(wire.item_sizes, neutral.item_sizes);
                assert_eq!(
                    format!("{:?}", wire.model_specific["pixel_position_ids"]),
                    format!("{:?}", neutral.model_specific["pixel_position_ids"])
                );
            }
        }
    }

    #[test]
    fn the_wire_is_refused_where_the_two_pass_path_is_the_form() {
        let processor = Gemma4Processor::from_config_for(&image_config(), Modality::Image).unwrap();
        let image = gradient(64, 64, 1);
        assert!(processor
            .preprocess_wire(&[&image], EncoderDtype::Uint8)
            .is_none());
        let normalized = |mean: [f64; 3]| -> Gemma4Processor {
            let config: PreProcessorConfig = serde_json::from_value(serde_json::json!({
                "do_normalize": true, "image_mean": mean, "image_std": [0.5, 0.5, 0.5]
            }))
            .unwrap();
            Gemma4Processor::from_config_for(&config, Modality::Image).unwrap()
        };
        assert!(normalized([0.5, 0.4, 0.3])
            .preprocess_wire(&[&image], EncoderDtype::BFloat16)
            .is_none());
        let shared = normalized([0.5, 0.5, 0.5]);
        let neutral = shared.preprocess(&[&image]).unwrap();
        let wire = shared
            .preprocess_wire(&[&image], EncoderDtype::BFloat16)
            .unwrap()
            .unwrap();
        assert_eq!(
            wire.encoder_input.write_as(EncoderDtype::BFloat16),
            neutral.encoder_input.write_as(EncoderDtype::BFloat16)
        );
        assert!(matches!(
            processor.preprocess_wire(&[], EncoderDtype::BFloat16),
            Some(Err(TransformError::EmptyBatch))
        ));
        let video = Gemma4Processor::from_config_for(&video_config(), Modality::Video).unwrap();
        assert!(video
            .preprocess_wire(&[&image], EncoderDtype::BFloat16)
            .unwrap()
            .is_err());
    }

    #[test]
    fn a_patch_output_that_cannot_be_reserved_is_an_error() {
        let built = |patch: u32| {
            let config: PreProcessorConfig =
                serde_json::from_value(serde_json::json!({ "patch_size": patch })).unwrap();
            Gemma4Processor::from_config_for(&config, Modality::Image)
        };
        let processor = built(1 << 24).unwrap();
        let image = solid(1, 1, [0; 3]);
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
                        .strip_prefix("cannot reserve Gemma 4 patch output: ")
                        .is_some_and(|cause| !cause.is_empty())),
                "{result:?}"
            );
        }
        for images in [9, 8192] {
            let result = processor.preprocess(&vec![&image; images]);
            assert!(
                matches!(&result, Err(TransformError::ReserveRefused(message))
                    if message == "Gemma 4 patch batch size overflow"),
                "{images} images: {result:?}"
            );
        }
        assert!(matches!(
            wire(&[&image; 5]),
            Err(TransformError::ReserveRefused(message)) if message == "Gemma 4 wire size overflow"
        ));
        assert!(matches!(
            built(1 << 25),
            Err(TransformError::ShapeError(message))
                if message == "Gemma 4 patch output size overflow"
        ));
    }
}
