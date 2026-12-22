//! Inkling image processor.
//!
//! Implements `InklingImageProcessor`: optional aspect-preserving
//! resize, RGB HWC input, CLIP normalization, and one extra patch column on
//! every row. The output tensor is
//! `[sum_patches, temporal_patch_size, patch_size, patch_size, 3]`.

use image::{DynamicImage, GenericImageView, RgbImage};
use ndarray::{ArrayD, IxDyn};

use crate::{
    buffer_pool,
    encoder_inputs::{f32_to_bf16_bits, f32_to_f16_bits, EncoderDtype, EncoderInput, PixelNorm},
    vision::{
        preprocessor_config::PreProcessorConfig,
        processor::{ModelSpecificValue, PreprocessedEncoderInputs, VisionPreProcessor},
        scratch,
        transforms::{self, TransformError},
    },
};

pub(crate) const INKLING_IMAGE_MEAN: [f64; 3] = [0.48145466, 0.4578275, 0.40821073];
pub(crate) const INKLING_IMAGE_STD: [f64; 3] = [0.26862954, 0.2613026, 0.2757771];
pub(crate) const DEFAULT_PATCH_SIZE: usize = 40;
pub(crate) const DEFAULT_TEMPORAL_PATCH_SIZE: usize = 2;
pub(crate) const DEFAULT_RESCALE_IMAGE_FRAC: f64 = 2.0;
pub(crate) const DEFAULT_RESCALE_IMAGE_MAX_UPSCALED_LONG_EDGE: u32 = 2048;
const PAD_RAW_VALUE: f32 = -1.0 / 255.0;

/// Default cap on the total number of patches materialized for one preprocess
/// call. Each patch is `temporal(2)*patch*patch*3` f32 (≈38 KiB at the default
/// patch size), so this bounds the up-front tensor reservation. Without a cap, a
/// small crafted image that decodes to huge dimensions drives a multi-GB
/// allocation that aborts the process. Override via the `in_patch_limit`
/// preprocessor-config key.
pub(crate) const DEFAULT_INKLING_MAX_PATCHES: usize = 32_768;

#[derive(Debug, Clone)]
pub struct InklingImageProcessor {
    patch_size: usize,
    temporal_patch_size: usize,
    rescale_image_frac: Option<f64>,
    rescale_image_max_upscaled_long_edge: Option<u32>,
    /// Upper bound on total patches per preprocess call; `None` disables it.
    max_patches: Option<usize>,
    mean: [f64; 3],
    std: [f64; 3],
}

impl Default for InklingImageProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl InklingImageProcessor {
    pub fn new() -> Self {
        Self {
            patch_size: DEFAULT_PATCH_SIZE,
            temporal_patch_size: DEFAULT_TEMPORAL_PATCH_SIZE,
            // The checkpoints name no factor; the engines that serve them
            // double an image. A config's `null` keeps the authored size.
            rescale_image_frac: Some(DEFAULT_RESCALE_IMAGE_FRAC),
            rescale_image_max_upscaled_long_edge: Some(
                DEFAULT_RESCALE_IMAGE_MAX_UPSCALED_LONG_EDGE,
            ),
            max_patches: Some(DEFAULT_INKLING_MAX_PATCHES),
            mean: INKLING_IMAGE_MEAN,
            std: INKLING_IMAGE_STD,
        }
    }

    /// Resolve `config` over the defaults once; a config whose geometry or
    /// rescale the processor cannot serve is refused here.
    pub fn from_preprocessor_config(config: &PreProcessorConfig) -> Result<Self, TransformError> {
        let processor = Self::new().with_preprocessor_config(config);
        processor.validate()?;
        Ok(processor)
    }

    fn with_preprocessor_config(&self, config: &PreProcessorConfig) -> Self {
        let mut processor = self.clone();
        if config.patch_size.is_some() {
            processor.patch_size = config.get_patch_size(self.patch_size);
        }
        if let Some(temporal_patch_size) = config.temporal_patch_size {
            processor.temporal_patch_size = temporal_patch_size;
        }
        if let Some(value) = config.extra.get("rescale_image_frac") {
            processor.rescale_image_frac = value.as_f64();
        }
        if let Some(value) = config.extra.get("rescale_image_max_upscaled_long_edge") {
            // The cap under [`PreProcessorConfig::extra_usize`]'s rule: a whole
            // number, also one written as an integral float (`1024.0`), which the
            // reference image processor takes in plain arithmetic. Any other
            // value sets no cap, as before; so does `0.0`, which is not read as
            // the `0` that `validate` refuses.
            processor.rescale_image_max_upscaled_long_edge = config
                .extra_usize("rescale_image_max_upscaled_long_edge")
                .ok()
                .flatten()
                .filter(|&cap| cap > 0 || value.is_u64())
                .and_then(|cap| u32::try_from(cap).ok());
        }
        // Only override on a well-formed value; a missing/malformed key keeps the
        // default cap rather than silently disabling the budget.
        if let Some(limit) = config
            .extra
            .get("in_patch_limit")
            .and_then(|v| v.as_u64())
            .and_then(|v| usize::try_from(v).ok())
        {
            processor.max_patches = Some(limit);
        }
        processor.mean = config
            .image_mean
            .as_ref()
            .map_or(INKLING_IMAGE_MEAN, |values| {
                if values.len() >= 3 {
                    [values[0], values[1], values[2]]
                } else {
                    INKLING_IMAGE_MEAN
                }
            });
        processor.std = config
            .image_std
            .as_ref()
            .map_or(INKLING_IMAGE_STD, |values| {
                if values.len() >= 3 {
                    [values[0], values[1], values[2]]
                } else {
                    INKLING_IMAGE_STD
                }
            });
        processor
    }

    fn patch_grid(&self, width: usize, height: usize) -> (usize, usize, usize) {
        let nph = height.div_ceil(self.patch_size);
        let npw = width / self.patch_size + 1;
        let num_patches = nph * npw;
        (nph, npw, num_patches)
    }

    fn num_patch_features(&self) -> usize {
        self.temporal_patch_size * self.patch_size * self.patch_size * 3
    }

    /// Reject a preprocess whose total patch count would drive an oversized
    /// tensor allocation, *before* any memory is reserved.
    fn ensure_patch_budget(&self, total_patches: usize) -> Result<(), TransformError> {
        if let Some(limit) = self.max_patches {
            if total_patches > limit {
                return Err(TransformError::ShapeError(format!(
                    "Inkling image is too large: {total_patches} patches exceed the limit of \
                     {limit} (raise the `in_patch_limit` preprocessor setting to allow it)"
                )));
            }
        }
        Ok(())
    }

    fn validate(&self) -> Result<(), TransformError> {
        if self.patch_size == 0 || self.temporal_patch_size == 0 {
            return Err(TransformError::ShapeError(
                "Inkling patch_size and temporal_patch_size must be positive".to_string(),
            ));
        }
        if let Some(frac) = self.rescale_image_frac {
            if !frac.is_finite() || frac <= 0.0 {
                return Err(TransformError::ShapeError(format!(
                    "Inkling rescale_image_frac must be positive and finite, got {frac}"
                )));
            }
        }
        if matches!(self.rescale_image_max_upscaled_long_edge, Some(0)) {
            return Err(TransformError::ShapeError(
                "Inkling rescale_image_max_upscaled_long_edge must be positive".to_string(),
            ));
        }
        if matches!(self.max_patches, Some(0)) {
            return Err(TransformError::ShapeError(
                "Inkling max_patches must be positive".to_string(),
            ));
        }
        Ok(())
    }

    fn scaled_image_dimensions(&self, width: u32, height: u32) -> (u32, u32) {
        let Some(frac) = self.rescale_image_frac else {
            return (width, height);
        };
        let long_edge = width.max(height);
        if long_edge == 0 {
            return (width, height);
        }

        let mut target_long_edge = long_edge as f64 * frac;
        if let Some(max_upscaled_long_edge) = self.rescale_image_max_upscaled_long_edge {
            let effective_cap = max_upscaled_long_edge.max(long_edge);
            target_long_edge = target_long_edge.min(effective_cap as f64);
        }
        let ratio = target_long_edge / long_edge as f64;
        if (ratio - 1.0).abs() < f64::EPSILON {
            return (width, height);
        }

        let scale_dim = |dim: u32| -> u32 { ((dim as f64 * ratio + 0.5).floor() as u32).max(1) };
        (scale_dim(width), scale_dim(height))
    }

    fn prepare_rgb_image(&self, image: &DynamicImage) -> RgbImage {
        let (width, height) = image.dimensions();
        let (scaled_width, scaled_height) = self.scaled_image_dimensions(width, height);
        if (scaled_width, scaled_height) == (width, height) {
            image.to_rgb8()
        } else {
            transforms::resize_lanczos_pil(image, scaled_width, scaled_height).into_rgb8()
        }
    }

    /// Mean and std in byte units: the norm of the reference processor,
    /// which subtracts once and divides once.
    fn pixel_norm(&self) -> PixelNorm {
        PixelNorm {
            scale: 1.0,
            offset: self.mean.map(|mean| mean as f32 * 255.0),
            divisor: self.std.map(|std| std as f32 * 255.0),
            channel_block: 1,
        }
    }

    /// The float a raw value of a channel is normalized to, by the arithmetic
    /// of [`PixelNorm::table_f32`]: a byte and the padding map to the floats
    /// of the reference processor, so to its float in every narrower width.
    fn normalized(&self) -> impl Fn(f32, usize) -> f32 {
        let norm = self.pixel_norm();
        move |raw, channel| (raw - norm.offset[channel]) / norm.divisor[channel]
    }

    fn append_image_patches<E: Copy, C: PatchCells<E>>(
        &self,
        image: &DynamicImage,
        cells: &C,
        output: &mut Vec<E>,
    ) {
        let rgb = self.prepare_rgb_image(image);
        let width = rgb.width() as usize;
        let height = rgb.height() as usize;
        let raw = rgb.as_raw();
        let (_, npw, _) = self.patch_grid(width, height);
        let (pixels, _) = raw.as_chunks::<3>();
        // One row of padding cells: the tail of a patch's row behind the
        // image's pixels, and every row of a patch below the image.
        let pad_row = cells.padding(self.patch_size);
        let pixel_len = 3 * C::CHANNEL;

        for patch_idx in 0..height.div_ceil(self.patch_size) * npw {
            let patch_y = patch_idx / npw;
            let patch_x = patch_idx - patch_y * npw;
            let y_base = patch_y * self.patch_size;
            let x_base = patch_x * self.patch_size;
            let patch_start = output.len();

            // The patch's columns that lie on the image: a run of its pixels
            // at the head of the row; the cells behind the run are padding.
            let columns = x_base.min(width)..(x_base + self.patch_size).min(width);
            for iy in y_base..y_base + self.patch_size {
                // A row below the image holds no pixel: it is padding whole.
                let on_image: &[[u8; 3]] = if iy < height {
                    &pixels[iy * width..][columns.clone()]
                } else {
                    &[]
                };
                // The row goes into its place in the output with no buffer
                // between: the cells of its pixels, each byte stored once,
                // then its padding.
                cells.extend_pixels(on_image, output);
                let pad_cells = self.patch_size - on_image.len();
                output.extend_from_slice(&pad_row[..pad_cells * pixel_len]);
            }

            let single_temporal_patch_len = pixel_len * self.patch_size * self.patch_size;
            for _ in 1..self.temporal_patch_size {
                output.extend_from_within(patch_start..patch_start + single_temporal_patch_len);
            }
        }
    }

    /// The pipeline of both outputs, the float tensor and the wire: `take`
    /// gives the storage of the batch's elements, `cells` the elements the
    /// pixels of a patch row are written as, `finish` the encoder input.
    fn batch<E: Copy, C: PatchCells<E>>(
        &self,
        images: &[&DynamicImage],
        take: impl FnOnce(usize) -> Result<Vec<E>, TransformError>,
        cells: C,
        finish: impl FnOnce(Vec<E>, usize) -> Result<EncoderInput, TransformError>,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        TransformError::if_empty(images)?;

        let mut feature_token_counts = Vec::with_capacity(images.len());
        let mut tokens_per_item = Vec::with_capacity(images.len());
        let mut item_sizes = Vec::with_capacity(images.len());
        let mut total_patches = 0usize;
        for image in images {
            let (width, height) = image.dimensions();
            let (scaled_width, scaled_height) = self.scaled_image_dimensions(width, height);
            let (_, _, num_patches) =
                self.patch_grid(scaled_width as usize, scaled_height as usize);
            feature_token_counts.push(num_patches);
            tokens_per_item.push(num_patches as i64);
            item_sizes.push((scaled_width, scaled_height));
            total_patches += num_patches;
        }

        // Enforce the patch budget BEFORE reserving. A small crafted image can
        // decode to huge dimensions; the reservation below would otherwise abort
        // the whole process (with_capacity/handle_alloc_error is uncatchable).
        self.ensure_patch_budget(total_patches)?;
        let mut patches = take(C::CHANNEL * total_patches * self.num_patch_features())?;
        for image in images {
            self.append_image_patches(image, &cells, &mut patches);
        }
        let encoder_input = finish(patches, total_patches)?;

        Ok(
            PreprocessedEncoderInputs::new(encoder_input, feature_token_counts, item_sizes)
                .with_extra("num_patches", ModelSpecificValue::int_1d(tokens_per_item)),
        )
    }

    /// The encoder input's shape for `total_patches` patches.
    fn shape(&self, total_patches: usize) -> Vec<usize> {
        vec![
            total_patches,
            self.temporal_patch_size,
            self.patch_size,
            self.patch_size,
            3,
        ]
    }
}

/// The elements the pixels of a patch row are written as, for one form of
/// the output.
trait PatchCells<E> {
    /// The elements one channel of a pixel takes.
    const CHANNEL: usize;

    /// Appends the cells of `pixels`, in their order.
    fn extend_pixels(&self, pixels: &[[u8; 3]], output: &mut Vec<E>);

    /// The cells of `count` padding pixels.
    fn padding(&self, count: usize) -> Vec<E>;
}

/// The raw value of a padding pixel's channels: `PAD_RAW_VALUE` is in the
/// [0,1] domain; the norm takes the raw byte.
const PAD_BYTE: f32 = PAD_RAW_VALUE * 255.0;

/// The cells by one table a channel, a byte's `N` elements: it serves every
/// element type and width.
struct ChannelTables<E, const N: usize> {
    table: [[[E; N]; 256]; 3],
    pad: [[E; N]; 3],
}

impl<E: Copy, const N: usize> ChannelTables<E, N> {
    /// `level` gives the elements a raw value of a channel is written as.
    fn new(level: impl Fn(f32, usize) -> [E; N]) -> Self {
        Self {
            table: std::array::from_fn(|c| std::array::from_fn(|byte| level(byte as f32, c))),
            pad: std::array::from_fn(|c| level(PAD_BYTE, c)),
        }
    }
}

impl<E: Copy, const N: usize> PatchCells<E> for ChannelTables<E, N> {
    const CHANNEL: usize = N;

    fn extend_pixels(&self, pixels: &[[u8; 3]], output: &mut Vec<E>) {
        // An iterator of exact length: the output grows once.
        output.extend(
            pixels
                .iter()
                .flat_map(|pixel| {
                    [
                        self.table[0][usize::from(pixel[0])],
                        self.table[1][usize::from(pixel[1])],
                        self.table[2][usize::from(pixel[2])],
                    ]
                })
                .flatten(),
        );
    }

    fn padding(&self, count: usize) -> Vec<E> {
        vec![self.pad; count].into_flattened().into_flattened()
    }
}

/// The pair writer over the channel tables of a wire of two bytes a
/// channel: the twelve bytes of two pixels are three 32-bit words, each the
/// wire bytes of two neighbouring channels side by side, read from those
/// tables. A last odd pixel and the padding are the tables' own.
struct PackedWords(ChannelTables<u8, 2>);

impl PackedWords {
    /// `level` gives the 16 bits a raw value of a channel is written as, the
    /// low byte first on the wire.
    fn new(level: impl Fn(f32, usize) -> u16) -> Self {
        Self(ChannelTables::new(|raw, channel| {
            level(raw, channel).to_le_bytes()
        }))
    }
}

impl PatchCells<u8> for PackedWords {
    const CHANNEL: usize = 2;

    fn extend_pixels(&self, pixels: &[[u8; 3]], output: &mut Vec<u8>) {
        let (pairs, odd) = pixels.as_chunks::<2>();
        let table = &self.0.table;
        // A channel's two wire bytes as the low half of a word.
        let word = |c: usize, byte: u8| u32::from(u16::from_le_bytes(table[c][usize::from(byte)]));
        // An iterator of exact length: the output grows once for the pairs.
        output.extend(
            pairs
                .iter()
                .flat_map(|[first, second]| {
                    [
                        (word(0, first[0]) | word(1, first[1]) << 16).to_le_bytes(),
                        (word(2, first[2]) | word(0, second[0]) << 16).to_le_bytes(),
                        (word(1, second[1]) | word(2, second[2]) << 16).to_le_bytes(),
                    ]
                })
                .flatten(),
        );
        // A last odd pixel is written by the tables.
        self.0.extend_pixels(odd, output);
    }

    fn padding(&self, count: usize) -> Vec<u8> {
        self.0.padding(count)
    }
}

impl VisionPreProcessor for InklingImageProcessor {
    fn default_mean(&self) -> [f64; 3] {
        INKLING_IMAGE_MEAN
    }

    fn default_std(&self) -> [f64; 3] {
        INKLING_IMAGE_STD
    }

    fn preprocess(
        &self,
        images: &[&DynamicImage],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        let normalized = self.normalized();
        self.batch(
            images,
            |capacity| {
                // From the thread's float pool, where the tensor a sent
                // request wrote out went back.
                scratch::try_take_f32_cap(capacity).map_err(|e| {
                    TransformError::ReserveRefused(format!(
                        "Inkling: cannot reserve {capacity} f32 for image patches: {e}"
                    ))
                })
            },
            ChannelTables::new(|raw, channel| [normalized(raw, channel)]),
            |patches, total_patches| {
                ArrayD::from_shape_vec(IxDyn(&self.shape(total_patches)), patches)
                    .map(EncoderInput::from)
                    .map_err(|e| {
                        TransformError::ShapeError(format!(
                            "failed to create Inkling image encoder input {:?}: {e}",
                            self.shape(total_patches)
                        ))
                    })
            },
        )
    }

    /// The float dtypes are written in one pass into a buffer of the pool: a
    /// byte maps to the bytes of its level on the wire, so neither the float
    /// tensor nor the pass that writes it out is made. A `float32` wire holds
    /// the levels of the float tensor themselves, each as its four bytes.
    /// `None` for a byte wire (the pipeline emits floats).
    fn preprocess_wire(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        // The levels are those of the norm the wire names, under every mean
        // and std a config sets.
        let normalized = self.normalized();
        let norm = self.pixel_norm();
        let take = |elements: usize| {
            // Empty: the patches are appended, so no byte of a previous
            // request can be part of the wire.
            buffer_pool::take_empty(elements).map_err(|e| {
                TransformError::ReserveRefused(format!(
                    "Inkling: cannot reserve {elements} bytes for image patches: {e}"
                ))
            })
        };
        let finish = |wire: Vec<u8>, total_patches: usize| {
            EncoderInput::wire(wire, dtype, self.shape(total_patches), norm)
                .map_err(TransformError::ShapeError)
        };
        // One arm a dtype, each with its level function called directly: the
        // patch writer is compiled once for each. The dtypes of two bytes a
        // channel write two pixels at once, as three words.
        Some(match dtype {
            EncoderDtype::BFloat16 => self.batch(
                images,
                take,
                PackedWords::new(|raw, channel| f32_to_bf16_bits(normalized(raw, channel))),
                finish,
            ),
            EncoderDtype::Float16 => self.batch(
                images,
                take,
                PackedWords::new(|raw, channel| f32_to_f16_bits(normalized(raw, channel))),
                finish,
            ),
            EncoderDtype::Float32 => self.batch(
                images,
                take,
                ChannelTables::new(|raw, channel| normalized(raw, channel).to_le_bytes()),
                finish,
            ),
            EncoderDtype::Uint8 => return None,
        })
    }

    fn calculate_num_tokens(&self, width: u32, height: u32) -> Result<usize, TransformError> {
        let (scaled_width, scaled_height) = self.scaled_image_dimensions(width, height);
        Ok(self
            .patch_grid(scaled_width as usize, scaled_height as usize)
            .2)
    }

    fn model_name(&self) -> &'static str {
        "inkling"
    }

    fn get_processed_size(&self) -> Option<(u32, u32)> {
        None
    }
}

#[cfg(test)]
mod tests {
    use image::{Rgb, RgbImage};

    use super::*;
    use crate::vision::{preprocessor_config::PatchSize, processor::ModelSpecificValue};

    fn test_image() -> DynamicImage {
        let mut img = RgbImage::new(2, 2);
        img.put_pixel(0, 0, Rgb([0, 127, 255]));
        img.put_pixel(1, 0, Rgb([255, 127, 0]));
        img.put_pixel(0, 1, Rgb([10, 20, 30]));
        img.put_pixel(1, 1, Rgb([40, 50, 60]));
        DynamicImage::ImageRgb8(img)
    }

    fn processor_without_rescale() -> InklingImageProcessor {
        InklingImageProcessor {
            patch_size: DEFAULT_PATCH_SIZE,
            temporal_patch_size: DEFAULT_TEMPORAL_PATCH_SIZE,
            rescale_image_frac: None,
            rescale_image_max_upscaled_long_edge: None,
            max_patches: None,
            mean: INKLING_IMAGE_MEAN,
            std: INKLING_IMAGE_STD,
        }
    }

    #[test]
    fn ensure_patch_budget_enforces_limit_and_none_disables() {
        let mut processor = InklingImageProcessor::new();
        processor.max_patches = Some(10);
        assert!(processor.ensure_patch_budget(10).is_ok());
        assert!(processor.ensure_patch_budget(11).is_err());
        processor.max_patches = None;
        assert!(processor.ensure_patch_budget(usize::MAX).is_ok());
    }

    #[test]
    fn preprocess_rejects_image_exceeding_in_patch_limit() {
        let config = PreProcessorConfig {
            patch_size: Some(PatchSize {
                height: Some(2),
                width: Some(2),
            }),
            temporal_patch_size: Some(2),
            // test_image() is 2x2 → 2 patches at patch_size 2, over the limit of 1.
            extra: std::collections::HashMap::from([(
                "in_patch_limit".to_string(),
                serde_json::json!(1),
            )]),
            ..PreProcessorConfig::default()
        };
        let processor = InklingImageProcessor::from_preprocessor_config(&config).unwrap();
        let err = processor
            .preprocess(&[&test_image()])
            .expect_err("must reject an image exceeding in_patch_limit");
        assert!(
            matches!(err, TransformError::ShapeError(_)),
            "expected ShapeError, got {err:?}"
        );
    }

    #[test]
    fn preprocess_succeeds_within_in_patch_limit() {
        let config = PreProcessorConfig {
            patch_size: Some(PatchSize {
                height: Some(2),
                width: Some(2),
            }),
            temporal_patch_size: Some(2),
            extra: std::collections::HashMap::from([(
                "in_patch_limit".to_string(),
                serde_json::json!(8),
            )]),
            ..PreProcessorConfig::default()
        };
        let processor = InklingImageProcessor::from_preprocessor_config(&config).unwrap();
        assert!(processor.preprocess(&[&test_image()]).is_ok());
    }

    fn norm(raw: f32, channel: usize) -> f32 {
        ((raw / 255.0) as f64 - INKLING_IMAGE_MEAN[channel]) as f32
            / INKLING_IMAGE_STD[channel] as f32
    }

    fn pad_norm(channel: usize) -> f32 {
        (PAD_RAW_VALUE as f64 - INKLING_IMAGE_MEAN[channel]) as f32
            / INKLING_IMAGE_STD[channel] as f32
    }

    #[test]
    fn inkling_image_shape_includes_extra_patch_column_and_temporal_duplication() {
        let config = PreProcessorConfig {
            patch_size: Some(PatchSize {
                height: Some(2),
                width: Some(2),
            }),
            temporal_patch_size: Some(2),
            ..PreProcessorConfig::default()
        };
        let processor = processor_without_rescale().with_preprocessor_config(&config);
        let result = processor.preprocess(&[&test_image()]).unwrap();
        assert_eq!(result.encoder_input.shape(), &[2, 2, 2, 2, 3]);
        assert_eq!(result.feature_token_counts, vec![2]);

        let flat = result.encoder_input.flat_f32().into_owned();
        assert!((flat[0] - norm(0.0, 0)).abs() < 1e-6);
        assert!((flat[1] - norm(127.0, 1)).abs() < 1e-6);
        assert!((flat[2] - norm(255.0, 2)).abs() < 1e-6);

        let single_temporal_len = 2 * 2 * 3;
        assert_eq!(
            &flat[0..single_temporal_len],
            &flat[single_temporal_len..2 * single_temporal_len]
        );

        let second_patch_start = 2 * single_temporal_len;
        assert!((flat[second_patch_start] - pad_norm(0)).abs() < 1e-6);
        assert!((flat[second_patch_start + 1] - pad_norm(1)).abs() < 1e-6);
        assert!((flat[second_patch_start + 2] - pad_norm(2)).abs() < 1e-6);
    }

    /// The layout, written out: element `[patch, slice, y, x, channel]` is
    /// the level of the image's pixel at `(patch_x * size + x, patch_y * size
    /// + y)`, and of the padding where that pixel is off the image.
    #[test]
    fn every_element_is_the_level_of_the_pixel_the_layout_names_or_of_the_padding() {
        let processor = processor_without_rescale();
        let normalized = processor.normalized();
        let size = DEFAULT_PATCH_SIZE;
        let seeded = |width: usize, height: usize| {
            let mut image = RgbImage::new(width as u32, height as u32);
            for (x, y, pixel) in image.enumerate_pixels_mut() {
                *pixel = Rgb([(x * 7 + y) as u8, (y * 5 + x) as u8, (x * y + 3) as u8]);
            }
            DynamicImage::ImageRgb8(image)
        };
        // A width that is a multiple of the patch, whose last column is
        // padding alone; a part column; a part row; both; one pixel.
        let images = [
            seeded(2 * size, size),
            seeded(size + 3, 2 * size),
            seeded(size, size + 5),
            seeded(2 * size - 1, size - 1),
            seeded(1, 1),
        ];
        // Each image alone, then all of them as one batch.
        let mut batches: Vec<Vec<&DynamicImage>> = images.iter().map(|image| vec![image]).collect();
        batches.push(images.iter().collect());
        for batch in &batches {
            let mut expected = Vec::new();
            for image in batch {
                let rgb = image.to_rgb8();
                let (width, height) = (rgb.width() as usize, rgb.height() as usize);
                for patch_y in 0..height.div_ceil(size) {
                    for patch_x in 0..=width / size {
                        for _slice in 0..DEFAULT_TEMPORAL_PATCH_SIZE {
                            for y in patch_y * size..(patch_y + 1) * size {
                                for x in patch_x * size..(patch_x + 1) * size {
                                    for channel in 0..3 {
                                        expected.push(if x < width && y < height {
                                            let pixel = rgb.get_pixel(x as u32, y as u32);
                                            normalized(f32::from(pixel[channel]), channel)
                                        } else {
                                            normalized(PAD_RAW_VALUE * 255.0, channel)
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let floats: Vec<u8> = expected
                .iter()
                .flat_map(|level| level.to_le_bytes())
                .collect();
            let narrowed: Vec<u8> = expected
                .iter()
                .flat_map(|&level| f32_to_bf16_bits(level).to_le_bytes())
                .collect();
            assert!(
                processor
                    .preprocess(batch)
                    .unwrap()
                    .encoder_input
                    .write_as(EncoderDtype::Float32)
                    == floats,
                "the float tensor of {} images differs from the layout",
                batch.len()
            );
            assert!(
                processor
                    .preprocess_wire(batch, EncoderDtype::BFloat16)
                    .unwrap()
                    .unwrap()
                    .encoder_input
                    .into_bytes_as(EncoderDtype::BFloat16)
                    .unwrap()
                    == narrowed,
                "the bfloat16 wire of {} images differs from the layout",
                batch.len()
            );
        }
    }

    #[test]
    fn calculate_num_tokens_matches_expected_grid_rule() {
        let config = PreProcessorConfig {
            patch_size: Some(PatchSize {
                height: Some(40),
                width: Some(40),
            }),
            ..PreProcessorConfig::default()
        };
        let processor = processor_without_rescale().with_preprocessor_config(&config);
        assert_eq!(processor.calculate_num_tokens(80, 40).unwrap(), 3);
        assert_eq!(processor.calculate_num_tokens(81, 41).unwrap(), 6);
    }

    #[test]
    fn a_null_rescale_keeps_the_authored_dimensions() {
        let config = PreProcessorConfig::from_json(r#"{"rescale_image_frac":null}"#).unwrap();
        let processor = InklingImageProcessor::from_preprocessor_config(&config).unwrap();
        assert_eq!(processor.calculate_num_tokens(640, 480).unwrap(), 204);
        assert_eq!(processor.calculate_num_tokens(1200, 600).unwrap(), 465);
        assert_eq!(processor.calculate_num_tokens(3000, 2000).unwrap(), 3800);
    }

    #[test]
    fn an_image_is_doubled_up_to_a_long_edge_of_2048_by_default() {
        let config = PreProcessorConfig::from_json(r#"{"patch_size":40}"#).unwrap();
        let processor = InklingImageProcessor::from_preprocessor_config(&config).unwrap();

        // 1280 x 960, 2048 x 1024 under the cap, and 3000 x 2000 already past it.
        assert_eq!(processor.calculate_num_tokens(640, 480).unwrap(), 792);
        assert_eq!(processor.calculate_num_tokens(1200, 600).unwrap(), 1352);
        assert_eq!(processor.calculate_num_tokens(3000, 2000).unwrap(), 3800);
    }

    /// A processor built from a config that doubles the picture under `cap`.
    fn doubled_under_cap(cap: &str) -> InklingImageProcessor {
        let json =
            format!(r#"{{"rescale_image_frac":2.0,"rescale_image_max_upscaled_long_edge":{cap}}}"#);
        let config = PreProcessorConfig::from_json(&json).unwrap();
        InklingImageProcessor::from_preprocessor_config(&config).unwrap()
    }

    #[test]
    fn a_cap_written_as_an_integral_float_caps_the_upscale_as_the_number() {
        // Through the config, as a request builds the processor: 800 x 600 at
        // twice its size stops at a long edge of 1024 (1024 x 768: 20 rows of
        // 26 patches), where no cap leaves 1600 x 1200 (1,230 patches).
        for cap in ["1024", "1024.0"] {
            let processor = doubled_under_cap(cap);

            assert_eq!(
                processor.scaled_image_dimensions(800, 600),
                (1024, 768),
                "cap {cap}"
            );
            assert_eq!(
                processor.calculate_num_tokens(800, 600).unwrap(),
                520,
                "cap {cap}"
            );
        }
    }

    #[test]
    fn any_other_cap_value_still_sets_no_cap() {
        // What the strict rule cannot read keeps the reading it had: no cap, so
        // the picture grows to the full 1600 x 1200. `0.0` is among them: it is
        // not read as the `0` that `validate` refuses.
        for cap in ["1024.5", "\"1024\"", "-1", "null", "0.0", "4294967296.0"] {
            let processor = doubled_under_cap(cap);

            assert_eq!(
                processor.scaled_image_dimensions(800, 600),
                (1600, 1200),
                "cap {cap}"
            );
        }
    }

    #[test]
    fn preprocess_preserves_authored_size_under_a_null_rescale() {
        let config = PreProcessorConfig::from_json(
            r#"{"patch_size":2,"temporal_patch_size":2,"rescale_image_frac":null}"#,
        )
        .unwrap();
        let processor = InklingImageProcessor::from_preprocessor_config(&config).unwrap();

        let result = processor.preprocess(&[&test_image()]).unwrap();

        assert_eq!(result.encoder_input.shape(), &[2, 2, 2, 2, 3]);
        assert_eq!(result.feature_token_counts, vec![2]);
        assert_eq!(result.item_sizes, vec![(2, 2)]);
        assert!(matches!(
            result.model_specific.get("num_patches"),
            Some(ModelSpecificValue::IntTensor { data, shape })
                if data.as_slice() == [2] && shape.as_slice() == [1]
        ));
    }

    #[test]
    fn preprocess_applies_explicit_resize_before_patchifying() {
        let config = PreProcessorConfig::from_json(
            r#"{"patch_size":2,"temporal_patch_size":2,"rescale_image_frac":2.0}"#,
        )
        .unwrap();
        let processor = InklingImageProcessor::from_preprocessor_config(&config).unwrap();

        let result = processor.preprocess(&[&test_image()]).unwrap();

        assert_eq!(result.encoder_input.shape(), &[6, 2, 2, 2, 3]);
        assert_eq!(result.feature_token_counts, vec![6]);
        assert_eq!(result.item_sizes, vec![(4, 4)]);
    }

    #[test]
    fn scaled_dimensions_match_expected_rounding_and_cap_rule() {
        let processor = InklingImageProcessor {
            patch_size: DEFAULT_PATCH_SIZE,
            temporal_patch_size: DEFAULT_TEMPORAL_PATCH_SIZE,
            rescale_image_frac: Some(1.5),
            rescale_image_max_upscaled_long_edge: None,
            max_patches: None,
            mean: INKLING_IMAGE_MEAN,
            std: INKLING_IMAGE_STD,
        };

        assert_eq!(processor.scaled_image_dimensions(3, 2), (5, 3));

        let capped_processor = InklingImageProcessor {
            patch_size: DEFAULT_PATCH_SIZE,
            temporal_patch_size: DEFAULT_TEMPORAL_PATCH_SIZE,
            rescale_image_frac: Some(2.0),
            rescale_image_max_upscaled_long_edge: Some(
                DEFAULT_RESCALE_IMAGE_MAX_UPSCALED_LONG_EDGE,
            ),
            max_patches: None,
            mean: INKLING_IMAGE_MEAN,
            std: INKLING_IMAGE_STD,
        };
        assert_eq!(
            capped_processor.scaled_image_dimensions(1200, 600),
            (2048, 1024)
        );
        assert_eq!(
            capped_processor.scaled_image_dimensions(3000, 2000),
            (3000, 2000)
        );
    }

    #[test]
    fn inkling_wire_is_the_float_tensor_written_as_bfloat16_where_the_norm_names_it() {
        let mut wide = RgbImage::new(83, 121);
        for (x, y, pixel) in wide.enumerate_pixels_mut() {
            *pixel = Rgb([(x * 3) as u8, (y * 2) as u8, (x + y) as u8]);
        }
        let (wide, small) = (DynamicImage::ImageRgb8(wide), test_image());
        let images = [&wide, &small];
        let processor = processor_without_rescale();
        let two_pass = processor.preprocess(&images).unwrap();
        let wire = processor
            .preprocess_wire(&images, EncoderDtype::BFloat16)
            .unwrap()
            .unwrap();
        assert_eq!(wire.feature_token_counts, two_pass.feature_token_counts);
        assert_eq!(wire.encoder_input.shape(), two_pass.encoder_input.shape());
        assert!(
            wire.encoder_input
                .into_bytes_as(EncoderDtype::BFloat16)
                .unwrap()
                == two_pass.encoder_input.write_as(EncoderDtype::BFloat16),
            "the wire differs from the float tensor's bytes"
        );
        // A byte wire is not this pipeline's: it emits floats.
        assert!(processor
            .preprocess_wire(&images, EncoderDtype::Uint8)
            .is_none());
        // A mean and a std a config sets take the one pass too: the levels
        // are those of the byte-unit norm under every mean and std.
        let halves = InklingImageProcessor {
            mean: [0.5; 3],
            std: [0.5; 3],
            ..processor_without_rescale()
        };
        assert!(
            halves
                .preprocess_wire(&images, EncoderDtype::BFloat16)
                .unwrap()
                .unwrap()
                .encoder_input
                .into_bytes_as(EncoderDtype::BFloat16)
                .unwrap()
                == halves
                    .preprocess(&images)
                    .unwrap()
                    .encoder_input
                    .write_as(EncoderDtype::BFloat16),
            "the wire under a set mean and std differs from the float tensor's bytes"
        );
    }

    #[test]
    fn inkling_float16_and_float32_wires_are_the_float_tensor_written_out() {
        let mut wide = RgbImage::new(83, 121);
        for (x, y, pixel) in wide.enumerate_pixels_mut() {
            *pixel = Rgb([(x * 3) as u8, (y * 2) as u8, (x + y) as u8]);
        }
        let (wide, small) = (DynamicImage::ImageRgb8(wide), test_image());
        let images = [&wide, &small];
        // The defaults, then a mean and a std a config sets.
        let halves = InklingImageProcessor {
            mean: [0.5; 3],
            std: [0.5; 3],
            ..processor_without_rescale()
        };
        for processor in [processor_without_rescale(), halves] {
            let two_pass = processor.preprocess(&images).unwrap();
            for dtype in [EncoderDtype::Float16, EncoderDtype::Float32] {
                let wire = processor.preprocess_wire(&images, dtype).unwrap().unwrap();
                assert_eq!(wire.feature_token_counts, two_pass.feature_token_counts);
                assert_eq!(wire.encoder_input.shape(), two_pass.encoder_input.shape());
                // A wire, so no float tensor was made on the way.
                assert!(
                    matches!(wire.encoder_input, EncoderInput::Wire { .. }),
                    "{dtype}: not a wire"
                );
                assert!(
                    wire.encoder_input.into_bytes_as(dtype).unwrap()
                        == two_pass.encoder_input.write_as(dtype),
                    "{dtype}: the wire differs from the float tensor's bytes"
                );
            }
        }
    }

    /// The wires of two bytes a channel write the pixels of a patch row two
    /// at once and a last odd one by itself: whatever the count of a row's
    /// pixels (one, odd, even, a whole patch, with whole patches ahead or
    /// none, and none in the rows below the image), they are the float
    /// tensor written out.
    #[test]
    fn two_byte_wires_are_the_float_tensor_written_out_at_every_width() {
        let processor = processor_without_rescale();
        for width in 1..=2 * DEFAULT_PATCH_SIZE as u32 + 1 {
            let mut image = RgbImage::new(width, 3);
            for (x, y, pixel) in image.enumerate_pixels_mut() {
                // Neighbours differ in every channel: a pixel out of its
                // place shows.
                *pixel = Rgb([
                    (x * 7 + y * 31) as u8,
                    (x * 13 + y * 5 + 85) as u8,
                    (x * 29 + y * 17 + 170) as u8,
                ]);
            }
            let image = DynamicImage::ImageRgb8(image);
            let two_pass = processor.preprocess(&[&image]).unwrap();
            for dtype in [EncoderDtype::BFloat16, EncoderDtype::Float16] {
                let wire = processor
                    .preprocess_wire(&[&image], dtype)
                    .unwrap()
                    .unwrap();
                assert!(
                    wire.encoder_input.into_bytes_as(dtype).unwrap()
                        == two_pass.encoder_input.write_as(dtype),
                    "{dtype}: the wire at width {width} differs from the float tensor's bytes"
                );
            }
        }
    }

    /// The reference processor's output by its defaults over
    /// `lcg_rgb_image(width, height, seed)`: the sha256 of its float32
    /// tensor and of that tensor cast to float16 and to bfloat16.
    const REFERENCE_DIGESTS: [(u32, u32, u32, [&str; 3]); 2] = [
        (
            70,
            100,
            31,
            [
                "dfb03f34e256579d49e95a4ed97a889d706e95ca9856cb8ad7ea1dd51199b081",
                "277d0089e3214e751bc2e2f72109d09fb1d882119249792f72cb1936c7b9952f",
                "a77be32eea17b06bf04e49c56449e405545b80d517513b44b4f7f12b06b6a40d",
            ],
        ),
        (
            39,
            81,
            5,
            [
                "fbc5158138a8c0be5dfea369bb4be61bfe8ac9026c68583535fa58859c83dec5",
                "ece419fdc563dbf46caa7d0054e77fb83731eebc4d66e1939942b61e4d242c43",
                "dfd96b7db52ae0cfcb5539fc0314701999b04459f3913e3b624ebc2a8ddcfa8a",
            ],
        ),
    ];

    fn digest_as(image: &DynamicImage, dtype: EncoderDtype) -> String {
        use sha2::{Digest, Sha256};

        let result = processor_without_rescale().preprocess(&[image]).unwrap();
        let bytes = result.encoder_input.write_as(dtype);
        crate::test_support::hex(&Sha256::digest(&bytes))
    }

    #[test]
    fn float32_and_float16_are_the_reference_processors_to_the_bit() {
        for (width, height, seed, [float32, float16, _]) in REFERENCE_DIGESTS {
            let image = crate::test_support::lcg_rgb_image(width, height, seed);
            assert_eq!(
                digest_as(&image, EncoderDtype::Float32),
                float32,
                "{width}x{height} float32"
            );
            assert_eq!(
                digest_as(&image, EncoderDtype::Float16),
                float16,
                "{width}x{height} float16"
            );
        }
    }

    #[test]
    fn bfloat16_is_the_reference_processors_to_the_bit_in_both_forms() {
        use sha2::{Digest, Sha256};

        for (width, height, seed, [_, _, bfloat16]) in REFERENCE_DIGESTS {
            let image = crate::test_support::lcg_rgb_image(width, height, seed);
            assert_eq!(
                digest_as(&image, EncoderDtype::BFloat16),
                bfloat16,
                "{width}x{height} bfloat16, two passes"
            );
            let wire = processor_without_rescale()
                .preprocess_wire(&[&image], EncoderDtype::BFloat16)
                .unwrap()
                .unwrap()
                .encoder_input
                .into_bytes_as(EncoderDtype::BFloat16)
                .unwrap();
            assert_eq!(
                crate::test_support::hex(&Sha256::digest(&wire[..])),
                bfloat16,
                "{width}x{height} bfloat16, one pass"
            );
        }
    }

    /// The reference processor's output with a mean and a std of one half
    /// over `lcg_rgb_image(70, 100, 31)`, whose tensor holds byte 127 in
    /// every channel: the sha256 of its float32 tensor and of that tensor
    /// cast to float16 and to bfloat16.
    const REFERENCE_DIGESTS_AT_ONE_HALF: [&str; 3] = [
        "d6c9b9a8a50ffb14607143290d571abe3df0264daa8e669da504b2648fa9ec73",
        "f0f9ad289075d5bc4c8d8203a9c3a02decb151bfa8ca3f8e95e8ab26e10b4bba",
        "6a0f492cd18be0adaf07b6e5005396a5f7cc11250d713114ad230c7104adf8b0",
    ];

    #[test]
    fn a_set_mean_and_std_gives_the_reference_processors_floats_to_the_bit() {
        use sha2::{Digest, Sha256};

        let halves = InklingImageProcessor {
            mean: [0.5; 3],
            std: [0.5; 3],
            ..processor_without_rescale()
        };
        let image = crate::test_support::lcg_rgb_image(70, 100, 31);
        let tensor = halves.preprocess(&[&image]).unwrap().encoder_input;
        let [float32, float16, bfloat16] = REFERENCE_DIGESTS_AT_ONE_HALF;
        for (dtype, digest) in [
            (EncoderDtype::Float32, float32),
            (EncoderDtype::Float16, float16),
            (EncoderDtype::BFloat16, bfloat16),
        ] {
            let bytes = tensor.write_as(dtype);
            assert_eq!(
                crate::test_support::hex(&Sha256::digest(&bytes)),
                digest,
                "{dtype:?}, two passes"
            );
        }
        let wire = halves
            .preprocess_wire(&[&image], EncoderDtype::BFloat16)
            .unwrap()
            .unwrap()
            .encoder_input
            .into_bytes_as(EncoderDtype::BFloat16)
            .unwrap();
        assert_eq!(
            crate::test_support::hex(&Sha256::digest(&wire[..])),
            bfloat16,
            "bfloat16, one pass"
        );
    }

    #[test]
    fn float32_and_float16_are_the_reference_processors_to_the_bit_in_one_pass() {
        use sha2::{Digest, Sha256};

        let one_pass = |processor: &InklingImageProcessor, image: &DynamicImage, dtype| {
            let wire = processor
                .preprocess_wire(&[image], dtype)
                .unwrap()
                .unwrap()
                .encoder_input
                .into_bytes_as(dtype)
                .unwrap();
            crate::test_support::hex(&Sha256::digest(&wire[..]))
        };
        let defaults = processor_without_rescale();
        for (width, height, seed, [float32, float16, _]) in REFERENCE_DIGESTS {
            let image = crate::test_support::lcg_rgb_image(width, height, seed);
            assert_eq!(
                one_pass(&defaults, &image, EncoderDtype::Float32),
                float32,
                "{width}x{height} float32"
            );
            assert_eq!(
                one_pass(&defaults, &image, EncoderDtype::Float16),
                float16,
                "{width}x{height} float16"
            );
        }
        // A mean and a std a config sets.
        let halves = InklingImageProcessor {
            mean: [0.5; 3],
            std: [0.5; 3],
            ..processor_without_rescale()
        };
        let image = crate::test_support::lcg_rgb_image(70, 100, 31);
        let [float32, float16, _] = REFERENCE_DIGESTS_AT_ONE_HALF;
        assert_eq!(
            one_pass(&halves, &image, EncoderDtype::Float32),
            float32,
            "a set mean and std, float32"
        );
        assert_eq!(
            one_pass(&halves, &image, EncoderDtype::Float16),
            float16,
            "a set mean and std, float16"
        );
    }
}
