//! Inkling2 native still-image preprocessing, without training-only virtual resizing.

use std::collections::{HashMap, TryReserveError};

use image::{DynamicImage, GenericImageView};
use ndarray::{ArrayD, IxDyn};
use serde_json::{json, Value};

use crate::{
    buffer_pool,
    encoder_inputs::{f32_to_bf16_bits, f32_to_f16_bits, EncoderDtype, EncoderInput, PixelNorm},
    vision::{
        preprocessor_config::PreProcessorConfig,
        processor::{ModelSpecificValue, PreprocessedEncoderInputs, VisionPreProcessor},
        scratch,
        transforms::TransformError,
    },
};

const PATCH_SIZE: usize = 40;
const TEMPORAL_PATCH_SIZE: usize = 2;
const PATCH_VALUES: usize = TEMPORAL_PATCH_SIZE * PATCH_SIZE * PATCH_SIZE * 3;
// Horizontal patch strip width keeping active dual-slot write streams within the L1 DTLB.
const PATCH_X_TILE: usize = 8;
// Keep the existing Inkling allocation bound; oversized inputs fail without resizing.
const MAX_PATCHES: usize = super::inkling::DEFAULT_INKLING_MAX_PATCHES;
const MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const STD: [f32; 3] = [0.26862954, 0.2613026, 0.2757771];

#[derive(Debug, Clone, Copy, Default)]
pub struct Inkling2ImageProcessor;

impl Inkling2ImageProcessor {
    pub fn new() -> Self {
        Self
    }

    pub(crate) fn from_preprocessor_config(
        config: &PreProcessorConfig,
    ) -> Result<Self, TransformError> {
        Self::validate_config(config)?;
        Ok(Self)
    }

    /// Require the checkpoint's fixed preprocessing policy: the native `image_preprocessing.json`
    /// or the released Transformers `Inkling2ImageProcessor` section, whose omitted fields take
    /// equal class defaults.
    pub fn validate_config(config: &PreProcessorConfig) -> Result<(), TransformError> {
        if Self::is_native_policy(config) || Self::is_transformers_policy(config) {
            return Ok(());
        }
        Err(TransformError::ShapeError(
            "Inkling2 requires its native image_preprocessing.json or the released processor_config.json Inkling2ImageProcessor section; resize, virtual-size and normalization overrides are unsupported".to_string(),
        ))
    }

    fn has_generic_override(config: &PreProcessorConfig) -> bool {
        config.do_pad.is_some()
            || config.do_resize.is_some()
            || config.do_center_crop.is_some()
            || config.resampling.is_some()
            || config.crop_size.is_some()
            || config.merge_size.is_some()
            || config.min_pixels.is_some()
            || config.max_pixels.is_some()
            || config.num_crops.is_some()
            || config.dynamic_hd.is_some()
            || config.max_image_tiles.is_some()
            || config.num_img_tokens.is_some()
            || config.im_start_token.is_some()
            || config.im_end_token.is_some()
            || config.slice_start_token.is_some()
            || config.slice_end_token.is_some()
            || config.vision_start_token.is_some()
            || config.vision_end_token.is_some()
    }

    fn is_native_policy(config: &PreProcessorConfig) -> bool {
        let expected = json!({
            "include_extra_column": false,
            "rescale_image_frac": null,
            "rescale_image_max_upscaled_long_edge": null,
            "stretch_to_padded_grid": false,
            "overlay_rgba_images_on_checkerboard": true,
            "requires_image_grid_thw": true
        });
        let native_extra = Value::Object(config.extra.clone().into_iter().collect());
        config
            .patch_size
            .as_ref()
            .is_some_and(|size| size.height == Some(40) && size.width == Some(40))
            && config.temporal_patch_size == Some(TEMPORAL_PATCH_SIZE)
            && native_extra == expected
            && !Self::has_generic_override(config)
            && config.do_convert_rgb.is_none()
            && config.do_normalize.is_none()
            && config.do_rescale.is_none()
            && config.image_mean.is_none()
            && config.image_std.is_none()
            && config.rescale_factor.is_none()
            && config.size.is_none()
            && config
                .image_processor_type
                .as_deref()
                .is_none_or(|name| name == "Inkling2ImageProcessor")
    }

    fn is_transformers_policy(config: &PreProcessorConfig) -> bool {
        let half = |values: &Option<Vec<f64>>| {
            values
                .as_deref()
                .is_none_or(|values| values == [0.5, 0.5, 0.5])
        };
        let size = HashMap::from([("height".to_string(), 40), ("width".to_string(), 40)]);
        config.image_processor_type.as_deref() == Some("Inkling2ImageProcessor")
            && config.do_convert_rgb.is_none_or(|on| on)
            && config.do_normalize.is_none_or(|on| on)
            && config.do_rescale.is_none_or(|on| on)
            && half(&config.image_mean)
            && half(&config.image_std)
            && config
                .rescale_factor
                .is_none_or(|factor| factor == 1.0 / 255.0)
            && config.size.as_ref().is_none_or(|value| *value == size)
            && config.patch_size.is_none()
            && config.temporal_patch_size.is_none()
            && config.extra.is_empty()
            && !Self::has_generic_override(config)
    }

    /// The reference's three separate f32 steps, which a fused form could round differently.
    fn normalized(raw: f32, channel: usize) -> f32 {
        let scaled = raw / 255.0_f32;
        (scaled - MEAN[channel]) / STD[channel]
    }

    fn write_rgb_image<E: Copy, const N: usize>(
        rgb: &[[u8; 3]],
        width: usize,
        height: usize,
        patch_cols: usize,
        table: &[[[E; N]; 256]; 3],
        padding: &[E],
        img_dst: &mut [E],
    ) {
        let patch_elems = N * PATCH_VALUES;
        let slot_elems = patch_elems / TEMPORAL_PATCH_SIZE;
        let row_elems = N * PATCH_SIZE * 3;
        let band_stride = patch_cols * patch_elems;

        for (patch_y, band_row) in img_dst.chunks_exact_mut(band_stride).enumerate() {
            for (tile_idx, tile_dst) in band_row.chunks_mut(PATCH_X_TILE * patch_elems).enumerate()
            {
                let px_base = tile_idx * PATCH_X_TILE;
                for dy in 0..PATCH_SIZE {
                    let y = patch_y * PATCH_SIZE + dy;
                    let dy_off = dy * row_elems;
                    if y < height {
                        let src_row = &rgb[y * width..(y + 1) * width];
                        for (local_px, patch_dst) in
                            tile_dst.chunks_exact_mut(patch_elems).enumerate()
                        {
                            let patch_x = px_base + local_px;
                            let (slot0, slot1) = patch_dst.split_at_mut(slot_elems);
                            let d0 = &mut slot0[dy_off..dy_off + row_elems];
                            let d1 = &mut slot1[dy_off..dy_off + row_elems];
                            let x0 = patch_x * PATCH_SIZE;
                            let x1 = (x0 + PATCH_SIZE).min(width);
                            let count = x1 - x0;
                            let (w0, pad0) = d0.split_at_mut(count * 3 * N);
                            let (w1, pad1) = d1.split_at_mut(count * 3 * N);
                            for ((&[r, g, b], o0), o1) in src_row[x0..x1]
                                .iter()
                                .zip(w0.chunks_exact_mut(3 * N))
                                .zip(w1.chunks_exact_mut(3 * N))
                            {
                                let px = [
                                    table[0][usize::from(r)],
                                    table[1][usize::from(g)],
                                    table[2][usize::from(b)],
                                ];
                                let flat = px.as_flattened();
                                o0.copy_from_slice(flat);
                                o1.copy_from_slice(flat);
                            }
                            for (o0, o1) in pad0
                                .chunks_exact_mut(3 * N)
                                .zip(pad1.chunks_exact_mut(3 * N))
                            {
                                o0.copy_from_slice(padding);
                                o1.copy_from_slice(padding);
                            }
                        }
                    } else {
                        for patch_dst in tile_dst.chunks_exact_mut(patch_elems) {
                            let (slot0, slot1) = patch_dst.split_at_mut(slot_elems);
                            let d0 = &mut slot0[dy_off..dy_off + row_elems];
                            let d1 = &mut slot1[dy_off..dy_off + row_elems];
                            for (o0, o1) in
                                d0.chunks_exact_mut(3 * N).zip(d1.chunks_exact_mut(3 * N))
                            {
                                o0.copy_from_slice(padding);
                                o1.copy_from_slice(padding);
                            }
                        }
                    }
                }
            }
        }
    }

    /// `take` returns exactly the `elements` values it is asked for; every one is overwritten.
    fn batch<E: Copy, const N: usize>(
        images: &[&DynamicImage],
        take: impl FnOnce(usize) -> Result<Vec<E>, TransformError>,
        level: impl Fn(f32, usize) -> [E; N],
        finish: impl FnOnce(Vec<E>, usize) -> Result<EncoderInput, TransformError>,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        let mut counts = Vec::with_capacity(images.len());
        let mut sizes = Vec::with_capacity(images.len());
        let mut grids = Vec::with_capacity(images.len() * 3);
        let mut original = Vec::with_capacity(images.len() * 3);
        let mut total = 0usize;
        for image in images {
            let (width, height) = image.dimensions();
            if width == 0 || height == 0 {
                return Err(TransformError::ShapeError(
                    "Inkling2 image dimensions must be positive".to_string(),
                ));
            }
            let rows = (height as usize).div_ceil(PATCH_SIZE);
            let columns = (width as usize).div_ceil(PATCH_SIZE);
            let count = rows.checked_mul(columns).and_then(|n| total.checked_add(n));
            let Some(next_total) = count.filter(|&n| n <= MAX_PATCHES) else {
                return Err(TransformError::ShapeError(format!(
                    "Inkling2 preprocessing exceeds the {MAX_PATCHES}-patch allocation limit"
                )));
            };
            counts.push(next_total - total);
            sizes.push((width, height));
            grids.extend([1, rows as i64, columns as i64]);
            original.extend([1, i64::from(height), i64::from(width)]);
            total = next_total;
        }

        let patch_elems = N * PATCH_VALUES;
        let slot_elems = patch_elems / TEMPORAL_PATCH_SIZE;
        let mut output = take(total * patch_elems)?;
        let padding_arr = std::array::from_fn::<_, 3, _>(|channel| level(-1.0, channel));
        let padding = padding_arr.as_flattened();
        let table: [[[E; N]; 256]; 3] = std::array::from_fn(|channel| {
            std::array::from_fn(|value| level(value as f32, channel))
        });
        let mut out_patch_offset = 0usize;
        for (image, &img_patches) in images.iter().zip(&counts) {
            let img_dst = &mut output
                [out_patch_offset * patch_elems..(out_patch_offset + img_patches) * patch_elems];
            out_patch_offset += img_patches;
            let (width, height) = (image.width() as usize, image.height() as usize);
            let patch_rows = height.div_ceil(PATCH_SIZE);
            let patch_cols = width.div_ceil(PATCH_SIZE);
            if let Some(rgb) = image.as_rgb8() {
                let rgb = rgb.as_raw().as_chunks::<3>().0;
                Self::write_rgb_image(rgb, width, height, patch_cols, &table, padding, img_dst);
                continue;
            }
            let owned_rgba;
            let rgba = match image.as_rgba8() {
                Some(rgba) => rgba,
                None => {
                    owned_rgba = image.to_rgba8();
                    &owned_rgba
                }
            }
            .as_raw()
            .as_chunks::<4>()
            .0;
            let mut block = [[[0u8; 4]; PATCH_SIZE]; PATCH_SIZE];
            let mut p_idx = 0usize;
            for patch_y in 0..patch_rows {
                for patch_x in 0..patch_cols {
                    let patch_dst = &mut img_dst[p_idx * patch_elems..(p_idx + 1) * patch_elems];
                    p_idx += 1;
                    let (slot0, slot1) = patch_dst.split_at_mut(slot_elems);
                    let columns = patch_x * PATCH_SIZE..((patch_x + 1) * PATCH_SIZE).min(width);
                    let rows = patch_y * PATCH_SIZE..((patch_y + 1) * PATCH_SIZE).min(height);
                    for (row, y) in block.iter_mut().zip(rows) {
                        row[..columns.len()].copy_from_slice(
                            &rgba[y * width + columns.start..y * width + columns.end],
                        );
                    }
                    let mut off = 0usize;
                    for y in patch_y * PATCH_SIZE..(patch_y + 1) * PATCH_SIZE {
                        let copied = if y < height { columns.len() } else { 0 };
                        let row = &block[y - patch_y * PATCH_SIZE][..copied];
                        for (x, &[red, green, blue, alpha]) in columns.clone().zip(row) {
                            let [red, green, blue] = if alpha == u8::MAX {
                                [red, green, blue]
                            } else {
                                let alpha = u32::from(alpha);
                                let background = if (x / 8 + y / 8) % 2 == 0 { 204 } else { 153 };
                                [red, green, blue].map(|value| {
                                    ((u32::from(value) * alpha + background * (255 - alpha) + 127)
                                        / 255) as u8
                                })
                            };
                            let px = [
                                table[0][usize::from(red)],
                                table[1][usize::from(green)],
                                table[2][usize::from(blue)],
                            ];
                            slot0[off..off + 3 * N].copy_from_slice(px.as_flattened());
                            off += 3 * N;
                        }
                        for _ in copied..PATCH_SIZE {
                            slot0[off..off + 3 * N].copy_from_slice(padding);
                            off += 3 * N;
                        }
                    }
                    slot1.copy_from_slice(slot0);
                }
            }
        }
        let tensor = finish(output, total)?;
        let tokens_per_item = counts.iter().map(|&count| count as i64).collect();
        Ok(PreprocessedEncoderInputs::new(tensor, counts, sizes)
            .with_extra(
                "tokens_per_item",
                ModelSpecificValue::int_1d(tokens_per_item),
            )
            .with_extra(
                "vision_grid_thw",
                ModelSpecificValue::int_2d(grids, images.len(), 3),
            )
            .with_extra(
                "vision_original_thw",
                ModelSpecificValue::int_2d(original, images.len(), 3),
            ))
    }
}

fn refused(error: TryReserveError) -> TransformError {
    TransformError::ReserveRefused(format!("Inkling2 patch allocation failed: {error}"))
}

impl VisionPreProcessor for Inkling2ImageProcessor {
    fn default_mean(&self) -> [f64; 3] {
        super::inkling::INKLING_IMAGE_MEAN
    }

    fn default_std(&self) -> [f64; 3] {
        super::inkling::INKLING_IMAGE_STD
    }

    /// Transparent pixels are composited over the native checkerboard here,
    /// so the frame must reach the processor with its alpha channel.
    fn keeps_alpha(&self) -> bool {
        true
    }

    fn preprocess(
        &self,
        images: &[&DynamicImage],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        Self::batch(
            images,
            |elements| {
                let mut v = scratch::try_reserve_f32_for_whole_write(elements).map_err(refused)?;
                if v.len() >= elements {
                    v.truncate(elements);
                } else {
                    v.resize(elements, 0.0);
                }
                Ok(v)
            },
            |raw, channel| [Self::normalized(raw, channel)],
            |output, total| {
                ArrayD::from_shape_vec(IxDyn(&[total, 2, 40, 40, 3]), output)
                    .map(EncoderInput::from)
                    .map_err(|error| TransformError::ShapeError(error.to_string()))
            },
        )
    }

    /// `None` for a byte wire (the pipeline emits floats).
    fn preprocess_wire(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        // A byte's level is this norm's in both narrow dtypes, and not in float32, where the norm
        // only approximates the levels the wire holds.
        let norm = PixelNorm {
            scale: 1.0,
            offset: MEAN.map(|mean| mean * 255.0),
            divisor: STD.map(|std| std * 255.0),
            channel_block: 1,
        };
        let take = |elements: usize| buffer_pool::try_take(elements).map_err(refused);
        let finish = |wire: Vec<u8>, total: usize| {
            EncoderInput::wire(wire, dtype, vec![total, 2, 40, 40, 3], norm)
                .map_err(TransformError::ShapeError)
        };
        let narrow: fn(f32) -> u16 = match dtype {
            EncoderDtype::BFloat16 => f32_to_bf16_bits,
            EncoderDtype::Float16 => f32_to_f16_bits,
            EncoderDtype::Float32 => {
                return Some(Self::batch(
                    images,
                    take,
                    |raw, channel| Self::normalized(raw, channel).to_le_bytes(),
                    finish,
                ));
            }
            EncoderDtype::Uint8 => return None,
        };
        Some(Self::batch(
            images,
            take,
            |raw, channel| narrow(Self::normalized(raw, channel)).to_le_bytes(),
            finish,
        ))
    }

    fn calculate_num_tokens(&self, width: u32, height: u32) -> Result<usize, TransformError> {
        if width == 0 || height == 0 {
            return Err(TransformError::ShapeError(
                "Inkling2 image dimensions must be positive".to_string(),
            ));
        }
        Ok((height as usize).div_ceil(PATCH_SIZE) * (width as usize).div_ceil(PATCH_SIZE))
    }

    fn model_name(&self) -> &'static str {
        "inkling2"
    }

    fn get_processed_size(&self) -> Option<(u32, u32)> {
        None
    }
}

#[cfg(test)]
mod tests {
    use image::{Rgb, RgbImage, Rgba, RgbaImage};
    use serde_json::json;

    use super::*;
    use crate::vision::processor::VideoClipOptions;

    fn config() -> PreProcessorConfig {
        PreProcessorConfig::from_value(json!({
            "patch_size": 40, "temporal_patch_size": 2,
            "include_extra_column": false,
            "rescale_image_frac": null, "rescale_image_max_upscaled_long_edge": null,
            "stretch_to_padded_grid": false,
            "overlay_rgba_images_on_checkerboard": true, "requires_image_grid_thw": true
        }))
        .expect("native configuration")
    }

    fn pixels(width: u32, height: u32, alpha: bool) -> DynamicImage {
        let value = |x: u32, y: u32, channel: u32| ((x * 17 + y * 31 + channel * 67) % 256) as u8;
        if alpha {
            DynamicImage::ImageRgba8(RgbaImage::from_fn(width, height, |x, y| {
                Rgba(std::array::from_fn(|c| value(x, y, c as u32)))
            }))
        } else {
            DynamicImage::ImageRgb8(RgbImage::from_fn(width, height, |x, y| {
                Rgb(std::array::from_fn(|c| value(x, y, c as u32)))
            }))
        }
    }

    fn bf16_hash(values: &[f32]) -> String {
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        for value in values {
            let bits = value.to_bits();
            let rounded = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16;
            for byte in rounded.to_le_bytes() {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        format!("{hash:016x}")
    }

    fn integers(output: &PreprocessedEncoderInputs, name: &str) -> Vec<i64> {
        match &output.model_specific[name] {
            ModelSpecificValue::IntTensor { data, shape } => {
                assert_eq!(shape, &[output.batch_size(), 3]);
                data.clone()
            }
            other => panic!("expected integer grid, got {other:?}"),
        }
    }

    #[test]
    fn inkling2_native_bf16_matches_pinned_python_oracle() {
        // Pinned image_processing.py SHA256 c7698d4942314a00afb82de553339454a
        // aa9afa67df40cc891d4e47b619452ac; generated with its actual preprocess().
        let cases = [
            (1, 1, false, "7c93dbb9eb757061"),
            (39, 39, false, "e825d7b5284b407d"),
            (40, 40, false, "3060ce5f78fa16ed"),
            (41, 41, false, "6f7dcc8f1ecb8249"),
            (80, 80, false, "75561f363c664ee1"),
            (41, 39, false, "88f3cd8c9010817d"),
            (39, 41, false, "1c45f4a48eaae715"),
            (80, 40, false, "b82b747d5f838d45"),
            (17, 9, true, "740a53642f7bee95"),
            (41, 39, true, "571dd96bce3882c1"),
        ];
        let processor = Inkling2ImageProcessor::new();
        for (width, height, alpha, expected) in cases {
            let output = processor
                .preprocess(&[&pixels(width, height, alpha)])
                .expect("native image");
            let rows = height.div_ceil(40);
            let columns = width.div_ceil(40);
            let count = (rows * columns) as usize;
            assert_eq!(output.encoder_input.shape(), &[count, 2, 40, 40, 3]);
            assert_eq!(output.feature_token_counts, [count]);
            assert_eq!(output.item_sizes, [(width, height)]);
            assert_eq!(
                integers(&output, "vision_grid_thw"),
                [1, i64::from(rows), i64::from(columns)]
            );
            assert_eq!(
                integers(&output, "vision_original_thw"),
                [1, i64::from(height), i64::from(width)]
            );
            assert_eq!(
                processor.calculate_num_tokens(width, height).unwrap(),
                count
            );
            let data = output.encoder_input.flat_f32();
            assert_eq!(
                bf16_hash(&data),
                expected,
                "{width}x{height}, alpha={alpha}"
            );
            for patch in data.as_chunks::<PATCH_VALUES>().0 {
                assert_eq!(&patch[..PATCH_VALUES / 2], &patch[PATCH_VALUES / 2..]);
            }
        }
    }

    #[test]
    fn inkling2_multiple_images_keep_grid_and_feature_order() {
        let output = Inkling2ImageProcessor::new()
            .preprocess(&[&pixels(41, 39, false), &pixels(17, 9, true)])
            .expect("multiple native images");
        assert_eq!(output.feature_token_counts, [2, 1]);
        match &output.model_specific["tokens_per_item"] {
            ModelSpecificValue::IntTensor { data, shape } => {
                assert_eq!(data, &[2, 1]);
                assert_eq!(shape, &[2]);
            }
            other => panic!("expected per-image counts, got {other:?}"),
        }
        assert_eq!(integers(&output, "vision_grid_thw"), [1, 1, 2, 1, 1, 1]);
        assert_eq!(
            integers(&output, "vision_original_thw"),
            [1, 39, 41, 1, 9, 17]
        );
        let data = output.encoder_input.flat_f32();
        assert_eq!(bf16_hash(&data[..2 * PATCH_VALUES]), "88f3cd8c9010817d");
        assert_eq!(bf16_hash(&data[2 * PATCH_VALUES..]), "740a53642f7bee95");
    }

    #[test]
    fn inkling2_checkerboard_uses_integer_rounding_and_negative_raw_padding() {
        let mut image = RgbaImage::new(9, 9);
        image.put_pixel(1, 0, Rgba([10, 20, 30, 255]));
        image.put_pixel(8, 0, Rgba([255, 0, 51, 128]));
        let output = Inkling2ImageProcessor::new()
            .preprocess(&[&DynamicImage::ImageRgba8(image)])
            .expect("transparent image");
        let data = output.encoder_input.flat_f32();
        for (x, y, rgb) in [
            (0, 0, [204, 204, 204]),
            (1, 0, [10, 20, 30]),
            (8, 0, [204, 76, 102]),
            (0, 8, [153, 153, 153]),
            (8, 8, [204, 204, 204]),
            (9, 0, [-1, -1, -1]),
        ] {
            for channel in 0..3 {
                let scaled = rgb[channel] as f32 / 255.0_f32;
                let expected = (scaled - MEAN[channel]) / STD[channel];
                assert_eq!(
                    data[(y * 40 + x) * 3 + channel].to_bits(),
                    expected.to_bits()
                );
            }
        }
    }

    #[test]
    fn inkling2_rgba_walk_agrees_with_the_rgb_walk_and_the_converted_copy() {
        // One pixel past the first patch row is partly transparent, where the checkerboard phase by
        // the image's row and by the row inside the patch differ.
        let rgb = pixels(81, 81, false);
        let mut rgba = rgb.to_rgba8();
        rgba.get_pixel_mut(9, 48).0[3] = 128;
        let deep = image::ImageBuffer::from_fn(81, 81, |x, y| {
            Rgba(rgba.get_pixel(x, y).0.map(|value| u16::from(value) * 257))
        });
        let bits = |image: DynamicImage| -> Vec<u32> {
            let output = Inkling2ImageProcessor::new()
                .preprocess(&[&image])
                .expect("native image");
            let data = output.encoder_input.flat_f32();
            data.iter().map(|value| value.to_bits()).collect()
        };
        let mut expected = bits(rgb);
        // (105, 172, 239) at alpha 128 over the background 153.
        for (channel, value) in [129_u8, 163, 196].into_iter().enumerate() {
            let level = ((f32::from(value) / 255.0_f32 - MEAN[channel]) / STD[channel]).to_bits();
            let at = 3 * PATCH_VALUES + (8 * PATCH_SIZE + 9) * 3 + channel;
            expected[at] = level;
            expected[at + PATCH_VALUES / 2] = level;
        }
        let in_place = bits(DynamicImage::ImageRgba8(rgba));
        assert_eq!(in_place, expected);
        assert_eq!(bits(DynamicImage::ImageRgba16(deep)), in_place);
    }

    #[test]
    fn inkling2_rejects_missing_native_policy_and_unsupported_overrides() {
        assert!(Inkling2ImageProcessor::validate_config(&PreProcessorConfig::default()).is_err());
        assert!(
            Inkling2ImageProcessor::from_preprocessor_config(&PreProcessorConfig::default())
                .is_err()
        );
        for (key, value) in [
            ("include_extra_column", json!(true)),
            ("rescale_image_frac", json!(1.0)),
            ("rescale_image_max_upscaled_long_edge", json!(2048)),
            ("stretch_to_padded_grid", json!(true)),
            ("overlay_rgba_images_on_checkerboard", json!(false)),
            ("requires_image_grid_thw", json!(false)),
            ("virtual_width", json!(80)),
        ] {
            let mut config = config();
            config.extra.insert(key.to_string(), value);
            assert!(
                Inkling2ImageProcessor::validate_config(&config).is_err(),
                "{key}"
            );
        }
        let mut wrong = config();
        wrong.do_resize = Some(true);
        assert!(Inkling2ImageProcessor::validate_config(&wrong).is_err());
        wrong = config();
        wrong.patch_size.as_mut().expect("patch size").width = Some(20);
        assert!(Inkling2ImageProcessor::validate_config(&wrong).is_err());
        wrong = config();
        wrong.patch_size.as_mut().expect("patch size").height = Some(20);
        assert!(Inkling2ImageProcessor::validate_config(&wrong).is_err());
    }

    fn released_section() -> Value {
        json!({
            "do_convert_rgb": true,
            "do_normalize": true,
            "do_rescale": true,
            "image_mean": [0.5, 0.5, 0.5],
            "image_processor_type": "Inkling2ImageProcessor",
            "image_std": [0.5, 0.5, 0.5],
            "rescale_factor": 0.00392156862745098,
            "size": {"height": 40, "width": 40}
        })
    }

    #[test]
    fn inkling2_accepts_the_released_transformers_section() {
        let section = PreProcessorConfig::from_value(released_section()).expect("section");
        Inkling2ImageProcessor::from_preprocessor_config(&section).unwrap();
        let minimal = PreProcessorConfig::from_value(
            json!({"image_processor_type": "Inkling2ImageProcessor"}),
        )
        .expect("minimal section");
        Inkling2ImageProcessor::validate_config(&minimal).unwrap();
    }

    #[test]
    fn inkling2_rejects_changed_transformers_sections() {
        for (key, value) in [
            ("image_processor_type", json!("CLIPImageProcessor")),
            ("do_convert_rgb", json!(false)),
            ("do_normalize", json!(false)),
            ("do_rescale", json!(false)),
            ("image_mean", json!([0.48145466, 0.4578275, 0.40821073])),
            ("image_std", json!([0.26862954, 0.26130258, 0.27577711])),
            ("rescale_factor", json!(1.0)),
            ("size", json!({"height": 20, "width": 20})),
            ("do_resize", json!(true)),
            ("patch_size", json!(40)),
            ("temporal_patch_size", json!(2)),
            ("overlay_rgba_images_on_checkerboard", json!(true)),
        ] {
            let mut section = released_section();
            section[key] = value;
            let config = PreProcessorConfig::from_value(section).expect("section");
            assert!(
                Inkling2ImageProcessor::validate_config(&config).is_err(),
                "{key}"
            );
        }
        let mut untyped = released_section();
        untyped
            .as_object_mut()
            .expect("object")
            .remove("image_processor_type");
        let config = PreProcessorConfig::from_value(untyped).expect("section");
        assert!(Inkling2ImageProcessor::validate_config(&config).is_err());
    }

    #[test]
    fn inkling2_native_policy_rejects_transformers_fields() {
        let mut mixed = config();
        mixed.image_mean = Some(vec![0.5, 0.5, 0.5]);
        assert!(Inkling2ImageProcessor::validate_config(&mixed).is_err());
    }

    #[test]
    fn inkling2_empty_batch_and_invalid_dimensions_are_explicit() {
        let processor = Inkling2ImageProcessor::from_preprocessor_config(&config()).unwrap();
        let empty = processor.preprocess(&[]).expect("native empty batch");
        assert_eq!(empty.encoder_input.shape(), &[0, 2, 40, 40, 3]);
        assert!(integers(&empty, "vision_grid_thw").is_empty());
        assert!(processor.calculate_num_tokens(0, 1).is_err());
        assert!(processor.preprocess(&[&pixels(0, 1, false)]).is_err());
        assert!(processor
            .preprocess_video(&[pixels(1, 1, false)], &VideoClipOptions::sampled_at(1.0))
            .is_err());
        assert!(processor.keeps_alpha());
    }

    #[test]
    fn inkling2_rejects_each_generic_override_by_itself() {
        type Set = fn(&mut PreProcessorConfig);
        let overrides: [(&str, Set); 18] = [
            ("do_pad", |c| c.do_pad = Some(false)),
            ("do_resize", |c| c.do_resize = Some(false)),
            ("do_center_crop", |c| c.do_center_crop = Some(false)),
            ("resampling", |c| c.resampling = Some(0)),
            ("crop_size", |c| c.crop_size = Some(HashMap::new())),
            ("merge_size", |c| c.merge_size = Some(1)),
            ("min_pixels", |c| c.min_pixels = Some(1)),
            ("max_pixels", |c| c.max_pixels = Some(1)),
            ("num_crops", |c| c.num_crops = Some(1)),
            ("dynamic_hd", |c| c.dynamic_hd = Some(1)),
            ("max_image_tiles", |c| c.max_image_tiles = Some(1)),
            ("num_img_tokens", |c| c.num_img_tokens = Some(1)),
            ("im_start_token", |c| c.im_start_token = Some(String::new())),
            ("im_end_token", |c| c.im_end_token = Some(String::new())),
            ("slice_start_token", |c| {
                c.slice_start_token = Some(String::new());
            }),
            ("slice_end_token", |c| {
                c.slice_end_token = Some(String::new());
            }),
            ("vision_start_token", |c| {
                c.vision_start_token = Some(String::new());
            }),
            ("vision_end_token", |c| {
                c.vision_end_token = Some(String::new());
            }),
        ];
        let section = PreProcessorConfig::from_value(released_section()).expect("section");
        for base in [config(), section] {
            Inkling2ImageProcessor::validate_config(&base).expect("the base loads");
            for (name, set) in overrides {
                let mut changed = base.clone();
                set(&mut changed);
                assert!(
                    Inkling2ImageProcessor::validate_config(&changed).is_err(),
                    "{name}"
                );
            }
        }
    }

    /// The patch bound counts the whole batch: one patch above it is refused by that bound, in
    /// one image and in two images that exceed it only together.
    #[test]
    fn inkling2_refuses_a_batch_above_the_patch_bound() {
        let processor = Inkling2ImageProcessor::from_preprocessor_config(&config()).unwrap();
        let strip = |patches: usize| {
            DynamicImage::ImageRgb8(RgbImage::new((patches * PATCH_SIZE) as u32, 1))
        };
        let (above, half) = (strip(MAX_PATCHES + 1), strip(MAX_PATCHES / 2 + 1));
        for batch in [vec![&above], vec![&half, &half]] {
            let Err(TransformError::ShapeError(why)) = processor.preprocess(&batch) else {
                panic!("a batch above the patch bound was not refused as a shape");
            };
            assert!(why.contains("allocation limit"), "{why}");
        }
    }

    #[test]
    fn inkling2_wire_is_the_float_tensor_written_in_both_narrow_dtypes() {
        let processor = Inkling2ImageProcessor::from_preprocessor_config(&config()).unwrap();
        let images = [&pixels(83, 121, false), &pixels(57, 80, true)];
        let two_pass = processor.preprocess(&images).unwrap();
        for dtype in [EncoderDtype::BFloat16, EncoderDtype::Float16] {
            let narrow = |level: f32| match dtype {
                EncoderDtype::BFloat16 => f32_to_bf16_bits(level),
                _ => f32_to_f16_bits(level),
            };
            let wire = processor.preprocess_wire(&images, dtype).unwrap().unwrap();
            assert_eq!(wire.feature_token_counts, two_pass.feature_token_counts);
            assert_eq!(
                integers(&wire, "vision_grid_thw"),
                integers(&two_pass, "vision_grid_thw")
            );
            assert_eq!(wire.encoder_input.shape(), two_pass.encoder_input.shape());
            let levels = wire.encoder_input.pixel_norm().unwrap().table_f32();
            for (channel, levels) in levels.iter().enumerate() {
                for (value, &level) in levels.iter().enumerate() {
                    assert_eq!(
                        narrow(level),
                        narrow(Inkling2ImageProcessor::normalized(value as f32, channel)),
                        "{dtype} channel {channel} byte {value}"
                    );
                }
            }
            assert!(
                wire.encoder_input.into_bytes_as(dtype).unwrap()
                    == two_pass.encoder_input.write_as(dtype),
                "{dtype}: the wire differs from the float tensor's bytes"
            );
        }
        assert!(processor
            .preprocess_wire(&images, EncoderDtype::Uint8)
            .is_none());
    }

    #[test]
    fn inkling2_float32_wire_is_the_float_tensor_written_out() {
        let processor = Inkling2ImageProcessor::from_preprocessor_config(&config()).unwrap();
        let images = [&pixels(83, 121, false), &pixels(57, 80, true)];
        let two_pass = processor.preprocess(&images).unwrap();
        let wire = processor
            .preprocess_wire(&images, EncoderDtype::Float32)
            .unwrap()
            .unwrap();
        assert_eq!(wire.feature_token_counts, two_pass.feature_token_counts);
        assert_eq!(
            integers(&wire, "vision_grid_thw"),
            integers(&two_pass, "vision_grid_thw")
        );
        assert_eq!(wire.encoder_input.shape(), two_pass.encoder_input.shape());
        assert!(matches!(
            wire.encoder_input,
            EncoderInput::Wire {
                dtype: EncoderDtype::Float32,
                ..
            }
        ));
        assert!(
            wire.encoder_input
                .into_bytes_as(EncoderDtype::Float32)
                .unwrap()
                == two_pass.encoder_input.write_as(EncoderDtype::Float32),
            "float32: the wire differs from the float tensor's bytes"
        );
    }

    fn reference_rgb_f32(image: &DynamicImage) -> Vec<f32> {
        let rgb = image.as_rgb8().expect("rgb image");
        let (width, height) = (image.width() as usize, image.height() as usize);
        let patch_rows = height.div_ceil(PATCH_SIZE);
        let patch_cols = width.div_ceil(PATCH_SIZE);
        let mut out = Vec::with_capacity(patch_rows * patch_cols * PATCH_VALUES);
        for py in 0..patch_rows {
            for px in 0..patch_cols {
                let start = out.len();
                for dy in 0..PATCH_SIZE {
                    let y = py * PATCH_SIZE + dy;
                    for dx in 0..PATCH_SIZE {
                        let x = px * PATCH_SIZE + dx;
                        if x < width && y < height {
                            let p = rgb.get_pixel(x as u32, y as u32).0;
                            for (c, &v) in p.iter().enumerate() {
                                out.push(Inkling2ImageProcessor::normalized(f32::from(v), c));
                            }
                        } else {
                            for c in 0..3 {
                                out.push(Inkling2ImageProcessor::normalized(-1.0, c));
                            }
                        }
                    }
                }
                out.extend_from_within(start..start + PATCH_VALUES / TEMPORAL_PATCH_SIZE);
            }
        }
        out
    }

    #[test]
    fn inkling2_tiled_rgb_writer_matches_reference_across_tile_borders_partial_edges_and_wires() {
        use crate::buffer_pool::{allocation_capacity, with_pool, BufferPool, SMALLEST};

        let processor = Inkling2ImageProcessor::new();
        let tile_w = (PATCH_X_TILE * PATCH_SIZE) as u32;
        let shapes = [
            (1, 1),
            (1, 41),
            (41, 1),
            (tile_w - PATCH_SIZE as u32, 40),
            (tile_w - 1, 41),
            (tile_w, 40),
            (tile_w + 1, 81),
            (tile_w + PATCH_SIZE as u32, 40),
            (tile_w + PATCH_SIZE as u32 + 7, 43),
        ];
        for (w, h) in shapes {
            let img = pixels(w, h, false);
            let want_f32 = reference_rgb_f32(&img);
            let got = processor.preprocess(&[&img]).expect("preprocess");
            let got_f32 = got.encoder_input.flat_f32();
            assert_eq!(got_f32.len(), want_f32.len(), "{w}x{h} len");
            for (i, (&g, &e)) in got_f32.iter().zip(&want_f32).enumerate() {
                assert_eq!(g.to_bits(), e.to_bits(), "{w}x{h} f32 mismatch at {i}");
            }
            for dtype in [
                EncoderDtype::BFloat16,
                EncoderDtype::Float16,
                EncoderDtype::Float32,
            ] {
                let want_wire: Vec<u8> = match dtype {
                    EncoderDtype::BFloat16 => want_f32
                        .iter()
                        .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
                        .collect(),
                    EncoderDtype::Float16 => want_f32
                        .iter()
                        .flat_map(|&v| f32_to_f16_bits(v).to_le_bytes())
                        .collect(),
                    EncoderDtype::Float32 => {
                        want_f32.iter().flat_map(|&v| v.to_le_bytes()).collect()
                    }
                    EncoderDtype::Uint8 => continue,
                };
                let wire = processor
                    .preprocess_wire(&[&img], dtype)
                    .expect("wire supported")
                    .expect("wire ok");
                let got_wire = wire.encoder_input.into_bytes_as(dtype).expect("bytes");
                assert_eq!(got_wire, want_wire, "{w}x{h} {dtype} wire mismatch");
            }
            assert!(processor
                .preprocess_wire(&[&img], EncoderDtype::Uint8)
                .is_none());
        }

        // Explicit RGBA checkerboard channel-order check on the 41x41 fixture (hard-coded cols).
        let rgba_41 = pixels(41, 41, true);
        let rgba_raw = rgba_41.as_rgba8().unwrap();
        let rgba_out = processor
            .preprocess(&[&rgba_41])
            .expect("rgba preprocess")
            .encoder_input;
        let rgba_flat = rgba_out.flat_f32();
        for &(x, y) in &[(0u32, 0u32), (7, 3), (15, 11), (40, 40)] {
            let [r, g, b, a] = rgba_raw.get_pixel(x, y).0;
            let bg = if (x / 8 + y / 8) % 2 == 0 {
                204u32
            } else {
                153u32
            };
            let comp = |v: u8| {
                if a == u8::MAX {
                    v
                } else {
                    ((u32::from(v) * u32::from(a) + bg * (255 - u32::from(a)) + 127) / 255) as u8
                }
            };
            let px = (x as usize) / PATCH_SIZE;
            let py = (y as usize) / PATCH_SIZE;
            let cols = 41usize.div_ceil(PATCH_SIZE);
            let base = (py * cols + px) * PATCH_VALUES
                + ((y as usize) % PATCH_SIZE) * PATCH_SIZE * 3
                + ((x as usize) % PATCH_SIZE) * 3;
            for (c, v) in [comp(r), comp(g), comp(b)].into_iter().enumerate() {
                let want = Inkling2ImageProcessor::normalized(f32::from(v), c);
                assert_eq!(rgba_flat[base + c].to_bits(), want.to_bits(), "rgba ch {c}");
                assert_eq!(
                    rgba_flat[base + PATCH_VALUES / TEMPORAL_PATCH_SIZE + c].to_bits(),
                    want.to_bits(),
                    "rgba slot1 ch {c}"
                );
            }
        }

        // Shapes below `SMALLEST` or the f32 shelf floor: plain equality runs (no silent skip).
        let lt_8_across = pixels(123, 41, false);
        for (label, img, plain_dtypes) in [
            (
                "one_patch",
                pixels(40, 40, false),
                &[
                    EncoderDtype::BFloat16,
                    EncoderDtype::Float16,
                    EncoderDtype::Float32,
                ][..],
            ),
            (
                "rgba_41x41",
                rgba_41,
                &[
                    EncoderDtype::BFloat16,
                    EncoderDtype::Float16,
                    EncoderDtype::Float32,
                ][..],
            ),
            (
                "lt_8_across",
                lt_8_across.clone(),
                &[EncoderDtype::BFloat16, EncoderDtype::Float16][..],
            ),
        ] {
            let ref_input = processor.preprocess(&[&img]).expect("ref").encoder_input;
            for &dtype in plain_dtypes {
                let want = ref_input.write_as(dtype);
                assert!(
                    allocation_capacity(want.len()) < SMALLEST,
                    "{label} {dtype} should be below SMALLEST to stay a plain run"
                );
                let wire = processor
                    .preprocess_wire(&[&img], dtype)
                    .expect("wire supported")
                    .expect("wire ok")
                    .encoder_input
                    .into_bytes_as(dtype)
                    .expect("wire bytes");
                assert_eq!(
                    wire, want,
                    "{label} {dtype}: preprocess_wire differs from preprocess write_as"
                );
            }
            assert!(
                processor
                    .preprocess_wire(&[&img], EncoderDtype::Uint8)
                    .is_none(),
                "{label}: preprocess_wire(Uint8) must return None"
            );
            if img.as_rgb8().is_some() {
                let got_f32 = ref_input.flat_f32();
                let want_f32 = reference_rgb_f32(&img);
                assert_eq!(got_f32.len(), want_f32.len(), "{label} f32 reference len");
                for (i, (&g, &e)) in got_f32.iter().zip(&want_f32).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        e.to_bits(),
                        "{label} f32 differs from reference at {i}"
                    );
                }
            }
        }

        // Run dirty-buffer reuse checks on a fresh thread with private pool & shelf so no
        // parallel test or prior thread-local f32 cache can race or intercept the seeded buffer.
        std::thread::spawn(move || {
            static POISONED: BufferPool = BufferPool::new();
            static POISONED_F32: scratch::Shelf<f32> = scratch::Shelf::new();
            let processor = Inkling2ImageProcessor::new();
            let poison_full = [
                ("partial_last_tile", pixels(tile_w + 3, 121, false)),
                ("large_640x480", pixels(640, 480, false)),
                ("rgba_keep_alpha_pooled", pixels(tile_w + 3, 121, true)),
            ];
            let check_wire_poison =
                |label: &str, img: &DynamicImage, dtype: EncoderDtype, want: &[u8]| {
                    let cap = allocation_capacity(want.len());
                    assert!(
                        cap >= SMALLEST,
                        "{label} {dtype}: must meet buffer_pool::SMALLEST"
                    );
                    for marker in [0xA5_u8, 0x5A_u8] {
                        let _ = POISONED.trim_if_quiet() + POISONED.trim_if_quiet();
                        let mut seed = Vec::with_capacity(cap);
                        seed.resize(cap, marker);
                        seed.truncate(want.len());
                        let ptr = seed.as_ptr();
                        POISONED.recycle(seed);
                        let out = processor
                            .preprocess_wire(&[img], dtype)
                            .expect("float wire supported")
                            .expect("wire ok");
                        let wire_bytes = out
                            .encoder_input
                            .into_wire_bytes_as(dtype)
                            .expect("wire bytes");
                        assert_eq!(
                            wire_bytes.as_slice().as_ptr(),
                            ptr,
                            "{label} {dtype}: must reuse poisoned buffer"
                        );
                        assert_eq!(
                            wire_bytes.as_slice(),
                            want,
                            "{label} {dtype}: must overwrite every byte"
                        );
                        let payload = wire_bytes.into_payload();
                        assert_eq!(payload.len(), want.len(), "{label} {dtype}: payload len");
                        assert_eq!(
                            payload.as_ref(),
                            want,
                            "{label} {dtype}: payload bytes differ from preprocess write_as"
                        );
                        drop(payload);
                    }
                };

            with_pool(&POISONED, || {
                scratch::with_f32_shelf(&POISONED_F32, || {
                    let _ = POISONED.trim_if_quiet() + POISONED.trim_if_quiet();
                    let _ = scratch::trim_shelf_if_quiet() + scratch::trim_shelf_if_quiet();

                    // `lt_8_across` meets SMALLEST on Float32 wire only (307,200 B).
                    let lt8_ref = processor
                        .preprocess(&[&lt_8_across])
                        .expect("lt8 ref")
                        .encoder_input
                        .write_as(EncoderDtype::Float32);
                    check_wire_poison("lt_8_across", &lt_8_across, EncoderDtype::Float32, &lt8_ref);

                    for (label, img) in &poison_full {
                        let ref_input = processor.preprocess(&[img]).expect("ref").encoder_input;
                        for dtype in [
                            EncoderDtype::BFloat16,
                            EncoderDtype::Float16,
                            EncoderDtype::Float32,
                        ] {
                            let want = ref_input.write_as(dtype);
                            check_wire_poison(label, img, dtype, &want);
                        }
                        assert!(
                            processor
                                .preprocess_wire(&[img], EncoderDtype::Uint8)
                                .is_none(),
                            "{label}: preprocess_wire(Uint8) must return None"
                        );
                        let want_f32 = ref_input.flat_f32();
                        let want_u8 = ref_input.write_as(EncoderDtype::Uint8);
                        let f32_cap = want_f32.len() + 1024;
                        for marker in [123.0_f32, f32::NAN] {
                            let _ = scratch::trim_shelf_if_quiet() + scratch::trim_shelf_if_quiet();
                            let _ = scratch::take_f32_shelf_counts();
                            let mut seed = Vec::with_capacity(f32_cap);
                            seed.resize(f32_cap, marker);
                            let seed_bytes = seed.capacity() * size_of::<f32>();
                            let seed_ptr = seed.as_ptr();
                            scratch::give_f32_to_shelf(seed);
                            assert_eq!(
                                POISONED_F32.held(),
                                seed_bytes,
                                "{label}: f32 seed must meet shelf floor"
                            );
                            let got = processor
                                .preprocess(&[img])
                                .expect("preprocess")
                                .encoder_input;
                            let (takes, _) = scratch::take_f32_shelf_counts();
                            assert_eq!(
                                takes, 1,
                                "{label}: f32 fallback must take seeded shelf buffer"
                            );
                            let got_f32 = got.flat_f32();
                            assert_eq!(
                                got_f32.as_ptr(),
                                seed_ptr,
                                "{label}: f32 fallback must reuse poisoned shelf buffer"
                            );
                            assert_eq!(got_f32.len(), want_f32.len(), "{label} f32 len");
                            assert_eq!(
                                got.write_as(EncoderDtype::Uint8),
                                want_u8,
                                "{label}: poisoned shelf u8 fallback differs from fresh preprocess write_as"
                            );
                            assert!(
                                got_f32
                                    .iter()
                                    .zip(want_f32.iter())
                                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                                "{label}: poisoned shelf f32 differs from fresh preprocess"
                            );
                        }
                    }

                    // Multi-image RGB + RGBA batch matches preprocess write_as on wire.
                    let batch_ref = processor
                        .preprocess(&[&poison_full[0].1, &poison_full[2].1])
                        .expect("batch ref")
                        .encoder_input
                        .write_as(EncoderDtype::BFloat16);
                    let batch_wire = processor
                        .preprocess_wire(
                            &[&poison_full[0].1, &poison_full[2].1],
                            EncoderDtype::BFloat16,
                        )
                        .unwrap()
                        .unwrap()
                        .encoder_input
                        .into_bytes_as(EncoderDtype::BFloat16)
                        .unwrap();
                    assert_eq!(
                        batch_wire, batch_ref,
                        "mixed RGB+RGBA batch bf16 wire differs from preprocess write_as"
                    );

                    // Validation refusal must leave a poisoned pooled buffer untouched.
                    let _ = POISONED.trim_if_quiet() + POISONED.trim_if_quiet();
                    let cap = SMALLEST;
                    let seed = vec![0xA5_u8; cap];
                    POISONED.recycle(seed);
                    let bad = DynamicImage::ImageRgb8(RgbImage::new(0, 40));
                    assert!(
                        processor
                            .preprocess_wire(&[&bad], EncoderDtype::BFloat16)
                            .unwrap()
                            .is_err(),
                        "zero-width image must fail validation"
                    );
                    assert_eq!(
                        POISONED.held(),
                        cap,
                        "validation refusal must leave pooled buffer untouched"
                    );
                    let _ = POISONED.trim_if_quiet() + POISONED.trim_if_quiet();
                    let _ = scratch::trim_shelf_if_quiet() + scratch::trim_shelf_if_quiet();
                });
            });
        })
        .join()
        .expect("poison thread must not panic");
    }

    #[test]
    fn inkling2_batch_propagates_reservation_refusal() {
        let img = pixels(40, 40, false);
        let mut probe = Vec::<u8>::new();
        let err = probe
            .try_reserve_exact(usize::MAX)
            .expect_err("usize::MAX reserve must fail");
        let res = Inkling2ImageProcessor::batch::<u8, 2>(
            &[&img],
            |_elements| Err(refused(err)),
            |raw, channel| {
                f32_to_bf16_bits(Inkling2ImageProcessor::normalized(raw, channel)).to_le_bytes()
            },
            |wire, total| {
                EncoderInput::wire(
                    wire,
                    EncoderDtype::BFloat16,
                    vec![total, 2, 40, 40, 3],
                    PixelNorm {
                        scale: 1.0,
                        offset: MEAN.map(|m| m * 255.0),
                        divisor: STD.map(|s| s * 255.0),
                        channel_block: 1,
                    },
                )
                .map_err(TransformError::ShapeError)
            },
        );
        assert!(
            matches!(res, Err(TransformError::ReserveRefused(ref msg)) if msg.contains("Inkling2 patch allocation failed")),
            "batch must propagate ReserveRefused error"
        );
    }
}
