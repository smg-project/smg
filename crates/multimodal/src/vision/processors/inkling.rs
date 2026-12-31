use std::alloc::Layout;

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
pub(crate) const DEFAULT_RESCALE_IMAGE_MAX_UPSCALED_LONG_EDGE: u32 = 2048;
const PAD_RAW_VALUE: f32 = -1.0 / 255.0;

/// Each patch is `temporal(2)*patch*patch*3` f32, so this bounds the up-front tensor reservation
/// against huge decoded images; override via the `in_patch_limit` config key.
pub(crate) const DEFAULT_INKLING_MAX_PATCHES: usize = 32_768;

/// Small RGB8 frames stay on `to_rgb8()` because copying a cache-resident frame avoids the
/// cold-buffer borrow overhead on the request path.
const BORROW_RGB_MIN_BYTES: usize = 256 << 10;

#[derive(Debug, Clone)]
pub struct InklingImageProcessor {
    patch_size: usize,
    temporal_patch_size: usize,
    rescale_image_frac: Option<f64>,
    rescale_image_max_upscaled_long_edge: Option<u32>,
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
            // Count patches at the authored image dimensions. Resizing remains
            // an explicit preprocessor override.
            rescale_image_frac: None,
            rescale_image_max_upscaled_long_edge: Some(
                DEFAULT_RESCALE_IMAGE_MAX_UPSCALED_LONG_EDGE,
            ),
            max_patches: Some(DEFAULT_INKLING_MAX_PATCHES),
            mean: INKLING_IMAGE_MEAN,
            std: INKLING_IMAGE_STD,
        }
    }

    /// The processor of `config` over the defaults; an error when the processor cannot serve the
    /// config's geometry or rescale.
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
            // A whole number cap, also one written as an integral float (`1024.0`) as the reference
            // processor takes it; any other value sets no cap, and `0.0` is not read as the `0`
            // that `validate` refuses.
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
        let npw = (width / self.patch_size).saturating_add(1);
        let num_patches = nph.saturating_mul(npw);
        (nph, npw, num_patches)
    }

    fn checked_patch_features(&self) -> Option<usize> {
        self.temporal_patch_size
            .checked_mul(self.patch_size)?
            .checked_mul(self.patch_size)?
            .checked_mul(3)
    }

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

    /// Uses the arithmetic of `PixelNorm::table_f32`, so a byte and the padding map to the
    /// reference processor's floats, and so to its float in every narrower width.
    fn normalized(&self) -> impl Fn(f32, usize) -> f32 {
        let norm = self.pixel_norm();
        move |raw, channel| (raw - norm.offset[channel]) / norm.divisor[channel]
    }

    fn can_borrow_rgb8<'a>(&self, image: &'a DynamicImage) -> Option<(usize, usize, &'a [u8])> {
        let DynamicImage::ImageRgb8(rgb) = image else {
            return None;
        };
        let (width, height) = (rgb.width(), rgb.height());
        if self.scaled_image_dimensions(width, height) != (width, height) {
            return None;
        }
        let (w, h) = (width as usize, height as usize);
        let bytes = w.checked_mul(h)?.checked_mul(3)?;
        if bytes < BORROW_RGB_MIN_BYTES {
            return None;
        }
        rgb.as_raw().get(..bytes).map(|raw| (w, h, raw))
    }

    fn append_image_patches<E: Copy, C: AppendCells<E>>(
        &self,
        image: &DynamicImage,
        cells: &C,
        output: &mut Vec<E>,
    ) {
        if let Some((width, height, raw)) = self.can_borrow_rgb8(image) {
            #[cfg(test)]
            tests::RGB_BORROW_CALLS.with(|c| c.set(c.get() + 1));
            self.append_rgb_patches(width, height, raw, cells, output);
            return;
        }
        let rgb = self.prepare_rgb_image(image);
        self.append_rgb_patches(
            rgb.width() as usize,
            rgb.height() as usize,
            rgb.as_raw(),
            cells,
            output,
        );
    }

    fn append_rgb_patches<E: Copy, C: AppendCells<E>>(
        &self,
        width: usize,
        height: usize,
        raw: &[u8],
        cells: &C,
        output: &mut Vec<E>,
    ) {
        let (_, npw, _) = self.patch_grid(width, height);
        let (pixels, _) = raw.as_chunks::<3>();
        let pad_row = cells.padding(self.patch_size);
        let pixel_len = 3 * C::CHANNEL;

        for patch_idx in 0..height.div_ceil(self.patch_size) * npw {
            let patch_y = patch_idx / npw;
            let patch_x = patch_idx - patch_y * npw;
            let y_base = patch_y * self.patch_size;
            let x_base = patch_x * self.patch_size;
            let patch_start = output.len();

            let columns = x_base.min(width)..(x_base + self.patch_size).min(width);
            for iy in y_base..y_base + self.patch_size {
                let on_image: &[[u8; 3]] = if iy < height {
                    &pixels[iy * width..][columns.clone()]
                } else {
                    &[]
                };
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

    fn write_image_patches<E: Copy, C: PatchCells<E>>(
        &self,
        image: &DynamicImage,
        cells: &C,
        output: &mut [E],
    ) {
        let owned;
        let (width, height, raw) = if let Some((w, h, raw)) = self.can_borrow_rgb8(image) {
            #[cfg(test)]
            tests::RGB_BORROW_CALLS.with(|c| c.set(c.get() + 1));
            (w, h, raw)
        } else {
            owned = self.prepare_rgb_image(image);
            (
                owned.width() as usize,
                owned.height() as usize,
                owned.as_raw().as_slice(),
            )
        };
        let (_, npw, _) = self.patch_grid(width, height);
        write_rgb_patches(
            PatchLayout {
                width,
                height,
                npw,
                patch_size: self.patch_size,
                temporal_patch_size: self.temporal_patch_size,
            },
            raw,
            cells,
            output,
        );
    }

    fn plan_batch<E, C: CellFormat<E>>(
        &self,
        images: &[&DynamicImage],
    ) -> Result<BatchPlan, TransformError> {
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
            total_patches = total_patches.saturating_add(num_patches);
        }

        // Enforce the patch budget before reserving: a small crafted image can decode to huge
        // dimensions.
        self.ensure_patch_budget(total_patches)?;
        let patch_elems = self
            .checked_patch_features()
            .and_then(|features| features.checked_mul(C::CHANNEL))
            .ok_or_else(|| {
                TransformError::ReserveRefused(format!(
                    "Inkling: patch_size ({}) and temporal_patch_size ({}) overflow patch size",
                    self.patch_size, self.temporal_patch_size
                ))
            })?;
        let total_elems = total_patches.checked_mul(patch_elems).ok_or_else(|| {
            TransformError::ReserveRefused(format!(
                "Inkling: {total_patches} patches of {patch_elems} elements overflow output size"
            ))
        })?;
        if Layout::array::<E>(total_elems).is_err() {
            return Err(TransformError::ReserveRefused(format!(
                "Inkling: {total_elems} output elements exceed allocation limit"
            )));
        }
        Ok(BatchPlan {
            feature_token_counts,
            tokens_per_item,
            item_sizes,
            total_patches,
            patch_elems,
            total_elems,
        })
    }

    fn append_batch<E: Copy, C: AppendCells<E>>(
        &self,
        images: &[&DynamicImage],
        take: impl FnOnce(usize) -> Result<Vec<E>, TransformError>,
        cells: C,
        finish: impl FnOnce(Vec<E>, usize) -> Result<EncoderInput, TransformError>,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        let plan = self.plan_batch::<E, C>(images)?;
        let mut patches = take(plan.total_elems)?;
        for image in images {
            self.append_image_patches(image, &cells, &mut patches);
        }
        let encoder_input = finish(patches, plan.total_patches)?;
        Ok(plan.into_inputs(encoder_input))
    }

    fn batch<E: Copy, C: PatchCells<E>>(
        &self,
        images: &[&DynamicImage],
        take: impl FnOnce(usize) -> Result<Vec<E>, TransformError>,
        cells: C,
        finish: impl FnOnce(Vec<E>, usize) -> Result<EncoderInput, TransformError>,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        let plan = self.plan_batch::<E, C>(images)?;
        let mut patches = take(plan.total_elems)?;
        assert_eq!(patches.len(), plan.total_elems, "taken wire buffer length");
        let mut rest = patches.as_mut_slice();
        for (image, &num_patches) in images.iter().zip(&plan.feature_token_counts) {
            let (image_out, tail) = rest.split_at_mut(num_patches * plan.patch_elems);
            rest = tail;
            self.write_image_patches(image, &cells, image_out);
        }
        let encoder_input = finish(patches, plan.total_patches)?;
        Ok(plan.into_inputs(encoder_input))
    }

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

struct BatchPlan {
    feature_token_counts: Vec<usize>,
    tokens_per_item: Vec<i64>,
    item_sizes: Vec<(u32, u32)>,
    total_patches: usize,
    patch_elems: usize,
    total_elems: usize,
}

impl BatchPlan {
    fn into_inputs(self, encoder_input: EncoderInput) -> PreprocessedEncoderInputs {
        PreprocessedEncoderInputs::new(encoder_input, self.feature_token_counts, self.item_sizes)
            .with_extra(
                "tokens_per_item",
                ModelSpecificValue::int_1d(self.tokens_per_item),
            )
    }
}

#[derive(Clone, Copy)]
struct PatchLayout {
    width: usize,
    height: usize,
    npw: usize,
    patch_size: usize,
    temporal_patch_size: usize,
}

/// Write HWC `[patch, temporal, patch_size, patch_size, 3]` patches directly into `output`,
/// walking each patch band row-major so source RGB rows are read sequentially once.
fn write_rgb_patches<E: Copy, C: PatchCells<E>>(
    layout: PatchLayout,
    raw: &[u8],
    cells: &C,
    output: &mut [E],
) {
    assert!(
        layout.patch_size > 0 && layout.temporal_patch_size > 0,
        "patch_size and temporal_patch_size must be positive"
    );
    let nph = layout.height.div_ceil(layout.patch_size);
    let pixel_len = 3 * C::CHANNEL;
    let expected_raw = layout
        .width
        .checked_mul(layout.height)
        .and_then(|px| px.checked_mul(3));
    let expected_out = layout
        .patch_size
        .checked_mul(pixel_len)
        .and_then(|r| layout.patch_size.checked_mul(r))
        .and_then(|sl| layout.temporal_patch_size.checked_mul(sl))
        .and_then(|pl| nph.checked_mul(layout.npw).and_then(|n| n.checked_mul(pl)));
    assert!(
        expected_raw.is_some_and(|n| raw.len() >= n),
        "RGB input shorter than layout"
    );
    assert_eq!(
        Some(output.len()),
        expected_out,
        "patch output length mismatch"
    );
    if nph == 0 || layout.npw == 0 {
        return;
    }
    let raw_len = expected_raw.unwrap_or(0);
    let row_elem_len = layout.patch_size * pixel_len;
    let slot_len = layout.patch_size * row_elem_len;
    let patch_len = layout.temporal_patch_size * slot_len;
    let band_len = layout.npw * patch_len;
    let full_cols = (layout.width / layout.patch_size).min(layout.npw);
    let rem_px = layout
        .width
        .saturating_sub(full_cols * layout.patch_size)
        .min(layout.patch_size);
    let (pixels, _) = raw[..raw_len].as_chunks::<3>();
    let pad_row = cells.padding(layout.patch_size);
    let full_bytes = full_cols * patch_len;
    for (patch_y, band_out) in output.chunks_exact_mut(band_len).enumerate() {
        let y_base = patch_y * layout.patch_size;
        if C::PAIRED_SLOTS && layout.temporal_patch_size == 2 {
            for dy in 0..layout.patch_size {
                let r_off = dy * row_elem_len;
                let r_end = r_off + row_elem_len;
                assert!(r_end <= slot_len, "row slice within patch slot");
                let iy = y_base + dy;
                if iy < layout.height {
                    let src_row = &pixels[iy * layout.width..(iy + 1) * layout.width];
                    let (full_out, tail_out) = band_out.split_at_mut(full_bytes);
                    for (patch_out, src_chunk) in full_out
                        .chunks_exact_mut(patch_len)
                        .zip(src_row.chunks_exact(layout.patch_size))
                    {
                        let (slot0, slot1) = patch_out.split_at_mut(slot_len);
                        cells.write_pixels_twin(
                            src_chunk,
                            &mut slot0[r_off..r_end],
                            &mut slot1[r_off..r_end],
                        );
                    }
                    let mut tail = tail_out.chunks_exact_mut(patch_len);
                    if rem_px > 0 {
                        if let Some(patch_out) = tail.next() {
                            let (slot0, slot1) = patch_out.split_at_mut(slot_len);
                            let d0 = &mut slot0[r_off..r_end];
                            let d1 = &mut slot1[r_off..r_end];
                            let x_base = full_cols * layout.patch_size;
                            let px_len = rem_px * pixel_len;
                            cells.write_pixels_twin(
                                &src_row[x_base..x_base + rem_px],
                                &mut d0[..px_len],
                                &mut d1[..px_len],
                            );
                            let pad = &pad_row[..row_elem_len - px_len];
                            d0[px_len..].copy_from_slice(pad);
                            d1[px_len..].copy_from_slice(pad);
                        }
                    }
                    for patch_out in tail {
                        let (slot0, slot1) = patch_out.split_at_mut(slot_len);
                        slot0[r_off..r_end].copy_from_slice(&pad_row);
                        slot1[r_off..r_end].copy_from_slice(&pad_row);
                    }
                } else {
                    for patch_out in band_out.chunks_exact_mut(patch_len) {
                        let (slot0, slot1) = patch_out.split_at_mut(slot_len);
                        slot0[r_off..r_end].copy_from_slice(&pad_row);
                        slot1[r_off..r_end].copy_from_slice(&pad_row);
                    }
                }
            }
        } else {
            for dy in 0..layout.patch_size {
                let r_off = dy * row_elem_len;
                let r_end = r_off + row_elem_len;
                assert!(r_end <= slot_len, "row slice within patch slot");
                let iy = y_base + dy;
                if iy < layout.height {
                    let src_row = &pixels[iy * layout.width..(iy + 1) * layout.width];
                    let (full_out, tail_out) = band_out.split_at_mut(full_bytes);
                    for (patch_out, src_chunk) in full_out
                        .chunks_exact_mut(patch_len)
                        .zip(src_row.chunks_exact(layout.patch_size))
                    {
                        cells.write_pixels(src_chunk, &mut patch_out[r_off..r_end]);
                    }
                    let mut tail = tail_out.chunks_exact_mut(patch_len);
                    if rem_px > 0 {
                        if let Some(patch_out) = tail.next() {
                            let d0 = &mut patch_out[r_off..r_end];
                            let x_base = full_cols * layout.patch_size;
                            let px_len = rem_px * pixel_len;
                            cells
                                .write_pixels(&src_row[x_base..x_base + rem_px], &mut d0[..px_len]);
                            d0[px_len..].copy_from_slice(&pad_row[..row_elem_len - px_len]);
                        }
                    }
                    for patch_out in tail {
                        patch_out[r_off..r_end].copy_from_slice(&pad_row);
                    }
                } else {
                    for patch_out in band_out.chunks_exact_mut(patch_len) {
                        patch_out[r_off..r_end].copy_from_slice(&pad_row);
                    }
                }
            }
            if layout.temporal_patch_size > 1 {
                for patch_out in band_out.chunks_exact_mut(patch_len) {
                    let (slot0, rest) = patch_out.split_at_mut(slot_len);
                    for slot in rest.chunks_exact_mut(slot_len) {
                        slot.copy_from_slice(slot0);
                    }
                }
            }
        }
    }
}

#[inline(always)]
fn pack_u16_quad([p0, p1, p2, p3]: [[u8; 3]; 4], [t0, t1, t2]: &[[u16; 256]; 3]) -> [u8; 24] {
    let w0 = u64::from(t0[usize::from(p0[0])])
        | (u64::from(t1[usize::from(p0[1])]) << 16)
        | (u64::from(t2[usize::from(p0[2])]) << 32)
        | (u64::from(t0[usize::from(p1[0])]) << 48);
    let w1 = u64::from(t1[usize::from(p1[1])])
        | (u64::from(t2[usize::from(p1[2])]) << 16)
        | (u64::from(t0[usize::from(p2[0])]) << 32)
        | (u64::from(t1[usize::from(p2[1])]) << 48);
    let w2 = u64::from(t2[usize::from(p2[2])])
        | (u64::from(t0[usize::from(p3[0])]) << 16)
        | (u64::from(t1[usize::from(p3[1])]) << 32)
        | (u64::from(t2[usize::from(p3[2])]) << 48);
    bytemuck::cast([w0.to_le_bytes(), w1.to_le_bytes(), w2.to_le_bytes()])
}

#[inline(always)]
fn pack_u16_pixel(p: [u8; 3], [t0, t1, t2]: &[[u16; 256]; 3]) -> [u8; 6] {
    bytemuck::cast([
        t0[usize::from(p[0])].to_le_bytes(),
        t1[usize::from(p[1])].to_le_bytes(),
        t2[usize::from(p[2])].to_le_bytes(),
    ])
}

trait CellFormat<E> {
    /// The elements one channel of a pixel takes.
    const CHANNEL: usize;

    fn padding(&self, count: usize) -> Vec<E>;
}

trait AppendCells<E>: CellFormat<E> {
    fn extend_pixels(&self, pixels: &[[u8; 3]], output: &mut Vec<E>);
}

/// Direct pixel writer: every element of `dst` must be written
/// (`dst.len() == pixels.len() * 3 * CHANNEL`).
trait PatchCells<E>: CellFormat<E> {
    /// Whether `temporal_patch_size == 2` writes both temporal slots in one pass over the source
    /// row; when `false`, slot 0 is written once and copied into further slots.
    const PAIRED_SLOTS: bool = false;

    fn write_pixels(&self, pixels: &[[u8; 3]], dst: &mut [E]);

    fn write_pixels_twin(&self, pixels: &[[u8; 3]], dst0: &mut [E], dst1: &mut [E])
    where
        E: Copy,
    {
        self.write_pixels(pixels, dst0);
        dst1.copy_from_slice(dst0);
    }
}

/// `PAD_RAW_VALUE` is in the [0,1] domain; the norm takes the raw byte.
const PAD_BYTE: f32 = PAD_RAW_VALUE * 255.0;

struct ChannelTables<E, const N: usize> {
    table: [[[E; N]; 256]; 3],
    pad: [[E; N]; 3],
}

impl<E: Copy, const N: usize> ChannelTables<E, N> {
    fn new(level: impl Fn(f32, usize) -> [E; N]) -> Self {
        Self {
            table: std::array::from_fn(|c| std::array::from_fn(|byte| level(byte as f32, c))),
            pad: std::array::from_fn(|c| level(PAD_BYTE, c)),
        }
    }
}

impl<E: Copy, const N: usize> CellFormat<E> for ChannelTables<E, N> {
    const CHANNEL: usize = N;

    fn padding(&self, count: usize) -> Vec<E> {
        vec![self.pad; count].into_flattened().into_flattened()
    }
}

impl<E: Copy, const N: usize> AppendCells<E> for ChannelTables<E, N> {
    fn extend_pixels(&self, pixels: &[[u8; 3]], output: &mut Vec<E>) {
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
}

impl<E: Copy, const N: usize> PatchCells<E> for ChannelTables<E, N> {
    fn write_pixels(&self, pixels: &[[u8; 3]], dst: &mut [E]) {
        debug_assert_eq!(dst.len(), pixels.len() * 3 * Self::CHANNEL);
        for (pixel, out) in pixels.iter().zip(dst.chunks_exact_mut(3 * N)) {
            let cell = [
                self.table[0][usize::from(pixel[0])],
                self.table[1][usize::from(pixel[1])],
                self.table[2][usize::from(pixel[2])],
            ];
            out.copy_from_slice(cell.as_flattened());
        }
    }
}

struct PackedWords {
    table: [[u16; 256]; 3],
    pad: [[u8; 2]; 3],
}

impl PackedWords {
    /// The low byte goes first on the wire.
    fn new(level: impl Fn(f32, usize) -> u16) -> Self {
        Self {
            table: std::array::from_fn(|c| std::array::from_fn(|byte| level(byte as f32, c))),
            pad: std::array::from_fn(|c| level(PAD_BYTE, c).to_le_bytes()),
        }
    }
}

impl CellFormat<u8> for PackedWords {
    const CHANNEL: usize = 2;

    fn padding(&self, count: usize) -> Vec<u8> {
        vec![self.pad; count].into_flattened().into_flattened()
    }
}

impl PatchCells<u8> for PackedWords {
    const PAIRED_SLOTS: bool = true;

    fn write_pixels(&self, pixels: &[[u8; 3]], dst: &mut [u8]) {
        debug_assert_eq!(dst.len(), pixels.len() * 3 * Self::CHANNEL);
        let (quads, rem) = pixels.as_chunks::<4>();
        let (o_quads, o_rem) = dst.as_chunks_mut::<24>();
        for (&quad, o) in quads.iter().zip(o_quads) {
            *o = pack_u16_quad(quad, &self.table);
        }
        let (o_px, _) = o_rem.as_chunks_mut::<6>();
        for (&px, o) in rem.iter().zip(o_px) {
            *o = pack_u16_pixel(px, &self.table);
        }
    }

    fn write_pixels_twin(&self, pixels: &[[u8; 3]], dst0: &mut [u8], dst1: &mut [u8]) {
        debug_assert_eq!(dst0.len(), pixels.len() * 3 * Self::CHANNEL);
        debug_assert_eq!(dst1.len(), pixels.len() * 3 * Self::CHANNEL);
        let (quads, rem) = pixels.as_chunks::<4>();
        let (o0_quads, o0_rem) = dst0.as_chunks_mut::<24>();
        let (o1_quads, o1_rem) = dst1.as_chunks_mut::<24>();
        for (&quad, (o0, o1)) in quads.iter().zip(o0_quads.iter_mut().zip(o1_quads)) {
            let bytes = pack_u16_quad(quad, &self.table);
            *o0 = bytes;
            *o1 = bytes;
        }
        let (o0_px, _) = o0_rem.as_chunks_mut::<6>();
        let (o1_px, _) = o1_rem.as_chunks_mut::<6>();
        for (&px, (o0, o1)) in rem.iter().zip(o0_px.iter_mut().zip(o1_px)) {
            let bytes = pack_u16_pixel(px, &self.table);
            *o0 = bytes;
            *o1 = bytes;
        }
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
        self.append_batch(
            images,
            |capacity| {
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

    fn preprocess_wire(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        let normalized = self.normalized();
        let norm = self.pixel_norm();
        let take = |elements: usize| {
            // Every byte of the pooled slice is overwritten by `write_rgb_patches`.
            buffer_pool::try_take(elements).map_err(|e| {
                TransformError::ReserveRefused(format!(
                    "Inkling: cannot reserve {elements} bytes for image patches: {e}"
                ))
            })
        };
        let finish = |wire: Vec<u8>, total_patches: usize| {
            EncoderInput::wire(wire, dtype, self.shape(total_patches), norm)
                .map_err(TransformError::ShapeError)
        };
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
        let images = [
            seeded(2 * size, size),
            seeded(size + 3, 2 * size),
            seeded(size, size + 5),
            seeded(2 * size - 1, size - 1),
            seeded(1, 1),
        ];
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
    fn calculate_num_tokens_uses_authored_dimensions_by_default() {
        let processor = InklingImageProcessor::new();
        assert_eq!(processor.calculate_num_tokens(640, 480).unwrap(), 204);
        assert_eq!(processor.calculate_num_tokens(1200, 600).unwrap(), 465);
        assert_eq!(processor.calculate_num_tokens(3000, 2000).unwrap(), 3800);
    }

    #[test]
    fn config_can_explicitly_enable_image_rescale() {
        let config = PreProcessorConfig::from_json(
            r#"{"patch_size":40,"rescale_image_frac":2.0,"rescale_image_max_upscaled_long_edge":2048}"#,
        )
        .unwrap();
        let processor = InklingImageProcessor::from_preprocessor_config(&config).unwrap();

        assert_eq!(processor.calculate_num_tokens(640, 480).unwrap(), 792);
    }

    fn doubled_under_cap(cap: &str) -> InklingImageProcessor {
        let json =
            format!(r#"{{"rescale_image_frac":2.0,"rescale_image_max_upscaled_long_edge":{cap}}}"#);
        let config = PreProcessorConfig::from_json(&json).unwrap();
        InklingImageProcessor::from_preprocessor_config(&config).unwrap()
    }

    #[test]
    fn a_cap_written_as_an_integral_float_caps_the_upscale_as_the_number() {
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
    fn preprocess_preserves_authored_size_by_default() {
        let config = PreProcessorConfig {
            patch_size: Some(PatchSize {
                height: Some(2),
                width: Some(2),
            }),
            temporal_patch_size: Some(2),
            ..PreProcessorConfig::default()
        };
        let processor = InklingImageProcessor::from_preprocessor_config(&config).unwrap();

        let result = processor.preprocess(&[&test_image()]).unwrap();

        assert_eq!(result.encoder_input.shape(), &[2, 2, 2, 2, 3]);
        assert_eq!(result.feature_token_counts, vec![2]);
        assert_eq!(result.item_sizes, vec![(2, 2)]);
        assert!(matches!(
            result.model_specific.get("tokens_per_item"),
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
        assert!(processor
            .preprocess_wire(&images, EncoderDtype::Uint8)
            .is_none());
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

    #[test]
    fn two_byte_wires_are_the_float_tensor_written_out_at_every_width() {
        let processor = processor_without_rescale();
        for width in 1..=2 * DEFAULT_PATCH_SIZE as u32 + 1 {
            let mut image = RgbImage::new(width, 3);
            for (x, y, pixel) in image.enumerate_pixels_mut() {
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

        let result = InklingImageProcessor::new().preprocess(&[image]).unwrap();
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
            let wire = InklingImageProcessor::new()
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
            ..InklingImageProcessor::new()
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
        let defaults = InklingImageProcessor::new();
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
        let halves = InklingImageProcessor {
            mean: [0.5; 3],
            std: [0.5; 3],
            ..InklingImageProcessor::new()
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

    thread_local! {
        pub(super) static RGB_BORROW_CALLS: std::cell::Cell<usize> =
            const { std::cell::Cell::new(0) };
    }

    #[test]
    fn borrow_rgb8_gates_threshold_rescale_formats_and_slack_tail() {
        let take_borrows = || RGB_BORROW_CALLS.with(|c| c.replace(0));
        let plain = InklingImageProcessor::new();

        let strip_proc = InklingImageProcessor {
            patch_size: 4,
            temporal_patch_size: 1,
            ..InklingImageProcessor::new()
        };
        for (w, want_borrow) in [(87_381_u32, 0_usize), (87_382, 1)] {
            let image = crate::test_support::lcg_rgb_image(w, 1, w);
            take_borrows();
            let floats = strip_proc.preprocess(&[&image]).unwrap();
            assert_eq!(take_borrows(), want_borrow, "{w}x1 preprocess");
            let want_bf16 = floats
                .encoder_input
                .into_bytes_as(EncoderDtype::BFloat16)
                .unwrap();
            let wire = strip_proc
                .preprocess_wire(&[&image], EncoderDtype::BFloat16)
                .unwrap()
                .unwrap();
            assert_eq!(take_borrows(), want_borrow, "{w}x1 bf16");
            let got_bf16 = wire
                .encoder_input
                .into_bytes_as(EncoderDtype::BFloat16)
                .unwrap();
            assert_eq!(got_bf16, want_bf16, "{w}x1 bf16");
        }

        for (w, h, want_borrow) in [(256_u32, 256_u32, 0_usize), (295, 296, 0), (296, 296, 1)] {
            let image = crate::test_support::lcg_rgb_image(w, h, w.wrapping_mul(31) ^ h);
            take_borrows();
            let floats = plain.preprocess(&[&image]).unwrap();
            assert_eq!(take_borrows(), want_borrow, "{w}x{h} preprocess");
            for dtype in [
                EncoderDtype::BFloat16,
                EncoderDtype::Float16,
                EncoderDtype::Float32,
            ] {
                let wire = plain.preprocess_wire(&[&image], dtype).unwrap().unwrap();
                assert_eq!(take_borrows(), want_borrow, "{w}x{h} {dtype}");
                assert_eq!(
                    wire.encoder_input.write_as(dtype),
                    floats.encoder_input.write_as(dtype),
                    "{w}x{h} {dtype}"
                );
            }
        }

        // Coprime non-square sizes above the gate compared bit-for-bit against the clone oracle.
        for (w, h, seed) in [(307_u32, 286_u32, 41_u32), (283, 310, 53)] {
            let rgb_img = crate::test_support::lcg_rgb_image(w, h, seed);
            let oracle_img = DynamicImage::ImageRgba8(rgb_img.to_rgba8());
            take_borrows();
            let borrowed_f32 = plain.preprocess(&[&rgb_img]).unwrap();
            assert_eq!(take_borrows(), 1, "{w}x{h} borrowed preprocess");
            let oracle_f32 = plain.preprocess(&[&oracle_img]).unwrap();
            assert_eq!(take_borrows(), 0, "{w}x{h} oracle preprocess");
            let borrowed_bits: Vec<u32> = borrowed_f32
                .encoder_input_flat()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let oracle_bits: Vec<u32> = oracle_f32
                .encoder_input_flat()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(borrowed_bits, oracle_bits, "{w}x{h} f32 tensor bits oracle");
            drop((borrowed_f32, oracle_f32, borrowed_bits, oracle_bits));
            for dtype in [
                EncoderDtype::BFloat16,
                EncoderDtype::Float16,
                EncoderDtype::Float32,
            ] {
                let borrowed_wire = plain.preprocess_wire(&[&rgb_img], dtype).unwrap().unwrap();
                assert_eq!(take_borrows(), 1, "{w}x{h} borrowed {dtype}");
                let oracle_wire = plain
                    .preprocess_wire(&[&oracle_img], dtype)
                    .unwrap()
                    .unwrap();
                assert_eq!(take_borrows(), 0, "{w}x{h} oracle {dtype}");
                assert_eq!(
                    borrowed_wire.encoder_input.write_as(dtype),
                    oracle_wire.encoder_input.write_as(dtype),
                    "{w}x{h} {dtype} oracle"
                );
            }
        }

        // Mixed 4-item batch: borrowed, below-gate, rescaled, and RGBA in two orders.
        let mixed_cfg = PreProcessorConfig::from_json(
            r#"{"rescale_image_frac": 2.0, "rescale_image_max_upscaled_long_edge": 307}"#,
        )
        .unwrap();
        let mixed_proc = InklingImageProcessor::from_preprocessor_config(&mixed_cfg).unwrap();
        let item_borrow = crate::test_support::lcg_rgb_image(307, 286, 61);
        let item_small = crate::test_support::lcg_rgb_image(307, 100, 67);
        let item_rescaled = crate::test_support::lcg_rgb_image(256, 256, 71);
        let item_rgba =
            DynamicImage::ImageRgba8(crate::test_support::lcg_rgb_image(307, 286, 73).to_rgba8());
        let singles: Vec<Vec<u8>> = [&item_borrow, &item_small, &item_rescaled, &item_rgba]
            .into_iter()
            .map(|img| {
                mixed_proc
                    .preprocess_wire(&[img], EncoderDtype::BFloat16)
                    .unwrap()
                    .unwrap()
                    .encoder_input
                    .write_as(EncoderDtype::BFloat16)
            })
            .collect();
        for (order_name, indices) in [("forward", [0, 1, 2, 3]), ("reverse", [3, 2, 1, 0])] {
            let items = [&item_borrow, &item_small, &item_rescaled, &item_rgba];
            let batch_imgs: Vec<&DynamicImage> = indices.iter().map(|&i| items[i]).collect();
            take_borrows();
            let batch_out = mixed_proc
                .preprocess_wire(&batch_imgs, EncoderDtype::BFloat16)
                .unwrap()
                .unwrap();
            assert_eq!(take_borrows(), 1, "mixed batch {order_name}");
            let mut expected = Vec::new();
            for &i in &indices {
                expected.extend_from_slice(&singles[i]);
            }
            assert_eq!(
                batch_out.encoder_input.write_as(EncoderDtype::BFloat16),
                expected,
                "mixed batch {order_name}"
            );
        }

        let cfg = PreProcessorConfig::from_json(r#"{"rescale_image_frac": 0.5}"#).unwrap();
        let rescaled = InklingImageProcessor::from_preprocessor_config(&cfg).unwrap();
        let large = crate::test_support::lcg_rgb_image(320, 320, 77);
        take_borrows();
        let res_floats = rescaled.preprocess(&[&large]).unwrap();
        assert_eq!(take_borrows(), 0, "rescaled preprocess");
        assert_eq!(res_floats.item_sizes, vec![(160, 160)]);
        let res_wire = rescaled
            .preprocess_wire(&[&large], EncoderDtype::BFloat16)
            .unwrap()
            .unwrap();
        assert_eq!(take_borrows(), 0, "rescaled wire");
        assert_eq!(
            res_wire.encoder_input.write_as(EncoderDtype::BFloat16),
            res_floats.encoder_input.write_as(EncoderDtype::BFloat16)
        );

        let rgba = DynamicImage::ImageRgba8(large.to_rgba8());
        let luma = DynamicImage::ImageLuma8(large.to_luma8());
        for (label, img) in [("rgba8", &rgba), ("luma8", &luma)] {
            take_borrows();
            let f = plain.preprocess(&[img]).unwrap();
            let w = plain
                .preprocess_wire(&[img], EncoderDtype::BFloat16)
                .unwrap()
                .unwrap();
            assert_eq!(take_borrows(), 0, "{label}");
            assert_eq!(
                w.encoder_input.write_as(EncoderDtype::BFloat16),
                f.encoder_input.write_as(EncoderDtype::BFloat16),
                "{label}"
            );
        }

        // Full-row-plus trailing slack compared against the clone oracle across repeated borrows.
        let exact = crate::test_support::lcg_rgb_image(296, 296, 99);
        let mut with_slack = exact.as_rgb8().unwrap().as_raw().clone();
        with_slack.extend(std::iter::repeat_n(0xA5_u8, 3 * 296 + 128));
        let slack_img = DynamicImage::ImageRgb8(RgbImage::from_raw(296, 296, with_slack).unwrap());
        let slack_oracle = DynamicImage::ImageRgba8(exact.to_rgba8());
        take_borrows();
        let want = plain
            .preprocess_wire(&[&slack_oracle], EncoderDtype::BFloat16)
            .unwrap()
            .unwrap()
            .encoder_input
            .write_as(EncoderDtype::BFloat16);
        assert_eq!(take_borrows(), 0, "slack oracle");
        for call in 0..2 {
            let got = plain
                .preprocess_wire(&[&slack_img], EncoderDtype::BFloat16)
                .unwrap()
                .unwrap()
                .encoder_input
                .write_as(EncoderDtype::BFloat16);
            assert_eq!(got, want, "slack borrow call {call}");
        }
        assert_eq!(take_borrows(), 2);
    }

    #[test]
    fn direct_temporal_slots_match_formula_across_dtypes_temporal_and_poisoned_pool() {
        use crate::buffer_pool::{self, BufferPool, SENTINEL};

        let ref_bytes = |proc: &InklingImageProcessor, img: &DynamicImage, dtype: EncoderDtype| {
            let rgb = img.to_rgb8();
            let (w, h) = (rgb.width() as usize, rgb.height() as usize);
            let (nph, npw, _) = proc.patch_grid(w, h);
            let (norm, px) = (proc.normalized(), rgb.as_raw().as_chunks::<3>().0);
            let mut out = Vec::new();
            for py in 0..nph {
                for px_i in 0..npw {
                    for _ in 0..proc.temporal_patch_size {
                        for dy in 0..proc.patch_size {
                            let y = py * proc.patch_size + dy;
                            for dx in 0..proc.patch_size {
                                let x = px_i * proc.patch_size + dx;
                                let raws = if y < h && x < w {
                                    px[y * w + x].map(f32::from)
                                } else {
                                    [PAD_BYTE; 3]
                                };
                                for (c, raw) in raws.into_iter().enumerate() {
                                    let v = norm(raw, c);
                                    match dtype {
                                        EncoderDtype::BFloat16 => {
                                            out.extend_from_slice(
                                                &f32_to_bf16_bits(v).to_le_bytes(),
                                            );
                                        }
                                        EncoderDtype::Float16 => {
                                            out.extend_from_slice(
                                                &f32_to_f16_bits(v).to_le_bytes(),
                                            );
                                        }
                                        EncoderDtype::Float32 => {
                                            out.extend_from_slice(&v.to_le_bytes());
                                        }
                                        EncoderDtype::Uint8 => {
                                            assert_ne!(dtype, EncoderDtype::Uint8);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            out
        };

        static POOL: BufferPool = BufferPool::new();
        buffer_pool::with_pool(&POOL, || {
            for (w, h, patch, temporal) in [
                (7_u32, 5_u32, 6_usize, 1_usize),
                (7, 5, 6, 2),
                (9, 11, 6, 3),
                (19, 13, 8, 2),
            ] {
                let proc = InklingImageProcessor {
                    patch_size: patch,
                    temporal_patch_size: temporal,
                    ..InklingImageProcessor::new()
                };
                let imgs = [
                    crate::test_support::lcg_rgb_image(w, h, (w * 13) ^ h),
                    crate::test_support::lcg_rgb_image(w, h, ((w * 13) ^ h) + 97),
                ];
                for dtype in [
                    EncoderDtype::BFloat16,
                    EncoderDtype::Float16,
                    EncoderDtype::Float32,
                ] {
                    for (step, img) in imgs.iter().enumerate() {
                        let want = ref_bytes(&proc, img, dtype);
                        let got = proc
                            .preprocess_wire(&[img], dtype)
                            .unwrap()
                            .unwrap()
                            .encoder_input
                            .into_bytes_as(dtype)
                            .unwrap();
                        assert_eq!(
                            got.len(),
                            want.len(),
                            "{w}x{h} p={patch} t={temporal} {dtype} {step}"
                        );
                        assert_eq!(got, want, "{w}x{h} p={patch} t={temporal} {dtype} {step}");
                    }
                }
            }

            // Pooled wire (320x296 has 320 % 40 == 0 so the trailing column is all padding):
            // live pointer equals seeded buffer, two distinct images overwrite every byte in
            // release builds across bf16/f32/temporal=3, plus `preprocess()`, restoring held cap.
            let _ = POOL.trim_if_quiet() + POOL.trim_if_quiet();
            let imgs = [
                crate::test_support::lcg_rgb_image(320, 296, 7),
                crate::test_support::lcg_rgb_image(320, 296, 71),
            ];
            for (temporal, dtype) in [
                (2_usize, EncoderDtype::BFloat16),
                (2, EncoderDtype::Float32),
                (3, EncoderDtype::BFloat16),
            ] {
                let proc = InklingImageProcessor {
                    temporal_patch_size: temporal,
                    ..InklingImageProcessor::new()
                };
                let len = proc.patch_grid(320, 296).2
                    * proc.checked_patch_features().unwrap()
                    * dtype.element_size();
                let cap = buffer_pool::allocation_capacity(len);
                let seeded = vec![SENTINEL; cap];
                let seeded_ptr = seeded.as_ptr();
                POOL.recycle(seeded);
                for (step, img) in imgs.iter().enumerate() {
                    let out = proc
                        .preprocess_wire(&[img], dtype)
                        .unwrap()
                        .unwrap()
                        .encoder_input
                        .into_wire_bytes_as(dtype)
                        .unwrap();
                    assert_eq!(
                        out.as_slice().len(),
                        len,
                        "t={temporal} {dtype} step {step}"
                    );
                    assert_eq!(
                        out.as_slice().as_ptr(),
                        seeded_ptr,
                        "t={temporal} {dtype} step {step} reuse"
                    );
                    assert_eq!(
                        out.as_slice(),
                        ref_bytes(&proc, img, dtype).as_slice(),
                        "t={temporal} {dtype} step {step}"
                    );
                    drop(out.into_payload());
                    assert_eq!(POOL.held(), cap, "t={temporal} {dtype} step {step} held");
                }
                let _ = POOL.trim_if_quiet() + POOL.trim_if_quiet();
            }
            let proc = InklingImageProcessor::new();
            let pre_bytes = proc
                .preprocess(&[&imgs[0]])
                .unwrap()
                .encoder_input
                .write_as(EncoderDtype::Float32);
            assert_eq!(
                pre_bytes,
                ref_bytes(&proc, &imgs[0], EncoderDtype::Float32),
                "preprocess f32"
            );

            let overflow_proc = InklingImageProcessor {
                patch_size: usize::MAX / 2,
                temporal_patch_size: 2,
                ..InklingImageProcessor::new()
            };
            let tiny = crate::test_support::lcg_rgb_image(1, 1, 1);
            let small_len = proc.patch_grid(160, 120).2
                * proc.checked_patch_features().unwrap()
                * EncoderDtype::BFloat16.element_size();
            let min_cap = buffer_pool::allocation_capacity(262_144);
            let small_cap = buffer_pool::allocation_capacity(small_len);
            let err_cap = min_cap + small_cap;
            let err_seeded = vec![SENTINEL; small_cap];
            let err_ptr = err_seeded.as_ptr();
            POOL.recycle(vec![SENTINEL; min_cap]);
            POOL.recycle(err_seeded);
            assert_eq!(POOL.held(), err_cap, "seeded before errors");

            let small_img = crate::test_support::lcg_rgb_image(160, 120, 31);
            let budget_proc = InklingImageProcessor {
                max_patches: Some(1),
                ..InklingImageProcessor::new()
            };
            assert!(matches!(
                budget_proc.preprocess_wire(&[&small_img], EncoderDtype::BFloat16),
                Some(Err(TransformError::ShapeError(ref msg)))
                    if msg.contains("15 patches exceed the limit of 1")
            ));
            assert_eq!(POOL.held(), err_cap, "held after patch budget error");
            // Impossible output sizes return ReserveRefused on wire and preprocess().
            assert!(matches!(
                overflow_proc.preprocess_wire(&[&tiny], EncoderDtype::BFloat16),
                Some(Err(TransformError::ReserveRefused(ref msg)))
                    if msg.contains("overflow patch size")
            ));
            assert_eq!(POOL.held(), err_cap, "held after overflow error");
            assert!(matches!(
                overflow_proc.preprocess(&[&tiny]),
                Err(TransformError::ReserveRefused(ref msg))
                    if msg.contains("overflow patch size")
            ));
            let with_patch = |patch: u32, temporal_patch_size: Option<usize>| {
                InklingImageProcessor::from_preprocessor_config(&PreProcessorConfig {
                    patch_size: Some(PatchSize {
                        height: Some(patch),
                        width: Some(patch),
                    }),
                    temporal_patch_size,
                    ..PreProcessorConfig::default()
                })
                .expect("validate() accepts any positive patch geometry")
            };
            for bad_patch in [u32::MAX, 1_u32 << 31] {
                let p = with_patch(bad_patch, None);
                for dtype in [
                    EncoderDtype::BFloat16,
                    EncoderDtype::Float16,
                    EncoderDtype::Float32,
                ] {
                    assert!(matches!(
                        p.preprocess_wire(&[&tiny], dtype),
                        Some(Err(TransformError::ReserveRefused(ref msg)))
                            if msg.contains("overflow patch size")
                    ));
                }
                assert!(matches!(
                    p.preprocess(&[&tiny]),
                    Err(TransformError::ReserveRefused(ref msg))
                        if msg.contains("overflow patch size")
                ));
                assert_eq!(POOL.held(), err_cap, "held after patch={bad_patch}");
            }

            const F32_B: u64 = size_of::<f32>() as u64;
            const F32_A: u64 = (align_of::<f32>() - 1) as u64;
            const fn max_alloc_patch(m: u64) -> u64 {
                ((m - F32_A) / (DEFAULT_TEMPORAL_PATCH_SIZE as u64 * 3 * F32_B)).isqrt()
            }
            const fn max_temporal(m: u64) -> u64 {
                (m - F32_A) / (2 * 3 * F32_B)
            }
            const fn max_pre_patch(m: u64) -> u64 {
                (m / (DEFAULT_TEMPORAL_PATCH_SIZE as u64 * 3)).isqrt()
            }
            const MAX_ALLOC_PATCH: u32 = max_alloc_patch(isize::MAX as u64) as u32;
            const OVER_ALLOC_PATCH: u32 = MAX_ALLOC_PATCH + 1;
            const MAX_TEMPORAL: usize = max_temporal(isize::MAX as u64) as usize;
            const MAX_PRE_PATCH: u32 = max_pre_patch(usize::MAX as u64) as u32;
            // The 32-bit arithmetic of the un-gated asserts below, checked on every target.
            const _: () = {
                let (lim, p) = (i32::MAX as u64 - F32_A, max_alloc_patch(i32::MAX as u64));
                let over = 2 * (p + 1) * (p + 1) * 3 * F32_B;
                assert!(2 * p * p * 3 * F32_B <= lim && over > lim && over <= u32::MAX as u64);
                assert!(2 * (p + 1) * (p + 1) * 3 * 2 <= i32::MAX as u64);
                let t = max_temporal(i32::MAX as u64);
                let tover = 2 * (t + 1) * 3 * F32_B;
                assert!(2 * t * 3 * F32_B <= lim && tover > lim && tover <= u32::MAX as u64);
                let pre = max_pre_patch(u32::MAX as u64);
                assert!(2 * pre * pre * 3 <= u32::MAX as u64);
                assert!(4 * pre * pre * 3 > u32::MAX as u64);
                assert!(2 * (pre + 1) * (pre + 1) * 3 > u32::MAX as u64);
            };

            let alloc_bound_proc = with_patch(MAX_ALLOC_PATCH, None);
            let max_alloc_features = DEFAULT_TEMPORAL_PATCH_SIZE
                * (MAX_ALLOC_PATCH as usize)
                * (MAX_ALLOC_PATCH as usize)
                * 3;
            assert_eq!(
                alloc_bound_proc
                    .plan_batch::<u8, ChannelTables<u8, 4>>(&[&tiny])
                    .unwrap()
                    .total_elems,
                max_alloc_features * size_of::<f32>()
            );
            assert_eq!(
                alloc_bound_proc
                    .plan_batch::<f32, ChannelTables<f32, 1>>(&[&tiny])
                    .unwrap()
                    .total_elems,
                max_alloc_features
            );
            #[cfg(target_pointer_width = "64")]
            {
                assert!(matches!(
                    alloc_bound_proc.preprocess_wire(&[&tiny], EncoderDtype::Float32),
                    Some(Err(TransformError::ReserveRefused(ref msg)))
                        if msg.contains("cannot reserve")
                ));
                assert!(matches!(
                    alloc_bound_proc.preprocess(&[&tiny]),
                    Err(TransformError::ReserveRefused(ref msg)) if msg.contains("cannot reserve")
                ));
            }
            assert!(matches!(
                alloc_bound_proc.preprocess_wire(&[&tiny, &tiny, &tiny], EncoderDtype::Float32),
                Some(Err(TransformError::ReserveRefused(ref msg)))
                    if msg.contains("overflow output size")
            ));

            let alloc_over_proc = with_patch(OVER_ALLOC_PATCH, None);
            assert_eq!(
                alloc_over_proc
                    .plan_batch::<u8, PackedWords>(&[&tiny])
                    .unwrap()
                    .total_elems,
                DEFAULT_TEMPORAL_PATCH_SIZE
                    * (OVER_ALLOC_PATCH as usize)
                    * (OVER_ALLOC_PATCH as usize)
                    * 3
                    * 2
            );
            #[cfg(target_pointer_width = "64")]
            for dtype in [EncoderDtype::BFloat16, EncoderDtype::Float16] {
                assert!(matches!(
                    alloc_over_proc.preprocess_wire(&[&tiny], dtype),
                    Some(Err(TransformError::ReserveRefused(ref msg)))
                        if msg.contains("cannot reserve")
                ));
            }
            assert!(matches!(
                alloc_over_proc.preprocess_wire(&[&tiny], EncoderDtype::Float32),
                Some(Err(TransformError::ReserveRefused(ref msg)))
                    if msg.contains("exceed allocation limit")
            ));
            assert!(matches!(
                alloc_over_proc.preprocess(&[&tiny]),
                Err(TransformError::ReserveRefused(ref msg))
                    if msg.contains("exceed allocation limit")
            ));

            // `patch_size = 1` on a 1x1 image has `1 % 1 == 0` -> 2 patches (extra column).
            let temporal_bound_proc = with_patch(1, Some(MAX_TEMPORAL));
            assert_eq!(
                temporal_bound_proc
                    .plan_batch::<f32, ChannelTables<f32, 1>>(&[&tiny])
                    .unwrap()
                    .total_elems,
                2 * MAX_TEMPORAL * 3
            );
            #[cfg(target_pointer_width = "64")]
            assert!(matches!(
                temporal_bound_proc.preprocess(&[&tiny]),
                Err(TransformError::ReserveRefused(ref msg)) if msg.contains("cannot reserve")
            ));
            let temporal_over_proc = with_patch(1, Some(MAX_TEMPORAL + 1));
            assert!(matches!(
                temporal_over_proc.preprocess(&[&tiny]),
                Err(TransformError::ReserveRefused(ref msg))
                    if msg.contains("exceed allocation limit")
            ));
            let pre_agg_proc = with_patch(MAX_PRE_PATCH, None);
            assert!(matches!(
                pre_agg_proc.preprocess(&[&tiny, &tiny]),
                Err(TransformError::ReserveRefused(ref msg))
                    if msg.contains("overflow output size")
            ));
            let huge_grid_proc = InklingImageProcessor {
                patch_size: 1,
                temporal_patch_size: 1,
                rescale_image_frac: Some(1e12),
                rescale_image_max_upscaled_long_edge: None,
                max_patches: None,
                ..InklingImageProcessor::new()
            };
            assert!(matches!(
                huge_grid_proc.preprocess_wire(&[&tiny, &tiny], EncoderDtype::BFloat16),
                Some(Err(TransformError::ReserveRefused(ref msg)))
                    if msg.contains("overflow output size")
            ));
            assert!(matches!(
                huge_grid_proc.preprocess(&[&tiny, &tiny]),
                Err(TransformError::ReserveRefused(ref msg))
                    if msg.contains("overflow output size")
            ));
            let capped_huge_proc = InklingImageProcessor {
                max_patches: Some(100),
                ..huge_grid_proc.clone()
            };
            for dtype in [
                EncoderDtype::BFloat16,
                EncoderDtype::Float16,
                EncoderDtype::Float32,
            ] {
                assert!(matches!(
                    capped_huge_proc.preprocess_wire(&[&tiny, &tiny], dtype),
                    Some(Err(TransformError::ShapeError(ref msg)))
                        if msg.contains("patches exceed the limit of 100")
                ));
            }
            assert!(matches!(
                capped_huge_proc.preprocess(&[&tiny, &tiny]),
                Err(TransformError::ShapeError(ref msg))
                    if msg.contains("patches exceed the limit of 100")
            ));
            assert_eq!(POOL.held(), err_cap, "held after capped huge grid");
            assert!(matches!(
                overflow_proc.preprocess_wire(&[], EncoderDtype::BFloat16),
                Some(Err(TransformError::EmptyBatch))
            ));
            let zero_img = DynamicImage::ImageRgb8(RgbImage::new(0, 0));
            assert!(matches!(
                overflow_proc.preprocess_wire(&[&zero_img], EncoderDtype::BFloat16),
                Some(Err(TransformError::ReserveRefused(ref msg)))
                    if msg.contains("overflow patch size")
            ));
            assert_eq!(POOL.held(), err_cap, "held after boundary checks");

            let batch_budget_proc = InklingImageProcessor {
                max_patches: Some(15),
                ..InklingImageProcessor::new()
            };
            assert!(matches!(
                batch_budget_proc.preprocess_wire(&[&small_img, &tiny], EncoderDtype::BFloat16),
                Some(Err(TransformError::ShapeError(ref msg)))
                    if msg.contains("16 patches exceed the limit of 15")
            ));
            assert_eq!(POOL.held(), err_cap, "held after failing batch");
            assert!(matches!(
                proc.preprocess_wire(&[], EncoderDtype::BFloat16),
                Some(Err(TransformError::EmptyBatch))
            ));
            assert_eq!(POOL.held(), err_cap, "held after empty batch");

            let after_err = proc
                .preprocess_wire(&[&small_img], EncoderDtype::BFloat16)
                .unwrap()
                .unwrap()
                .encoder_input
                .into_wire_bytes_as(EncoderDtype::BFloat16)
                .unwrap();
            assert_eq!(
                after_err.as_slice().as_ptr(),
                err_ptr,
                "reused after errors"
            );
            assert_eq!(
                after_err.as_slice(),
                ref_bytes(&proc, &small_img, EncoderDtype::BFloat16).as_slice(),
                "no stale bytes after errors"
            );
            drop(after_err.into_payload());
            assert_eq!(POOL.held(), err_cap, "held after follow-up recycle");
            let at_limit = batch_budget_proc
                .preprocess_wire(&[&small_img], EncoderDtype::BFloat16)
                .unwrap()
                .expect("15 patches must pass a limit of 15")
                .encoder_input
                .into_wire_bytes_as(EncoderDtype::BFloat16)
                .unwrap();
            drop(at_limit.into_payload());
            assert_eq!(POOL.held(), err_cap, "held after at-limit pass");
        });
    }

    #[test]
    fn row_major_write_matches_patch_major_across_odd_sizes_and_slots() {
        let make_img = |w: u32, h: u32| -> DynamicImage {
            DynamicImage::ImageRgb8(RgbImage::from_fn(w, h, |x, y| {
                Rgb([
                    ((x.wrapping_mul(37) ^ y.wrapping_mul(17)) & 0xff) as u8,
                    ((x.wrapping_mul(13).wrapping_add(y.wrapping_mul(29))) & 0xff) as u8,
                    ((x.wrapping_mul(53)
                        .wrapping_add(y.wrapping_mul(7))
                        .wrapping_add(3))
                        & 0xff) as u8,
                ])
            }))
        };
        let sizes = [
            (1, 1),
            (13, 1),
            (14, 1),
            (15, 1),
            (45, 1),
            (14, 14),
            (17, 19),
            (33, 15),
            (29, 29),
        ];
        for patch_size in [14usize, 16, 20] {
            for temporal_patch_size in [1usize, 2, 3] {
                let proc = InklingImageProcessor {
                    patch_size,
                    temporal_patch_size,
                    ..InklingImageProcessor::new()
                };
                for &(w, h) in &sizes {
                    let img = make_img(w, h);
                    let ref_input = proc.preprocess(&[&img]).unwrap().encoder_input;
                    for dtype in [
                        EncoderDtype::BFloat16,
                        EncoderDtype::Float16,
                        EncoderDtype::Float32,
                    ] {
                        let expected = ref_input.write_as(dtype);
                        let wire = proc
                            .preprocess_wire(&[&img], dtype)
                            .expect("float dtype returns Some")
                            .expect("wire preprocess succeeds")
                            .encoder_input
                            .into_wire_bytes_as(dtype)
                            .unwrap();
                        assert_eq!(
                            wire.as_slice(),
                            expected.as_slice(),
                            "mismatch on {w}x{h} patch={patch_size} temporal={temporal_patch_size} dtype={dtype}"
                        );
                    }
                }
            }
        }
        // Zero-height image with large temporal_patch_size must match preprocess without overflow.
        let huge_t = (isize::MAX as usize) / 24;
        let zero_h_proc = InklingImageProcessor {
            patch_size: 1,
            temporal_patch_size: huge_t,
            ..InklingImageProcessor::new()
        };
        let zero_h_img = DynamicImage::ImageRgb8(RgbImage::new(4, 0));
        let zero_h_ref = zero_h_proc
            .preprocess(&[&zero_h_img])
            .unwrap()
            .encoder_input;
        assert_eq!(zero_h_ref.shape(), &[0, huge_t, 1, 1, 3]);
        for dtype in [
            EncoderDtype::Float32,
            EncoderDtype::BFloat16,
            EncoderDtype::Float16,
        ] {
            let wire_res = zero_h_proc
                .preprocess_wire(&[&zero_h_img], dtype)
                .expect("float dtype returns Some")
                .expect("zero-height wire preprocess matches preprocess");
            assert_eq!(wire_res.encoder_input.shape(), zero_h_ref.shape());
            assert_eq!(
                wire_res
                    .encoder_input
                    .into_wire_bytes_as(dtype)
                    .unwrap()
                    .as_slice(),
                zero_h_ref.write_as(dtype).as_slice()
            );
        }

        // Direct poisoned-slice checks: two trailing all-pad columns (npw=4) and truncated npw<w/p.
        let norm = InklingImageProcessor::new().normalized();
        let bf16_cells = PackedWords::new(|v, c| f32_to_bf16_bits(norm(v, c)));
        let f32_cells = ChannelTables::new(|v, c| norm(v, c).to_le_bytes());

        fn assert_direct<C: PatchCells<u8>>(
            layout: PatchLayout,
            raw: &[u8],
            cells: &C,
            ref_bytes: &[u8],
        ) {
            let row_len = layout.patch_size * 3 * C::CHANNEL;
            let patch_len = layout.temporal_patch_size * layout.patch_size * row_len;
            let nph = layout.height.div_ceil(layout.patch_size);
            assert_eq!(nph, 1, "assert_direct compares band 0 only");
            let mut out = vec![0xA5u8; nph * layout.npw * patch_len];
            write_rgb_patches(layout, raw, cells, &mut out);
            let pad_row = cells.padding(layout.patch_size);
            let used_cols = (layout.width.div_ceil(layout.patch_size)).min(layout.npw);
            assert_eq!(
                &out[..used_cols * patch_len],
                &ref_bytes[..used_cols * patch_len],
                "active patches 0..{used_cols} mismatch"
            );
            for col in used_cols..layout.npw {
                for row in out[col * patch_len..(col + 1) * patch_len].chunks_exact(row_len) {
                    assert_eq!(row, pad_row.as_slice(), "all-pad column {col} mismatch");
                }
            }
        }

        let ref_proc = InklingImageProcessor {
            patch_size: 14,
            temporal_patch_size: 2,
            ..InklingImageProcessor::new()
        };
        let img_pad = make_img(19, 5);
        let raw_pad = img_pad.as_rgb8().unwrap().as_raw();
        let ref_pad = ref_proc.preprocess(&[&img_pad]).unwrap().encoder_input;
        let layout_pad = PatchLayout {
            width: 19,
            height: 5,
            npw: 4,
            patch_size: 14,
            temporal_patch_size: 2,
        };
        assert_direct(
            layout_pad,
            raw_pad,
            &bf16_cells,
            &ref_pad.write_as(EncoderDtype::BFloat16),
        );
        assert_direct(
            layout_pad,
            raw_pad,
            &f32_cells,
            &ref_pad.write_as(EncoderDtype::Float32),
        );

        let img_trunc = make_img(45, 5);
        let raw_trunc = img_trunc.as_rgb8().unwrap().as_raw();
        let ref_trunc = ref_proc.preprocess(&[&img_trunc]).unwrap().encoder_input;
        let layout_trunc = PatchLayout {
            width: 45,
            height: 5,
            npw: 2,
            patch_size: 14,
            temporal_patch_size: 2,
        };
        assert_direct(
            layout_trunc,
            raw_trunc,
            &bf16_cells,
            &ref_trunc.write_as(EncoderDtype::BFloat16),
        );
        assert_direct(
            layout_trunc,
            raw_trunc,
            &f32_cells,
            &ref_trunc.write_as(EncoderDtype::Float32),
        );
    }
}
