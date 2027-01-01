//! Pixtral/Mistral3 image preprocessing matching HuggingFace's `PixtralImageProcessor`; a
//! mixed-size batch is floats because the reference pads it with 0.0 after normalizing.

use std::{
    alloc::Layout,
    borrow::Cow,
    cell::RefCell,
    sync::{Arc, OnceLock},
};

use image::DynamicImage;
use ndarray::Array4;

#[cfg(target_arch = "x86_64")]
use crate::buffer_pool::PooledFrame;
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
use crate::pixel_convert::F32Formula;
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
use crate::vision::rgb_runs::avx2::{deinterleave16, kernel_or_plain};
#[cfg(target_arch = "x86_64")]
use crate::vision::transforms::resize_bicubic_torch_aa_into_fresh_band;
use crate::{
    buffer_pool::{self, FrameBytes},
    encoder_inputs::{
        f16c_kernel_runs, f32_to_bf16_bits, f32_to_f16_bits, EncoderDtype, EncoderInput,
        ModelSpecificValue, PixelNorm, PreprocessedEncoderInputs,
    },
    media::composite_over_white_rgb,
    pixel_convert::{F16Formula, F16FormulaVerdict, PatchFormula, StripWriter, WireWriter},
    vision::{
        preprocessor_config::PreProcessorConfig,
        processor::VisionPreProcessor,
        processors::qwen_vl_base::pixel_norm,
        rgb_runs::RgbSplitter,
        scratch,
        transforms::{
            check_inter_area_cell, plain_buffer, resize_bicubic_torch_aa_rgb,
            resize_inter_area_f32_rgb_into_chw, rgb_bytes, InterAreaPixelNorm, InterAreaRescale,
            TransformError,
        },
    },
};

/// Below one 16-pixel AVX2 step, direct scalar conversion avoids vector setup overhead.
const DIRECT_MAX_PIXELS: usize = 15;

/// Wire byte threshold matching `buffer_pool`'s smallest pooled class (256 KiB).
const APPEND_WIRE_MAX_BYTES: usize = 256 * 1024;

const WIRE_STRIP_PIXELS: usize = 8_192;

thread_local! {
    /// Capped at `3 * WIRE_STRIP_PIXELS` (24 KiB) so calls avoid zero-filling a stack array without
    /// retaining unbounded per-thread memory.
    static WIRE_STRIP_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// Does not zero previously written bytes; falls back to a fresh buffer only if re-entered on the
/// same thread.
fn with_strip_scratch<R>(need: usize, f: impl FnOnce(&mut [u8], &mut [u8], &mut [u8]) -> R) -> R {
    debug_assert!(
        need <= WIRE_STRIP_PIXELS,
        "WIRE_STRIP_SCRATCH is capped at WIRE_STRIP_PIXELS ({WIRE_STRIP_PIXELS}), got {need}"
    );
    let total = 3 * need;
    WIRE_STRIP_SCRATCH.with(|cell| {
        if let Ok(mut buf) = cell.try_borrow_mut() {
            if buf.len() < total {
                let add = total - buf.len();
                buf.reserve_exact(add);
                buf.resize(total, 0);
            }
            let (r, rest) = buf[..total].split_at_mut(need);
            let (g, b) = rest.split_at_mut(need);
            f(r, g, b)
        } else {
            let mut fallback = vec![0u8; total];
            let (r, rest) = fallback.split_at_mut(need);
            let (g, b) = rest.split_at_mut(need);
            f(r, g, b)
        }
    })
}

/// `image_processor_type` marker selecting `mistral_common` image preprocessing (`tekken.json`).
pub(crate) const MISTRAL_COMMON_IMAGE_PROCESSOR_TYPE: &str = "MistralCommonImageProcessor";

/// Default normalization mean values (CLIP)
pub(crate) const DEFAULT_IMAGE_MEAN: [f64; 3] = [0.48145466, 0.4578275, 0.40821073];

/// Default normalization std values (CLIP)
pub(crate) const DEFAULT_IMAGE_STD: [f64; 3] = [0.26862954, 0.26130258, 0.27577711];

/// Default longest edge for resize
const DEFAULT_LONGEST_EDGE: u32 = 1024;

/// Default patch size
const DEFAULT_PATCH_SIZE: u32 = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PixtralBackend {
    /// HF `PixtralImageProcessor`: `floor` sizing, antialiased `uint8` bicubic, fused norm.
    HuggingFace,
    /// `mistral_common` `ImageEncoder`: `round_ties_even` sizing, white-composited RGB, OpenCV
    /// `INTER_AREA` on `float32`, and three-step `((px / 255.0) - mean) / std`.
    MistralCommon,
}

/// Pixtral/Mistral3 Vision image processor.
///
/// This processor handles image preprocessing for Pixtral and Mistral3 vision models.
/// Unlike tile-based processors (Phi3, LLaMA4), Pixtral processes images at their
/// natural resolution (up to a maximum), preserving aspect ratio.
#[derive(Debug, Clone)]
pub struct PixtralProcessor {
    backend: PixtralBackend,
    /// The box an image is fit into: the bounds of its height and its width
    max_size: (u32, u32),
    /// Patch size for calculating output dimensions
    patch_size: u32,
    image_mean: [f64; 3],
    image_std: [f64; 3],
    /// The byte-to-float map of the config's rescale and normalize steps, in
    /// the reference's fused arithmetic; its channel block is one image plane
    /// of the batch, set per call.
    norm: PixelNorm,
    mistral_common_norm: InterAreaPixelNorm,
    /// Precomputed AVX2 `bfloat16` interleaved-RGB plane formula where it
    /// reproduces `PixelNorm::table_f32` bit-for-bit.
    bf16_formula: Option<PatchFormula>,
    /// Precomputed runtime-dispatched AVX2 `float32` planar formula where it reproduces
    /// `table_f32`; `None` on static `+avx2` builds, non-AVX2 hosts, and non-x86 targets.
    f32_planes: Option<F32PlanesFormula>,
    bf16_writer: Option<Arc<WireWriter>>,
    f32_writer: Option<Arc<WireWriter>>,
    /// Validated `float16` strip formula populated on first `float16` wire request.
    f16_formula: OnceLock<F16FormulaVerdict>,
}

impl Default for PixtralProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl PixtralProcessor {
    /// Creates a new Pixtral processor with default settings.
    pub fn new() -> Self {
        Self::from_preprocessor_config(&PreProcessorConfig::default())
    }

    /// Creates a processor from a HuggingFace preprocessor config.
    pub fn from_preprocessor_config(config: &PreProcessorConfig) -> Self {
        // The reference's reading of `size`: a bare number, which the config reader hands on as a
        // lone `shortest_edge`, bounds both sides.
        let side = |key: &str| config.size.as_ref().and_then(|s| s.get(key).copied());
        let square = |edge: u32| (edge, edge);
        // A zero side in `height`, `width` or `shortest_edge` names no box: the stock bound stands.
        let stock = (DEFAULT_LONGEST_EDGE, DEFAULT_LONGEST_EDGE);
        let or_stock = |(height, width): (u32, u32)| {
            if height == 0 || width == 0 {
                stock
            } else {
                (height, width)
            }
        };
        let max_size = side("longest_edge")
            .map(square)
            .or_else(|| side("height").zip(side("width")).map(or_stock))
            .or_else(|| side("shortest_edge").map(square).map(or_stock))
            .unwrap_or(stock);

        let patch_size = config.get_patch_size(DEFAULT_PATCH_SIZE as usize) as u32;

        let image_mean = config
            .image_mean
            .as_ref()
            .filter(|m| m.len() >= 3)
            .map(|m| [m[0], m[1], m[2]])
            .unwrap_or(DEFAULT_IMAGE_MEAN);

        let image_std = config
            .image_std
            .as_ref()
            .filter(|s| s.len() >= 3)
            .map(|s| [s[0], s[1], s[2]])
            .unwrap_or(DEFAULT_IMAGE_STD);

        let backend = match config.image_processor_type.as_deref() {
            Some(MISTRAL_COMMON_IMAGE_PROCESSOR_TYPE) => PixtralBackend::MistralCommon,
            _ => PixtralBackend::HuggingFace,
        };

        let norm = pixel_norm(config, DEFAULT_IMAGE_MEAN, DEFAULT_IMAGE_STD, 1);
        let do_rescale = config.do_rescale.unwrap_or(true);
        let rescale_factor = config.get_rescale_factor();
        let rescale = if !do_rescale {
            InterAreaRescale::None
        } else if rescale_factor == 1.0 / 255.0 {
            InterAreaRescale::Div255
        } else {
            InterAreaRescale::Mul(rescale_factor as f32)
        };
        let normalize = config.do_normalize.unwrap_or(true).then(|| {
            (
                [
                    image_mean[0] as f32,
                    image_mean[1] as f32,
                    image_mean[2] as f32,
                ],
                [
                    image_std[0] as f32,
                    image_std[1] as f32,
                    image_std[2] as f32,
                ],
            )
        });
        let mistral_common_norm = InterAreaPixelNorm { rescale, normalize };
        let table_f32 = norm.table_f32();
        let bf16_formula = PatchFormula::of_table(&table_f32, &norm);
        let bf16_writer = WireWriter::new(&norm, EncoderDtype::BFloat16).map(Arc::new);
        let f32_writer = WireWriter::new(&norm, EncoderDtype::Float32).map(Arc::new);
        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        let f32_planes = f32_writer
            .as_deref()
            .and_then(WireWriter::f32_formula)
            .map(F32PlanesFormula);
        #[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
        let f32_planes = None;

        Self {
            backend,
            max_size,
            patch_size,
            image_mean,
            image_std,
            norm,
            mistral_common_norm,
            bf16_formula,
            f32_planes,
            bf16_writer,
            f32_writer,
            f16_formula: OnceLock::new(),
        }
    }

    /// A merged patch larger than a side of the box is refused: a resized side, rounded up to whole
    /// merged patches, stays under its bound plus one merged patch, so under twice the box.
    pub(crate) fn with_patch_merge(mut self, merge: u32) -> Result<Self, TransformError> {
        let (max_height, max_width) = self.max_size;
        match self.patch_size.checked_mul(merge) {
            Some(merged) if merged <= max_height.min(max_width) => {
                self.patch_size = merged;
                Ok(self)
            }
            _ => Err(TransformError::ShapeError(format!(
                "Pixtral patch_size {} merged {merge} to a side does not fit the \
                 {max_height}x{max_width} image box",
                self.patch_size
            ))),
        }
    }

    /// Refuse zero `patch_size`, rounded `max_size` overflowing `u32`, and `MistralCommon`
    /// rescale/normalize settings that can produce non-finite `f32` values after `INTER_AREA`.
    pub(crate) fn validate(&self) -> Result<(), TransformError> {
        if self.patch_size == 0 {
            return Err(TransformError::ShapeError(
                "Pixtral patch_size must be positive".to_string(),
            ));
        }
        let (max_height, max_width) = self.max_size;
        if checked_ceil_multiple(max_height, self.patch_size).is_none()
            || checked_ceil_multiple(max_width, self.patch_size).is_none()
        {
            return Err(TransformError::ShapeError(format!(
                "Pixtral rounded max_size {max_height}x{max_width} for patch_size {} overflows u32",
                self.patch_size
            )));
        }
        if self.backend == PixtralBackend::MistralCommon
            && !self.mistral_common_norm.is_finite_over_area_range()
        {
            return Err(TransformError::ShapeError(
                "Pixtral rescale_factor, image_mean and image_std must produce finite f32 values across 0..=256"
                    .to_string(),
            ));
        }
        Ok(())
    }

    /// Calculates the target output size for an image.
    ///
    /// The image is resized to fit within the box of `max_size` while preserving aspect ratio.
    /// The output dimensions are then adjusted to be multiples of `patch_size`.
    fn get_resize_output_size(
        &self,
        height: u32,
        width: u32,
    ) -> Result<(u32, u32), TransformError> {
        let (max_height, max_width) = self.max_size;
        let patch_size = self.patch_size;
        if patch_size == 0 {
            return Err(TransformError::ShapeError(
                "Pixtral patch_size must be positive".to_string(),
            ));
        }

        // Calculate ratio for scaling down (only if a side is over its bound)
        let ratio = f64::max(
            height as f64 / max_height as f64,
            width as f64 / max_width as f64,
        );

        let (new_height, new_width) = if ratio > 1.0 {
            match self.backend {
                PixtralBackend::HuggingFace => {
                    // Scale down using floor to ensure we don't exceed max_size
                    let new_height = (height as f64 / ratio).floor() as u32;
                    let new_width = (width as f64 / ratio).floor() as u32;
                    (new_height, new_width)
                }
                PixtralBackend::MistralCommon => {
                    // `mistral_common` uses Python `round()` (ties-to-even), clamped to >= 1.
                    let new_height = ((height as f64 / ratio).round_ties_even() as u32).max(1);
                    let new_width = ((width as f64 / ratio).round_ties_even() as u32).max(1);
                    (new_height, new_width)
                }
            }
        } else {
            (height, width)
        };

        let out_height = checked_ceil_multiple(new_height, patch_size).ok_or_else(|| {
            TransformError::ShapeError(format!(
                "Pixtral rounded height for {new_height} with patch_size {patch_size} overflows u32"
            ))
        })?;
        let out_width = checked_ceil_multiple(new_width, patch_size).ok_or_else(|| {
            TransformError::ShapeError(format!(
                "Pixtral rounded width for {new_width} with patch_size {patch_size} overflows u32"
            ))
        })?;
        Ok((out_height, out_width))
    }

    /// The `(height, width)` an image has behind its resize.
    fn resized_size(&self, image: &DynamicImage) -> Result<(usize, usize), TransformError> {
        let (height, width) = self.get_resize_output_size(image.height(), image.width())?;
        Ok((height as usize, width as usize))
    }

    fn planes_of(&self, image: &DynamicImage) -> Result<(Vec<u8>, (usize, usize)), TransformError> {
        let resized = self.resized(image)?;
        let (height, width) = self.resized_size(image)?;
        let mut planes = plain_buffer(3 * height * width);
        split_planes(&resized, &mut planes);
        Ok((planes, (height, width)))
    }

    fn planes_into(&self, image: &DynamicImage, planes: &mut [u8]) -> Result<(), TransformError> {
        let resized = self.resized(image)?;
        debug_assert_eq!(planes.len(), resized.len());
        split_planes(&resized, planes);
        Ok(())
    }

    fn f16_formula(&self) -> Option<F16Formula> {
        self.f16_formula
            .get_or_init(|| F16FormulaVerdict::for_norm(&self.norm))
            .formula()
    }

    fn preprocess_into_wire(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        let f16_formula = match dtype {
            EncoderDtype::Uint8 => return None,
            EncoderDtype::Float16 => {
                if !f16c_kernel_runs() {
                    return None;
                }
                Some(self.f16_formula()?)
            }
            EncoderDtype::BFloat16 | EncoderDtype::Float32 => None,
        };
        if images.is_empty() {
            return Some(Err(TransformError::EmptyBatch));
        }
        let (max_height, max_width) = match self.resized_size(images[0]) {
            Ok(size) => size,
            Err(err) => return Some(Err(err)),
        };
        for image in &images[1..] {
            match self.resized_size(image) {
                Ok(size) if size == (max_height, max_width) => {}
                Ok(_) => return None,
                Err(err) => return Some(Err(err)),
            }
        }
        // Refuse empty inputs ahead of layout validation, the batch guard, and
        // any storage reservation, delegating to `self.resized` so the error
        // matches `preprocess`.
        if let Some(empty) = images
            .iter()
            .find(|image| image.width() == 0 || image.height() == 0)
        {
            if let Err(err) = self.resized(empty) {
                return Some(Err(err));
            }
        }
        // Validate the wire layout before the tail guard and the resize of `images[0]`, so
        // overflowing batches return `ReserveRefused` instead of falling back to `preprocess`'s
        // infallible allocation.
        let wire_layout = match validated_wire_layout(images.len(), max_height, max_width, dtype) {
            Ok(layout) => layout,
            Err(err) => return Some(Err(err)),
        };
        // `write_same_size_wire` holds the whole batch wire while walking `images[1..]`, so decline
        // when a trailing image needs RGB conversion or resizing to avoid allocations meanwhile.
        if batch_tail_allocates(images, max_height, max_width) {
            return None;
        }
        Some(self.write_same_size_wire(
            images,
            (max_height, max_width),
            wire_layout,
            dtype,
            f16_formula,
        ))
    }

    fn write_same_size_wire(
        &self,
        images: &[&DynamicImage],
        (height, width): (usize, usize),
        (plane, image_bytes, total): (usize, usize, usize),
        dtype: EncoderDtype,
        f16_formula: Option<F16Formula>,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        debug_assert_eq!(f16_formula.is_some(), dtype == EncoderDtype::Float16);
        let batch_size = images.len();
        let norm = PixelNorm {
            channel_block: plane,
            ..self.norm
        };
        // Prepare the first image before taking the wire so a large conversion and resize drop
        // before the output wire buffer is reserved.
        let first = self.resized(images[0])?;
        let total_pixels = batch_size.saturating_mul(plane);
        let wire = if total < APPEND_WIRE_MAX_BYTES && plane <= WIRE_STRIP_PIXELS {
            let mut wire = buffer_pool::take_empty(total)
                .map_err(|e| TransformError::ReserveRefused(e.to_string()))?;
            if total_pixels <= DIRECT_MAX_PIXELS {
                self.append_wire_images_direct(first, &images[1..], &norm, dtype, &mut wire)?;
            } else if let Some(formula) = f16_formula {
                self.append_wire_images_striped(first, &images[1..], &formula, &mut wire)?;
            } else if let Some(writer) = self.writer_for(dtype) {
                self.append_wire_images_striped(first, &images[1..], writer, &mut wire)?;
            } else {
                self.append_wire_images_direct(first, &images[1..], &norm, dtype, &mut wire)?;
            }
            wire
        } else {
            let mut wire = buffer_pool::try_take(total)
                .map_err(|e| TransformError::ReserveRefused(e.to_string()))?;
            if let (EncoderDtype::BFloat16, Some(formula)) = (dtype, &self.bf16_formula) {
                self.write_wire_images_planes(
                    first,
                    &images[1..],
                    PlanesFormula::Bf16(formula),
                    image_bytes,
                    &mut wire,
                )?;
            } else if let (EncoderDtype::Float32, Some(formula)) = (dtype, self.f32_planes) {
                self.write_wire_images_planes(
                    first,
                    &images[1..],
                    PlanesFormula::F32(formula),
                    image_bytes,
                    &mut wire,
                )?;
            } else if let Some(formula) = f16_formula {
                self.write_wire_images_striped(
                    (first, &images[1..]),
                    &formula,
                    plane,
                    image_bytes,
                    &mut wire,
                )?;
            } else if let Some(writer) = self.writer_for(dtype) {
                self.write_wire_images_striped(
                    (first, &images[1..]),
                    writer,
                    plane,
                    image_bytes,
                    &mut wire,
                )?;
            } else {
                return Err(TransformError::ShapeError(format!(
                    "unsupported Pixtral wire dtype {dtype}"
                )));
            }
            wire
        };

        let mut original_sizes = Vec::with_capacity(batch_size);
        let mut feature_token_counts = Vec::with_capacity(batch_size);
        let mut image_sizes = Vec::with_capacity(batch_size * 2);
        for image in images {
            original_sizes.push((image.height(), image.width()));
            feature_token_counts.push(self.calculate_num_tokens(image.width(), image.height())?);
            image_sizes.push(height as i64);
            image_sizes.push(width as i64);
        }
        let shape = vec![batch_size, 3, height, width];
        let encoder_input =
            EncoderInput::wire(wire, dtype, shape, norm).map_err(TransformError::ShapeError)?;
        Ok(
            PreprocessedEncoderInputs::new(encoder_input, feature_token_counts, original_sizes)
                .with_extra(
                    "image_sizes",
                    ModelSpecificValue::int_2d(image_sizes, batch_size, 2),
                ),
        )
    }

    fn writer_for(&self, dtype: EncoderDtype) -> Option<&WireWriter> {
        match dtype {
            EncoderDtype::BFloat16 => self.bf16_writer.as_deref(),
            EncoderDtype::Float32 => self.f32_writer.as_deref(),
            EncoderDtype::Float16 | EncoderDtype::Uint8 => None,
        }
    }

    #[inline(never)]
    fn append_wire_images_direct(
        &self,
        first: FrameBytes<'_>,
        rest: &[&DynamicImage],
        norm: &PixelNorm,
        dtype: EncoderDtype,
        wire: &mut Vec<u8>,
    ) -> Result<(), TransformError> {
        #[cfg(test)]
        tests::record_road(|v| v.direct += 1);
        append_planes_direct(wire, first.as_chunks::<3>().0, norm, dtype);
        drop(first);
        for image in rest {
            let resized = self.resized(image)?;
            append_planes_direct(wire, resized.as_chunks::<3>().0, norm, dtype);
        }
        Ok(())
    }

    #[inline(never)]
    fn append_wire_images_striped<W: StripWriter>(
        &self,
        first: FrameBytes<'_>,
        rest: &[&DynamicImage],
        writer: &W,
        wire: &mut Vec<u8>,
    ) -> Result<(), TransformError> {
        #[cfg(test)]
        tests::record_road(|v| {
            v.striped += 1;
            v.append_striped += 1;
        });
        let elem = writer.element_size();
        let splitter = RgbSplitter::detect();
        let mut out = [0u8; 1024];
        let mut append_one = |resized: &[u8]| {
            with_split_planes(resized, splitter, |r, g, b| {
                append_writer_plane(wire, r, writer, elem, 0, &mut out);
                append_writer_plane(wire, g, writer, elem, 1, &mut out);
                append_writer_plane(wire, b, writer, elem, 2, &mut out);
            });
        };
        append_one(&first);
        drop(first);
        for image in rest {
            let resized = self.resized(image)?;
            append_one(&resized);
        }
        Ok(())
    }

    #[inline(never)]
    fn write_wire_images_planes(
        &self,
        first: FrameBytes<'_>,
        rest: &[&DynamicImage],
        formula: PlanesFormula<'_>,
        image_bytes: usize,
        wire: &mut [u8],
    ) -> Result<(), TransformError> {
        #[cfg(test)]
        tests::record_road(|v| {
            v.striped += 1;
            if matches!(formula, PlanesFormula::F32(_)) {
                v.f32_fused += 1;
            }
        });
        let mut slots = wire.chunks_exact_mut(image_bytes.max(1));
        if let Some(slot) = slots.next() {
            formula.write_planes(slot, &first);
        }
        drop(first);
        for (image, slot) in rest.iter().zip(slots) {
            let resized = self.resized(image)?;
            formula.write_planes(slot, &resized);
        }
        Ok(())
    }

    #[inline(never)]
    fn write_wire_images_striped<W: StripWriter>(
        &self,
        (first, rest): (FrameBytes<'_>, &[&DynamicImage]),
        writer: &W,
        plane: usize,
        image_bytes: usize,
        wire: &mut [u8],
    ) -> Result<(), TransformError> {
        #[cfg(test)]
        tests::record_road(|v| v.striped += 1);
        let elem = writer.element_size();
        let splitter = RgbSplitter::detect();
        let need = plane.min(WIRE_STRIP_PIXELS);
        let plane_bytes = plane * elem;
        with_strip_scratch(need, |r_buf, g_buf, b_buf| {
            let mut write_one = |resized: &[u8], slot: &mut [u8]| {
                let (r_dst, rest_slot) = slot.split_at_mut(plane_bytes);
                let (g_dst, b_dst) = rest_slot.split_at_mut(plane_bytes);
                for (idx, chunk) in resized.chunks(need * 3).enumerate() {
                    let n = chunk.len() / 3;
                    splitter.split(chunk, &mut r_buf[..n], &mut g_buf[..n], &mut b_buf[..n]);
                    let off = idx * need * elem;
                    let bytes = n * elem;
                    writer.write_run(&mut r_dst[off..off + bytes], &r_buf[..n], 0);
                    writer.write_run(&mut g_dst[off..off + bytes], &g_buf[..n], 1);
                    writer.write_run(&mut b_dst[off..off + bytes], &b_buf[..n], 2);
                }
            };
            let mut slots = wire.chunks_exact_mut(image_bytes.max(1));
            if let Some(slot) = slots.next() {
                write_one(&first, slot);
            }
            drop(first);
            for (image, slot) in rest.iter().zip(slots) {
                let resized = self.resized(image)?;
                write_one(&resized, slot);
            }
            Ok(())
        })
    }

    /// `mistral_common` image preprocessing: white-composited RGB, `INTER_AREA` on `f32`,
    /// three-step `f32` normalization, and `+0.0` top-left padding for mixed-size batches.
    fn preprocess_mistral_common(
        &self,
        images: &[&DynamicImage],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        TransformError::if_empty(images)?;
        for image in images {
            if image.width() == 0 || image.height() == 0 {
                return Err(TransformError::ShapeError(format!(
                    "INTER_AREA RGB image {}x{} must be non-empty",
                    image.width(),
                    image.height()
                )));
            }
        }

        let sizes: Vec<_> = images
            .iter()
            .map(|image| self.resized_size(image))
            .collect::<Result<_, _>>()?;
        let max_height = sizes.iter().map(|(h, _)| *h).max().unwrap_or(0);
        let max_width = sizes.iter().map(|(_, w)| *w).max().unwrap_or(0);
        let batch_size = images.len();
        let (plane, image_len, total) = validated_f32_layout(batch_size, max_height, max_width)?;
        let mut batch = scratch::try_take_f32_cap(total).map_err(|e| {
            TransformError::ReserveRefused(format!("cannot reserve pixtral f32 output: {e}"))
        })?;
        batch.resize(total, 0.0);
        let original_sizes = images
            .iter()
            .map(|image| (image.height(), image.width()))
            .collect();
        let mut feature_token_counts = Vec::with_capacity(batch_size);
        for ((image, &(target_h, target_w)), dst_slot) in images
            .iter()
            .zip(&sizes)
            .zip(batch.chunks_exact_mut(image_len))
        {
            feature_token_counts.push(self.calculate_num_tokens(image.width(), image.height())?);
            if image.color().has_alpha() {
                let rgb = composite_over_white_rgb(image);
                let (src_w, src_h) = rgb.dimensions();
                resize_inter_area_f32_rgb_into_chw(
                    &rgb.as_raw()[..3 * src_w as usize * src_h as usize],
                    src_w,
                    src_h,
                    target_w as u32,
                    target_h as u32,
                    self.mistral_common_norm,
                    dst_slot,
                    plane,
                    max_width,
                )?;
            } else {
                let (src_w, src_h, rgb) = rgb_bytes(image);
                resize_inter_area_f32_rgb_into_chw(
                    &rgb,
                    src_w as u32,
                    src_h as u32,
                    target_w as u32,
                    target_h as u32,
                    self.mistral_common_norm,
                    dst_slot,
                    plane,
                    max_width,
                )?;
            }
        }

        let shape = (batch_size, 3, max_height, max_width);
        let encoder_input = EncoderInput::from(
            Array4::from_shape_vec(shape, batch)
                .map_err(|e| TransformError::ShapeError(e.to_string()))?,
        );
        let image_sizes = sizes
            .iter()
            .flat_map(|(h, w)| [*h as i64, *w as i64])
            .collect();
        Ok(
            PreprocessedEncoderInputs::new(encoder_input, feature_token_counts, original_sizes)
                .with_extra(
                    "image_sizes",
                    ModelSpecificValue::int_2d(image_sizes, batch_size, 2),
                ),
        )
    }

    fn resized_unpooled<'a>(
        image: &'a DynamicImage,
        target_w: u32,
        target_h: u32,
    ) -> Result<FrameBytes<'a>, TransformError> {
        let (width, height, rgb) = rgb_bytes(image);
        Ok(FrameBytes::Unpooled(Cow::Owned(
            resize_bicubic_torch_aa_rgb(&rgb, width as u32, height as u32, target_w, target_h)?
                .into_raw(),
        )))
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn pooled_rgb_len(target_w: usize, target_h: usize) -> Option<usize> {
        target_w
            .checked_mul(target_h)
            .and_then(|pixels| pixels.checked_mul(3))
    }

    #[cfg(target_arch = "x86_64")]
    fn resized_pooled_or_unpooled<'a>(
        image: &'a DynamicImage,
        target_w: u32,
        target_h: u32,
        take: impl FnOnce(usize) -> Result<Vec<u8>, std::collections::TryReserveError>,
    ) -> Result<FrameBytes<'a>, TransformError> {
        if let Some(out_len) = Self::pooled_rgb_len(target_w as usize, target_h as usize) {
            if let Ok(mut buf) = take(out_len) {
                buf.truncate(out_len);
                let mut frame = PooledFrame(buf);
                resize_bicubic_torch_aa_into_fresh_band(image, target_w, target_h, &mut frame.0);
                return Ok(FrameBytes::Pooled(frame));
            }
        }
        Self::resized_unpooled(image, target_w, target_h)
    }

    /// One image's RGB bytes at its size behind its resize. An image already
    /// at its target size passes through, as the reference's resize does.
    fn resized<'a>(&self, image: &'a DynamicImage) -> Result<FrameBytes<'a>, TransformError> {
        let (width, height) = (image.width(), image.height());
        let (target_h, target_w) = self.get_resize_output_size(height, width)?;
        if width == 0 || height == 0 || target_w == 0 || target_h == 0 {
            return Err(TransformError::ShapeError(format!(
                "torch bicubic RGB resize {width}x{height} -> {target_w}x{target_h} must be non-empty"
            )));
        }
        if (width, height) == (target_w, target_h) {
            return Ok(FrameBytes::Unpooled(rgb_bytes(image).2));
        }
        #[cfg(target_arch = "x86_64")]
        {
            Self::resized_pooled_or_unpooled(
                image,
                target_w,
                target_h,
                buffer_pool::try_take_kept_at_least,
            )
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self::resized_unpooled(image, target_w, target_h)
        }
    }
}

/// Rounds `dim.max(1)` up to a multiple of `patch` (`patch > 0`), or `None` on `u32` overflow.
fn checked_ceil_multiple(dim: u32, patch: u32) -> Option<u32> {
    let tokens = (dim.max(1) - 1) / patch + 1;
    tokens.checked_mul(patch)
}

/// Validates the byte arithmetic and allocation layout of a
/// `[batch_size, 3, height, width]` wire buffer, returning
/// `(plane, image_bytes, total)` or `TransformError::ReserveRefused`.
fn validated_wire_layout(
    batch_size: usize,
    height: usize,
    width: usize,
    dtype: EncoderDtype,
) -> Result<(usize, usize, usize), TransformError> {
    let plane = height
        .checked_mul(width)
        .ok_or_else(|| TransformError::ReserveRefused("pixtral wire plane overflow".to_string()))?;
    let image_bytes = plane
        .checked_mul(3)
        .and_then(|bytes| bytes.checked_mul(dtype.element_size()))
        .ok_or_else(|| {
            TransformError::ReserveRefused("pixtral wire image size overflow".to_string())
        })?;
    let total = batch_size.checked_mul(image_bytes).ok_or_else(|| {
        TransformError::ReserveRefused("pixtral wire length overflow".to_string())
    })?;
    if Layout::array::<u8>(total).is_err() {
        return Err(TransformError::ReserveRefused(format!(
            "pixtral wire layout overflow ({total} bytes)"
        )));
    }
    Ok((plane, image_bytes, total))
}

/// Validates `[batch_size, 3, height, width]` F32 layout, returning `(plane, image_len, total)`.
fn validated_f32_layout(
    batch_size: usize,
    height: usize,
    width: usize,
) -> Result<(usize, usize, usize), TransformError> {
    let plane = height
        .checked_mul(width)
        .ok_or_else(|| TransformError::ReserveRefused("pixtral f32 plane overflow".to_string()))?;
    let image_len = plane.checked_mul(3).ok_or_else(|| {
        TransformError::ReserveRefused("pixtral f32 image size overflow".to_string())
    })?;
    let total = batch_size
        .checked_mul(image_len)
        .ok_or_else(|| TransformError::ReserveRefused("pixtral f32 length overflow".to_string()))?;
    if Layout::array::<f32>(total).is_err() {
        return Err(TransformError::ReserveRefused(format!(
            "pixtral f32 layout overflow ({total} elements)"
        )));
    }
    Ok((plane, image_len, total))
}

/// Returns `true` when `images.len() >= 2` and any trailing image
/// (`images[1..]`) needs RGB conversion or resizing. Declining those batches
/// to the two-pass road guarantees zero trailing-image allocations while the
/// batch wire is live, on every target and under any parallelism.
fn batch_tail_allocates(images: &[&DynamicImage], height: usize, width: usize) -> bool {
    images.len() >= 2
        && images[1..].iter().any(|image| {
            !matches!(image, DynamicImage::ImageRgb8(_))
                || (image.width() as usize, image.height() as usize) != (width, height)
        })
}

fn split_planes(rgb: &[u8], planes: &mut [u8]) {
    let pixels = planes.len() / 3;
    let (r_plane, rest) = planes.split_at_mut(pixels);
    let (g_plane, b_plane) = rest.split_at_mut(pixels);
    RgbSplitter::detect().split(rgb, r_plane, g_plane, b_plane);
}

const STACK_SPLIT_MAX_PIXELS: usize = 1_024;

#[inline]
fn with_split_planes(resized: &[u8], splitter: RgbSplitter, f: impl FnOnce(&[u8], &[u8], &[u8])) {
    let plane = resized.len() / 3;
    if plane <= 256 {
        let (mut r, mut g, mut b) = ([0u8; 256], [0u8; 256], [0u8; 256]);
        splitter.split(resized, &mut r[..plane], &mut g[..plane], &mut b[..plane]);
        f(&r[..plane], &g[..plane], &b[..plane]);
    } else if plane <= STACK_SPLIT_MAX_PIXELS {
        let (mut r, mut g, mut b) = (
            [0u8; STACK_SPLIT_MAX_PIXELS],
            [0u8; STACK_SPLIT_MAX_PIXELS],
            [0u8; STACK_SPLIT_MAX_PIXELS],
        );
        splitter.split(resized, &mut r[..plane], &mut g[..plane], &mut b[..plane]);
        f(&r[..plane], &g[..plane], &b[..plane]);
    } else {
        with_strip_scratch(plane, |r, g, b| {
            splitter.split(resized, r, g, b);
            f(r, g, b);
        });
    }
}

fn append_planes_direct(
    wire: &mut Vec<u8>,
    pixels: &[[u8; 3]],
    norm: &PixelNorm,
    dtype: EncoderDtype,
) {
    let norm_one =
        |v: u8, ch: usize| (f32::from(v) * norm.scale - norm.offset[ch]) / norm.divisor[ch];
    for ch in 0..3 {
        match dtype {
            EncoderDtype::Uint8 => {}
            EncoderDtype::Float16 => {
                for px in pixels {
                    wire.extend_from_slice(&f32_to_f16_bits(norm_one(px[ch], ch)).to_le_bytes());
                }
            }
            EncoderDtype::BFloat16 => {
                for px in pixels {
                    wire.extend_from_slice(&f32_to_bf16_bits(norm_one(px[ch], ch)).to_le_bytes());
                }
            }
            EncoderDtype::Float32 => {
                for px in pixels {
                    wire.extend_from_slice(&norm_one(px[ch], ch).to_le_bytes());
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
enum PlanesFormula<'a> {
    Bf16(&'a PatchFormula),
    F32(F32PlanesFormula),
}

impl PlanesFormula<'_> {
    #[inline]
    fn write_planes(self, dst: &mut [u8], rgb: &[u8]) {
        match self {
            Self::Bf16(formula) => formula.write_planes(dst, rgb),
            Self::F32(formula) => formula.write_planes(dst, rgb),
        }
    }
}

/// Interleaved-RGB to planar `float32` writer of `(v * scale - offset) / divisor`, dropping
/// the multiply when `scale == 1.0`, made only where `F32Formula` reproduces `table_f32`.
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[derive(Debug, Clone, Copy)]
struct F32PlanesFormula(F32Formula);

#[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
#[derive(Debug, Clone, Copy)]
enum F32PlanesFormula {}

impl F32PlanesFormula {
    fn write_planes(self, dst: &mut [u8], rgb: &[u8]) {
        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        {
            let (scale, offset, divisor) = self.0.params();
            write_f32_planes_fused(dst, rgb, scale, offset, divisor);
        }
        #[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
        {
            let _ = (dst, rgb);
            match self {}
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[multiversion::multiversion(targets("x86_64+avx2"))]
fn write_f32_planes_fused(
    dst: &mut [u8],
    rgb: &[u8],
    scale: f32,
    offset: [f32; 3],
    divisor: [f32; 3],
) {
    kernel_or_plain!(
        write_f32_planes_avx2(dst, rgb, scale, offset, divisor),
        write_f32_planes_scalar(dst, rgb, scale, offset, divisor)
    );
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
fn write_f32_planes_avx2(
    dst: &mut [u8],
    rgb: &[u8],
    scale: f32,
    offset: [f32; 3],
    divisor: [f32; 3],
) {
    if scale == 1.0 {
        write_f32_planes_loop::<true>(dst, rgb, scale, offset, divisor);
    } else {
        write_f32_planes_loop::<false>(dst, rgb, scale, offset, divisor);
    }
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[inline]
#[target_feature(enable = "avx2")]
fn write_f32_planes_loop<const UNIT_SCALE: bool>(
    dst: &mut [u8],
    rgb: &[u8],
    scale: f32,
    offset: [f32; 3],
    divisor: [f32; 3],
) {
    use core::arch::x86_64::_mm256_set1_ps;

    use crate::pixel_convert::avx2::f32_words;

    let pixels = rgb.len() / 3;
    let plane_bytes = pixels * 4;
    assert!(
        rgb.len() == pixels * 3 && dst.len() == 3 * plane_bytes,
        "float32 plane slices disagree with interleaved RGB length"
    );
    if dst.is_empty() {
        return;
    }
    let (r_dst, rest) = dst.split_at_mut(plane_bytes);
    let (g_dst, b_dst) = rest.split_at_mut(plane_bytes);
    let sc = _mm256_set1_ps(if UNIT_SCALE { 1.0 } else { scale });
    let off = offset.map(|v| _mm256_set1_ps(v));
    let div = divisor.map(|v| _mm256_set1_ps(v));

    let (rgb_chunks, rgb_tail) = rgb.as_chunks::<48>();
    #[cfg(test)]
    tests::record_road(|v| v.f32_avx2_blocks += rgb_chunks.len());
    let (r_chunks, r_tail) = r_dst.as_chunks_mut::<64>();
    let (g_chunks, g_tail) = g_dst.as_chunks_mut::<64>();
    let (b_chunks, b_tail) = b_dst.as_chunks_mut::<64>();

    for (((chunk, ro), go), bo) in rgb_chunks
        .iter()
        .zip(r_chunks.iter_mut())
        .zip(g_chunks.iter_mut())
        .zip(b_chunks.iter_mut())
    {
        let [r, g, b] = deinterleave16(*chunk);
        *ro = f32_words(r, sc, off[0], div[0]);
        *go = f32_words(g, sc, off[1], div[1]);
        *bo = f32_words(b, sc, off[2], div[2]);
    }
    if !rgb_tail.is_empty() {
        write_f32_planes_split(
            [r_tail, g_tail, b_tail],
            rgb_tail.as_chunks::<3>().0,
            scale,
            offset,
            divisor,
        );
    }
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[inline]
fn write_f32_planes_split(
    planes: [&mut [u8]; 3],
    pixels: &[[u8; 3]],
    scale: f32,
    offset: [f32; 3],
    divisor: [f32; 3],
) {
    for (c, plane) in planes.into_iter().enumerate() {
        let (off, div) = (offset[c], divisor[c]);
        for (word, px) in plane.as_chunks_mut::<4>().0.iter_mut().zip(pixels) {
            let v = if scale == 1.0 {
                f32::from(px[c])
            } else {
                f32::from(px[c]) * scale
            };
            *word = ((v - off) / div).to_le_bytes();
        }
    }
}

// Required by kernel_or_plain! and called by unit tests; no production build reaches it.
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
fn write_f32_planes_scalar(
    dst: &mut [u8],
    rgb: &[u8],
    scale: f32,
    offset: [f32; 3],
    divisor: [f32; 3],
) {
    let pixels = rgb.len() / 3;
    let plane_bytes = pixels * 4;
    assert!(
        rgb.len() == pixels * 3 && dst.len() == 3 * plane_bytes,
        "float32 plane slices disagree with interleaved RGB length"
    );
    let (r_dst, rest) = dst.split_at_mut(plane_bytes);
    let (g_dst, b_dst) = rest.split_at_mut(plane_bytes);
    write_f32_planes_split(
        [r_dst, g_dst, b_dst],
        rgb.as_chunks::<3>().0,
        scale,
        offset,
        divisor,
    );
}

#[inline]
fn append_writer_plane<W: StripWriter>(
    wire: &mut Vec<u8>,
    src: &[u8],
    writer: &W,
    elem: usize,
    ch: usize,
    out: &mut [u8; 1024],
) {
    for chunk in src.chunks(256) {
        let bytes = chunk.len() * elem;
        writer.write_run(&mut out[..bytes], chunk, ch);
        wire.extend_from_slice(&out[..bytes]);
    }
}

impl VisionPreProcessor for PixtralProcessor {
    /// Bytes for every single image and same-size batch, the forms a
    /// destination that normalizes on device takes. A batch of images of
    /// different sizes is the exception: the reference pads it after
    /// normalizing, with 0.0, which no byte expresses, so that batch is
    /// floats ([`EncoderInput::F32`]) and such a destination has no bytes to
    /// take for it.
    fn emits_pixel_bytes(&self) -> bool {
        matches!(self.backend, PixtralBackend::HuggingFace)
    }

    fn default_mean(&self) -> [f64; 3] {
        self.image_mean
    }

    fn default_std(&self) -> [f64; 3] {
        self.image_std
    }

    fn preprocess(
        &self,
        images: &[&DynamicImage],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        if self.backend == PixtralBackend::MistralCommon {
            return self.preprocess_mistral_common(images);
        }
        TransformError::if_empty(images)?;

        // Every image's size behind its resize, read ahead of the pixel work:
        // a batch of one size is written once, into storage taken for all of
        // it.
        let sizes: Vec<_> = images
            .iter()
            .map(|image| self.resized_size(image))
            .collect::<Result<_, _>>()?;
        let max_height = sizes.iter().map(|(h, _)| *h).max().unwrap_or(0);
        let max_width = sizes.iter().map(|(_, w)| *w).max().unwrap_or(0);
        let plane = max_height
            .checked_mul(max_width)
            .ok_or_else(|| TransformError::ReserveRefused("pixtral plane overflow".to_string()))?;
        let batch_size = images.len();
        let original_sizes = images
            .iter()
            .map(|image| (image.height(), image.width()))
            .collect();
        let mut feature_token_counts = Vec::with_capacity(batch_size);
        let shape = (batch_size, 3, max_height, max_width);
        let norm = PixelNorm {
            channel_block: plane,
            ..self.norm
        };
        let encoder_input = if sizes.iter().all(|size| *size == (max_height, max_width)) {
            let batch = if let [image] = images {
                let (planes, _) = self.planes_of(image)?;
                feature_token_counts
                    .push(self.calculate_num_tokens(image.width(), image.height())?);
                planes
            } else {
                let mut batch = buffer_pool::take_kept_plain(batch_size * 3 * plane);
                for (image, image_planes) in images.iter().zip(batch.chunks_exact_mut(3 * plane)) {
                    self.planes_into(image, image_planes)?;
                    feature_token_counts
                        .push(self.calculate_num_tokens(image.width(), image.height())?);
                }
                batch
            };
            EncoderInput::bytes(
                Array4::from_shape_vec(shape, batch)
                    .map_err(|e| TransformError::ShapeError(e.to_string()))?,
                norm,
            )
        } else {
            // Images of different sizes: the reference pads the batch to its
            // largest image (top-left aligned) after normalizing, so the
            // padding is 0.0, a value no byte maps to. The batch is the
            // floats: every byte through the table a float destination would
            // apply, 0.0 beyond each image's own grid.
            let (_plane, image_len, total) =
                validated_f32_layout(batch_size, max_height, max_width)?;
            let mut batch = scratch::try_take_f32_cap(total).map_err(|e| {
                TransformError::ReserveRefused(format!("cannot reserve pixtral f32 output: {e}"))
            })?;
            batch.resize(total, 0.0);
            let mut planes = Vec::with_capacity(batch_size);
            for image in images {
                planes.push(self.planes_of(image)?);
                feature_token_counts
                    .push(self.calculate_num_tokens(image.width(), image.height())?);
            }
            let table = norm.table_f32();
            for ((image_planes, (height, width)), image) in
                planes.iter().zip(batch.chunks_exact_mut(image_len))
            {
                let channels = image_planes
                    .chunks_exact(height * width)
                    .zip(image.chunks_exact_mut(plane));
                for ((source, canvas), map) in channels.zip(&table) {
                    for (row, canvas_row) in source
                        .chunks_exact(*width)
                        .zip(canvas.chunks_exact_mut(max_width))
                    {
                        for (value, &byte) in canvas_row.iter_mut().zip(row) {
                            *value = map[usize::from(byte)];
                        }
                    }
                }
            }
            EncoderInput::from(
                Array4::from_shape_vec(shape, batch)
                    .map_err(|e| TransformError::ShapeError(e.to_string()))?,
            )
        };

        let image_sizes = sizes
            .iter()
            .flat_map(|(h, w)| [*h as i64, *w as i64])
            .collect();
        Ok(
            PreprocessedEncoderInputs::new(encoder_input, feature_token_counts, original_sizes)
                .with_extra(
                    "image_sizes",
                    ModelSpecificValue::int_2d(image_sizes, batch_size, 2),
                ),
        )
    }

    fn preprocess_wire(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        if self.backend == PixtralBackend::MistralCommon {
            return None;
        }
        self.preprocess_into_wire(images, dtype)
    }

    fn calculate_num_tokens(&self, width: u32, height: u32) -> Result<usize, TransformError> {
        let (target_h, target_w) = self.get_resize_output_size(height, width)?;
        if self.backend == PixtralBackend::MistralCommon {
            check_inter_area_cell(width, height, target_w, target_h)?;
        }
        let patch_size = self.patch_size;

        // Number of tokens = num_patches_h * num_patches_w
        let num_patches_h = (target_h / patch_size) as usize;
        let num_patches_w = (target_w / patch_size) as usize;
        num_patches_h.checked_mul(num_patches_w).ok_or_else(|| {
            TransformError::ShapeError(format!(
                "Pixtral token count {num_patches_h}x{num_patches_w} overflows usize"
            ))
        })
    }

    fn model_name(&self) -> &'static str {
        "pixtral"
    }

    fn get_processed_size(&self) -> Option<(u32, u32)> {
        None
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use image::{Rgb, RgbImage};
    use sha2::{Digest, Sha256};

    use super::*;
    use crate::{
        encoder_inputs::EncoderDtype,
        pixel_convert::tests::f16_oracle,
        test_support::{hex, lcg_rgb_image},
        vision::preprocessor_config::PatchSize,
    };

    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    pub(super) struct WireRoadCounts {
        pub(super) direct: usize,
        pub(super) striped: usize,
        pub(super) append_striped: usize,
        pub(super) f32_fused: usize,
        pub(super) f32_avx2_blocks: usize,
    }

    thread_local! {
        static WIRE_ROAD_COUNTS: std::cell::Cell<WireRoadCounts> = const {
            std::cell::Cell::new(WireRoadCounts {
                direct: 0,
                striped: 0,
                append_striped: 0,
                f32_fused: 0,
                f32_avx2_blocks: 0,
            })
        };
    }

    fn wire_road_counts() -> WireRoadCounts {
        WIRE_ROAD_COUNTS.with(std::cell::Cell::get)
    }

    pub(super) fn record_road(update: impl FnOnce(&mut WireRoadCounts)) {
        WIRE_ROAD_COUNTS.with(|c| {
            let mut v = c.get();
            update(&mut v);
            c.set(v);
        });
    }

    fn create_test_image(width: u32, height: u32) -> DynamicImage {
        let mut img = RgbImage::new(width, height);
        for y in 0..height {
            for x in 0..width {
                let r = ((x * 255) / width.max(1)) as u8;
                let g = ((y * 255) / height.max(1)) as u8;
                let b = (((x + y) * 128) / (width + height).max(1)) as u8;
                img.put_pixel(x, y, Rgb([r, g, b]));
            }
        }
        DynamicImage::ImageRgb8(img)
    }

    fn checkpoint_config() -> PreProcessorConfig {
        PreProcessorConfig::from_json(
            r#"{"image_processor_type":"PixtralImageProcessor","size":{"longest_edge":1024},
                "patch_size":{"height":16,"width":16},"resample":3,
                "image_mean":[0.48145466,0.4578275,0.40821073],
                "image_std":[0.26862954,0.26130258,0.27577711],
                "do_resize":true,"do_rescale":true,"rescale_factor":0.00392156862745098,
                "do_normalize":true,"do_convert_rgb":true}"#,
        )
        .unwrap()
    }

    #[test]
    fn test_resize_output_size_small_image() {
        let processor = PixtralProcessor::new();

        // Small image that doesn't need resizing - just pad to patch boundary
        // 100x100 -> patches: ceil(100/16) = 7, output: 7*16 = 112
        let (h, w) = processor.get_resize_output_size(100, 100).unwrap();
        assert_eq!((h, w), (112, 112));
    }

    #[test]
    fn test_resize_output_size_large_image() {
        let processor = PixtralProcessor::new();

        // Large image that needs resizing
        // 2048x1024: ratio = 2048/1024 = 2.0
        // scaled: 2048/2 = 1024, 1024/2 = 512
        // patches h: ceil(1024/16) = 64, patches w: ceil(512/16) = 32
        // output: 64*16 = 1024, 32*16 = 512
        let (h, w) = processor.get_resize_output_size(2048, 1024).unwrap();
        assert_eq!((h, w), (1024, 512));
    }

    #[test]
    fn test_resize_output_size_at_limit() {
        let processor = PixtralProcessor::new();

        // Image exactly at limit
        // 1024x768: ratio = max(1024/1024, 768/1024) = 1.0
        // No resize needed
        // patches h: ceil(1024/16) = 64, patches w: ceil(768/16) = 48
        // output: 64*16 = 1024, 48*16 = 768
        let (h, w) = processor.get_resize_output_size(1024, 768).unwrap();
        assert_eq!((h, w), (1024, 768));
    }

    #[test]
    fn test_process_single_image() {
        let processor = PixtralProcessor::new();
        let image = create_test_image(200, 150);

        let (planes, size) = processor.planes_of(&image).unwrap();

        assert_eq!(size, (160, 208));
        assert_eq!(planes.len(), 3 * 160 * 208);
    }

    #[test]
    fn a_mixed_size_batch_is_floats_padded_with_the_references_zero() {
        let processor = PixtralProcessor::new();

        let images = [create_test_image(200, 150), create_test_image(300, 100)];

        let result = processor
            .preprocess(&images.iter().collect::<Vec<_>>())
            .unwrap();

        assert_eq!(result.encoder_input.shape(), &[2, 3, 160, 304]);
        assert_eq!(result.feature_token_counts, vec![130, 133]);
        let Some(ModelSpecificValue::IntTensor { data, shape }) =
            result.model_specific.get("image_sizes")
        else {
            panic!("image_sizes expected");
        };
        assert_eq!(data, &[160, 208, 112, 304]);
        assert_eq!(shape, &[2, 2]);
        let EncoderInput::F32(values) = &result.encoder_input else {
            panic!("a mixed-size batch is floats");
        };
        assert!(values
            .slice(ndarray::s![0, .., .., 208..])
            .iter()
            .all(|value| value.to_bits() == 0));
        assert!(values
            .slice(ndarray::s![1, .., 112.., ..])
            .iter()
            .all(|value| value.to_bits() == 0));
        assert!(processor.norm.table_f32()[0][0] != 0.0);
        for (i, (image, (h, w))) in images.iter().zip([(160, 208), (112, 304)]).enumerate() {
            let single = processor.preprocess(&[image]).unwrap();
            assert!(matches!(single.encoder_input, EncoderInput::U8 { .. }));
            let single_values = single.encoder_input.as_f32().into_owned();
            assert_eq!(
                values.slice(ndarray::s![i, .., ..h, ..w]),
                single_values.slice(ndarray::s![0, .., .., ..])
            );
        }
        let wire = result.encoder_input.write_as(EncoderDtype::BFloat16);
        let (rows, _) = wire.as_chunks::<2>();
        let padded = |element: usize| {
            let (x, y) = (element % 304, element / 304 % 160);
            let image = element / (3 * 160 * 304);
            (image == 0 && x >= 208) || (image == 1 && y >= 112)
        };
        assert!(rows
            .iter()
            .enumerate()
            .filter(|(element, _)| padded(*element))
            .all(|(_, bytes)| *bytes == [0, 0]));
    }

    #[test]
    fn a_same_size_batch_stays_bytes() {
        let processor = PixtralProcessor::new();
        let images = [create_test_image(200, 150), lcg_rgb_image(200, 150, 9)];

        let result = processor
            .preprocess(&images.iter().collect::<Vec<_>>())
            .unwrap();

        assert_eq!(result.encoder_input.shape(), &[2, 3, 160, 208]);
        let EncoderInput::U8 { patches, norm } = &result.encoder_input else {
            panic!("pixel bytes expected");
        };
        assert_eq!(norm.channel_block, 160 * 208);
        for (i, image) in images.iter().enumerate() {
            let (planes, _) = processor.planes_of(image).unwrap();
            assert_eq!(
                patches
                    .slice(ndarray::s![i, .., .., ..])
                    .iter()
                    .copied()
                    .collect::<Vec<u8>>(),
                planes
            );
        }
    }

    #[test]
    fn a_longer_container_gives_the_planes_of_its_image() {
        let processor = PixtralProcessor::new();
        let exact = lcg_rgb_image(64, 48, 5);
        let mut container = exact.to_rgb8().into_raw();
        container.extend_from_slice(&[0xAB; 7]);
        let longer = RgbImage::from_raw(64, 48, container).unwrap();
        let longer = DynamicImage::ImageRgb8(longer);

        assert_eq!(
            processor.planes_of(&longer).unwrap(),
            processor.planes_of(&exact).unwrap()
        );
    }

    #[test]
    fn a_longer_container_resizes_as_its_image() {
        let processor = PixtralProcessor::new();
        let exact = lcg_rgb_image(65, 48, 5);
        let mut container = exact.to_rgb8().into_raw();
        container.extend_from_slice(&[0xAB; 7]);
        let longer = RgbImage::from_raw(65, 48, container).unwrap();
        let longer = DynamicImage::ImageRgb8(longer);

        assert_eq!(
            processor.planes_of(&longer).unwrap(),
            processor.planes_of(&exact).unwrap()
        );
    }

    #[test]
    fn a_mixed_size_batch_of_solid_images_takes_the_references_values() {
        let processor = PixtralProcessor::from_preprocessor_config(&checkpoint_config());
        let small = DynamicImage::ImageRgb8(RgbImage::from_pixel(16, 16, Rgb([0; 3])));
        let large = DynamicImage::ImageRgb8(RgbImage::from_pixel(32, 32, Rgb([255; 3])));
        let result = processor.preprocess(&[&small, &large]).unwrap();
        assert_eq!(result.encoder_input.shape(), &[2, 3, 32, 32]);
        let values = result
            .encoder_input
            .as_f32()
            .into_owned()
            .into_dimensionality::<ndarray::Ix4>()
            .unwrap();
        let level_0 = [0xbfe5_68dc_u32, 0xbfe0_44b7, 0xbfbd_77d8];
        let level_255 = [0x3ff7_1542_u32, 0x4004_cae4, 0x4009_5661];
        for channel in 0..3 {
            let small_plane = values.index_axis(ndarray::Axis(0), 0);
            let small_plane = small_plane.index_axis(ndarray::Axis(0), channel);
            for ((y, x), value) in small_plane.indexed_iter() {
                let expected = if y < 16 && x < 16 {
                    level_0[channel]
                } else {
                    0
                };
                assert_eq!(
                    value.to_bits(),
                    expected,
                    "small image channel {channel} ({y}, {x})"
                );
            }
            let large_plane = values.index_axis(ndarray::Axis(0), 1);
            assert!(large_plane
                .index_axis(ndarray::Axis(0), channel)
                .iter()
                .all(|value| value.to_bits() == level_255[channel]));
        }
        let wire = result.encoder_input.write_as(EncoderDtype::BFloat16);
        let (elements, _) = wire.as_chunks::<2>();
        let zeros = elements.iter().filter(|bytes| **bytes == [0, 0]).count();
        assert_eq!(zeros, 3 * (32 * 32 - 16 * 16));
    }

    #[test]
    fn test_normalization_values() {
        let processor = PixtralProcessor::new();

        assert!((processor.image_mean[0] - 0.48145466).abs() < 1e-6);
        assert!((processor.image_mean[1] - 0.4578275).abs() < 1e-6);
        assert!((processor.image_mean[2] - 0.40821073).abs() < 1e-6);

        assert!((processor.image_std[0] - 0.26862954).abs() < 1e-6);
        assert!((processor.image_std[1] - 0.26130258).abs() < 1e-6);
        assert!((processor.image_std[2] - 0.27577711).abs() < 1e-6);
    }

    #[test]
    fn test_from_config() {
        let mut size = HashMap::new();
        size.insert("longest_edge".to_string(), 2048u32);

        let config = PreProcessorConfig {
            size: Some(size),
            patch_size: Some(PatchSize {
                height: Some(14),
                width: Some(14),
            }),
            image_mean: Some(vec![0.5, 0.5, 0.5]),
            image_std: Some(vec![0.5, 0.5, 0.5]),
            ..Default::default()
        };

        let processor = PixtralProcessor::from_preprocessor_config(&config);

        assert_eq!(processor.max_size, (2048, 2048));
        assert_eq!(processor.patch_size, 14);
        assert_eq!(processor.image_mean, [0.5, 0.5, 0.5]);
        assert_eq!(processor.image_std, [0.5, 0.5, 0.5]);
        assert_eq!(processor.norm.scale, 1.0);
        assert_eq!(processor.norm.offset, [127.5; 3]);
        assert_eq!(processor.norm.divisor, [127.5; 3]);
    }

    #[test]
    fn test_calculate_num_tokens() {
        let processor = PixtralProcessor::new();

        let tokens = processor.calculate_num_tokens(200, 150).unwrap();
        assert_eq!(tokens, 130);
    }

    #[test]
    fn an_empty_batch_is_refused_as_empty_batch() {
        let processor = PixtralProcessor::new();
        let result = processor.preprocess(&[]);
        assert!(matches!(result, Err(TransformError::EmptyBatch)));
    }

    /// The reference's fused step is `(byte - mean * 255) / (std * 255)` in `f32`, two roundings,
    /// not three; the bits are the reference processor's on solid 16x16 images.
    #[test]
    fn a_solid_image_takes_the_fused_normalize_values_of_the_reference() {
        let processor = PixtralProcessor::from_preprocessor_config(&checkpoint_config());
        for (level, bits) in [
            (0u8, [0xbfe5_68dc_u32, 0xbfe0_44b7, 0xbfbd_77d8]),
            (1, [0xbfe3_8a80, 0xbfde_58f1, 0xbfbb_a5e2]),
            (128, [0x3d9c_560e, 0x3e2c_f360, 0x3eae_0dc1]),
            (254, [0x3ff5_36e6, 0x4003_d501, 0x4008_6d66]),
            (255, [0x3ff7_1542, 0x4004_cae4, 0x4009_5661]),
        ] {
            let image = DynamicImage::ImageRgb8(RgbImage::from_pixel(16, 16, Rgb([level; 3])));
            let result = processor.preprocess(&[&image]).unwrap();
            let values = result.encoder_input.as_f32().into_owned();
            assert_eq!(values.shape(), &[1, 3, 16, 16]);
            for (channel, expected) in bits.into_iter().enumerate() {
                let plane = values.index_axis(ndarray::Axis(1), channel);
                assert!(
                    plane.iter().all(|value| value.to_bits() == expected),
                    "level {level} channel {channel}: {:#x} vs {expected:#x}",
                    plane[[0, 0, 0]].to_bits()
                );
            }
        }
    }

    /// The digests are SHA-256 of the reference's `pixel_values` bytes.
    #[test]
    fn pixels_match_the_reference_processor() {
        let processor = PixtralProcessor::from_preprocessor_config(&checkpoint_config());
        for (width, height, seed, shape, f32_digest, bf16_digest) in [
            (
                32,
                32,
                3,
                [1, 3, 32, 32],
                "70880016be918c85c1e585ceb76b771d60855cf811c32d15f1e6f8a943892bd8",
                "7cdf2d3fd07068742abd8290fc08451cba7a97a534b9d8297caa6489d1999cca",
            ),
            (
                40,
                24,
                5,
                [1, 3, 32, 48],
                "5f962d1a6bd51aa9ae791a8c5c41415604aef9e590ca9825d724b5ab43697a6d",
                "a759c0e51c20794b4cee4855232ece722b540bfa8159007d89dc0271cbc33df9",
            ),
            (
                1100,
                50,
                7,
                [1, 3, 48, 1024],
                "61e40e44f3a3ec9341cdd83be6507378fbaa15976e255079856aaaa0f38ad554",
                "fe2efb3ca17a4f269e87df85834b550e9bfc5f96968b24470617a1215c764c4c",
            ),
        ] {
            let image = lcg_rgb_image(width, height, seed);
            let result = processor.preprocess(&[&image]).unwrap();
            assert_eq!(result.encoder_input.shape(), &shape, "{width}x{height}");
            assert_eq!(
                hex(&Sha256::digest(
                    result.encoder_input.write_as(EncoderDtype::Float32)
                )),
                f32_digest,
                "{width}x{height} f32"
            );
            assert_eq!(
                hex(&Sha256::digest(
                    result.encoder_input.write_as(EncoderDtype::BFloat16)
                )),
                bf16_digest,
                "{width}x{height} bf16"
            );
        }
    }

    #[test]
    fn pixtral_one_pass_wire_matches_two_pass_across_sizes_color_types_dtypes_and_batches() {
        let default_proc = PixtralProcessor::from_preprocessor_config(&checkpoint_config());
        let mut unit_cfg = checkpoint_config();
        unit_cfg.patch_size = Some(PatchSize {
            height: Some(1),
            width: Some(1),
        });
        let unit_proc = PixtralProcessor::from_preprocessor_config(&unit_cfg);

        let assert_eq_two_pass =
            |proc: &PixtralProcessor, images: &[&DynamicImage], label: &str| {
                let two_pass = proc.preprocess(images).expect(label);
                assert!(
                    proc.preprocess_wire(images, EncoderDtype::Uint8).is_none(),
                    "{label}: uint8 stays None"
                );
                let mut dtypes = vec![EncoderDtype::BFloat16, EncoderDtype::Float32];
                if proc.f16_formula().is_some() {
                    dtypes.push(EncoderDtype::Float16);
                } else {
                    assert!(
                        proc.preprocess_wire(images, EncoderDtype::Float16)
                            .is_none(),
                        "{label}: float16 stays None without F16Formula"
                    );
                }
                for dtype in dtypes {
                    let wire_opt = proc.preprocess_wire(images, dtype);
                    assert!(
                        wire_opt.is_some(),
                        "{label} ({dtype}): served float dtype returns Some"
                    );
                    let one_pass = wire_opt.expect("checked Some above").expect(label);
                    assert!(
                        matches!(one_pass.encoder_input, EncoderInput::Wire { .. }),
                        "{label} ({dtype}): must emit Wire"
                    );
                    assert_eq!(
                        one_pass.encoder_input.shape(),
                        two_pass.encoder_input.shape(),
                        "{label} ({dtype}): shape"
                    );
                    assert_eq!(
                        one_pass.feature_token_counts, two_pass.feature_token_counts,
                        "{label} ({dtype}): tokens"
                    );
                    assert_eq!(
                        one_pass.item_sizes, two_pass.item_sizes,
                        "{label} ({dtype}): item_sizes"
                    );
                    assert_eq!(
                        format!("{:?}", one_pass.model_specific),
                        format!("{:?}", two_pass.model_specific),
                        "{label} ({dtype}): model_specific"
                    );
                    let expected = if dtype == EncoderDtype::Float16 {
                        let oracle = f16_oracle(&two_pass.encoder_input);
                        assert_eq!(
                            two_pass.encoder_input.write_as(dtype),
                            oracle,
                            "{label} ({dtype}): two-pass write_as"
                        );
                        oracle
                    } else {
                        two_pass.encoder_input.write_as(dtype)
                    };
                    assert_eq!(
                        one_pass.encoder_input.write_as(dtype),
                        expected,
                        "{label} ({dtype}): wire bytes"
                    );
                }
            };

        for (w, h) in [
            (1u32, 1u32),
            (8, 8),
            (16, 16),
            (17, 17),
            (32, 32),
            (64, 64),
            (96, 96),
            (160, 128),
            (336, 336),
            (1000, 10),
            (10, 1000),
        ] {
            let img = lcg_rgb_image(w, h, w.wrapping_mul(31) ^ h);
            assert_eq_two_pass(&default_proc, &[&img], &format!("p16 {w}x{h}"));
            assert_eq_two_pass(&unit_proc, &[&img], &format!("p1 {w}x{h}"));
        }

        let (w, h) = (32u32, 32u32);
        let variants = [
            (
                "L8",
                DynamicImage::ImageLuma8(image::GrayImage::from_fn(w, h, |x, y| {
                    image::Luma([((x * 13 + y * 7) & 0xff) as u8])
                })),
            ),
            (
                "L16",
                DynamicImage::ImageLuma16(image::ImageBuffer::from_fn(w, h, |x, y| {
                    image::Luma([((x * 997 + y * 31) & 0xffff) as u16])
                })),
            ),
            (
                "LA8",
                DynamicImage::ImageLumaA8(image::GrayAlphaImage::from_fn(w, h, |x, y| {
                    image::LumaA([((x * 17 + y) & 0xff) as u8, ((x + y * 29) & 0xff) as u8])
                })),
            ),
            (
                "LA16",
                DynamicImage::ImageLumaA16(image::ImageBuffer::from_fn(w, h, |x, y| {
                    image::LumaA([(x * 509 + y) as u16, (x + y * 733) as u16])
                })),
            ),
            ("RGB8", lcg_rgb_image(w, h, 71)),
            (
                "RGBA8",
                DynamicImage::ImageRgba8(image::RgbaImage::from_fn(w, h, |x, y| {
                    image::Rgba([x as u8, y as u8, (x ^ y) as u8, 200])
                })),
            ),
            (
                "RGB16",
                DynamicImage::ImageRgb16(image::ImageBuffer::from_fn(w, h, |x, y| {
                    Rgb([(x * 419) as u16, (y * 613) as u16, ((x + y) * 257) as u16])
                })),
            ),
            (
                "RGBA16",
                DynamicImage::ImageRgba16(image::ImageBuffer::from_fn(w, h, |x, y| {
                    image::Rgba([(x * 419) as u16, (y * 613) as u16, 1000, 65535])
                })),
            ),
        ];
        for (name, img) in &variants {
            assert_eq_two_pass(&default_proc, &[img], name);
        }

        let imgs10: Vec<DynamicImage> = (0..10).map(|i| lcg_rgb_image(80, 64, i + 1)).collect();
        let refs2: Vec<&DynamicImage> = imgs10[..2].iter().collect();
        let refs10: Vec<&DynamicImage> = imgs10.iter().collect();
        assert_eq_two_pass(&default_proc, &refs2, "batch-2 80x64");
        assert_eq_two_pass(&default_proc, &refs10, "batch-10 80x64");

        let a = lcg_rgb_image(32, 32, 1);
        let b = lcg_rgb_image(64, 64, 2);
        for dtype in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float16,
            EncoderDtype::Float32,
        ] {
            assert!(
                default_proc.preprocess_wire(&[&a, &b], dtype).is_none(),
                "mixed-size batch returns None for {dtype}"
            );
        }

        let good = lcg_rgb_image(16, 16, 3);
        let empty = DynamicImage::ImageRgb8(RgbImage::new(0, 0));
        let zero_col = DynamicImage::ImageRgb8(RgbImage::new(0, 16));
        let zero_row = DynamicImage::ImageRgb8(RgbImage::new(16, 0));
        let refusal_cases: [(&str, Vec<&DynamicImage>); 8] = [
            ("empty batch", vec![]),
            ("single 0x0", vec![&empty]),
            ("zero-column 0x16", vec![&zero_col]),
            ("zero-row 16x0", vec![&zero_row]),
            ("middle 0x0", vec![&good, &empty, &good]),
            ("trailing 0x0", vec![&good, &empty]),
            ("middle 16x0", vec![&good, &zero_row, &good]),
            ("trailing 16x0", vec![&good, &zero_row]),
        ];
        for (label, batch) in &refusal_cases {
            let expected = default_proc
                .preprocess(batch)
                .expect_err("preprocess must refuse");
            let mut dtypes = vec![EncoderDtype::BFloat16, EncoderDtype::Float32];
            if default_proc.f16_formula().is_some() {
                dtypes.push(EncoderDtype::Float16);
            } else {
                assert!(
                    default_proc
                        .preprocess_wire(batch, EncoderDtype::Float16)
                        .is_none(),
                    "{label} (float16): declined so preprocess refuses"
                );
            }
            for dtype in dtypes {
                let before = wire_road_counts();
                let got = default_proc
                    .preprocess_wire(batch, dtype)
                    .expect("same-size refusal returns Some")
                    .expect_err("preprocess_wire must refuse");
                assert_eq!(
                    wire_road_counts(),
                    before,
                    "{label} ({dtype}): refusal must not enter wire writers"
                );
                assert_eq!(
                    std::mem::discriminant(&got),
                    std::mem::discriminant(&expected),
                    "{label} ({dtype}): error variant"
                );
                assert_eq!(
                    got.to_string(),
                    expected.to_string(),
                    "{label} ({dtype}): error text"
                );
            }
        }
    }

    #[test]
    fn pixtral_wire_road_bounds_and_scratch_reuse() {
        let mut unit_cfg = checkpoint_config();
        unit_cfg.patch_size = Some(PatchSize {
            height: Some(1),
            width: Some(1),
        });
        let unit_proc = PixtralProcessor::from_preprocessor_config(&unit_cfg);
        let default_proc = PixtralProcessor::from_preprocessor_config(&checkpoint_config());

        // Lazy init: construction and non-Float16 wires must not compute the f16 verdict.
        assert!(unit_proc.f16_formula.get().is_none());
        let probe = lcg_rgb_image(16, 16, 11);
        for dtype in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float32,
            EncoderDtype::Uint8,
        ] {
            let _ = unit_proc.preprocess_wire(&[&probe], dtype);
        }
        assert!(unit_proc.f16_formula.get().is_none());

        assert_eq!(
            unit_proc.f16_formula().is_some(),
            f16c_kernel_runs(),
            "CLIP norm must select F16Formula iff runtime AVX2+F16C dispatch is active"
        );

        let delta = |before: WireRoadCounts, after: WireRoadCounts| {
            (after.direct - before.direct, after.striped - before.striped)
        };

        let mut served_dtypes = vec![EncoderDtype::BFloat16, EncoderDtype::Float32];
        if f16c_kernel_runs() {
            served_dtypes.push(EncoderDtype::Float16);
        } else {
            for (w, h) in [
                (15u32, 1u32),
                (16, 1),
                (16, 16),
                (32, 16),
                (48, 48),
                (336, 336),
            ] {
                let img = lcg_rgb_image(w, h, w * 7 + h);
                let before = wire_road_counts();
                assert!(
                    unit_proc
                        .preprocess_wire(&[&img], EncoderDtype::Float16)
                        .is_none(),
                    "f16 {w}x{h} must decline when F16Formula is unavailable"
                );
                let after = wire_road_counts();
                assert_eq!(delta(before, after), (0, 0), "f16 {w}x{h} road count");
            }
        }

        for dtype in served_dtypes {
            for (w, h, want_road) in [
                (15u32, 1u32, (1, 0)),
                (16, 1, (0, 1)),
                (48, 48, (0, 1)),
                (336, 336, (0, 1)),
            ] {
                let img = lcg_rgb_image(w, h, w ^ h);
                let two_pass_input = unit_proc.preprocess(&[&img]).unwrap().encoder_input;
                let expected = if dtype == EncoderDtype::Float16 {
                    let oracle = f16_oracle(&two_pass_input);
                    assert_eq!(
                        two_pass_input.write_as(dtype),
                        oracle,
                        "{dtype} {w}x{h} two-pass write_as"
                    );
                    oracle
                } else {
                    two_pass_input.write_as(dtype)
                };
                let before = wire_road_counts();
                let got = unit_proc
                    .preprocess_wire(&[&img], dtype)
                    .unwrap()
                    .unwrap()
                    .encoder_input
                    .write_as(dtype);
                let after = wire_road_counts();
                assert_eq!(
                    delta(before, after),
                    want_road,
                    "{dtype} {w}x{h} road selection"
                );
                assert_eq!(got, expected, "{dtype} {w}x{h} bytes");
            }
        }

        let bright = DynamicImage::ImageRgb8(RgbImage::from_pixel(256, 256, Rgb([255, 254, 253])));
        let small_dark = DynamicImage::ImageRgb8(RgbImage::from_pixel(48, 48, Rgb([1, 2, 3])));
        let odd_dark = DynamicImage::ImageRgb8(RgbImage::from_pixel(112, 80, Rgb([4, 5, 6])));
        let mut stale_dtypes = vec![EncoderDtype::BFloat16, EncoderDtype::Float32];
        if f16c_kernel_runs() {
            stale_dtypes.push(EncoderDtype::Float16);
        }
        for dtype in stale_dtypes {
            WIRE_STRIP_SCRATCH.with(|c| c.borrow_mut().clear());
            let _ = default_proc
                .preprocess_wire(&[&bright], dtype)
                .unwrap()
                .unwrap();
            let scratch_len = WIRE_STRIP_SCRATCH.with(|c| c.borrow().len());
            let want_scratch_len = if (dtype == EncoderDtype::BFloat16
                && default_proc.bf16_formula.is_some())
                || (dtype == EncoderDtype::Float32 && default_proc.f32_planes.is_some())
            {
                0
            } else {
                3 * WIRE_STRIP_PIXELS
            };
            assert_eq!(
                scratch_len, want_scratch_len,
                "{dtype} strip scratch len after 256x256 bright image"
            );
            for (label, img) in [("48x48 dark", &small_dark), ("112x80 dark", &odd_dark)] {
                let expected = default_proc
                    .preprocess(&[img])
                    .unwrap()
                    .encoder_input
                    .write_as(dtype);
                let got = default_proc
                    .preprocess_wire(&[img], dtype)
                    .unwrap()
                    .unwrap()
                    .encoder_input
                    .write_as(dtype);
                assert_eq!(got, expected, "stale scratch check {label} ({dtype})");
            }
        }

        let big_gray = DynamicImage::ImageLuma8(image::GrayImage::new(2048, 2048));
        let big_rgb = DynamicImage::ImageRgb8(RgbImage::new(2048, 2048));
        let rgb_4k = DynamicImage::ImageRgb8(RgbImage::new(3840, 2160));
        let tall_gray = DynamicImage::ImageLuma8(image::GrayImage::new(150, 1000));
        let pass_rgb = DynamicImage::ImageRgb8(RgbImage::new(512, 512));
        let pass_gray = DynamicImage::ImageLuma8(image::GrayImage::new(512, 512));
        let pass_1k_sq = DynamicImage::ImageRgb8(RgbImage::new(1024, 1024));
        let batch_10x1k: Vec<DynamicImage> = (0..10)
            .map(|_| DynamicImage::ImageRgb8(RgbImage::new(1024, 768)))
            .collect();
        let batch_10x1k_refs: Vec<&DynamicImage> = batch_10x1k.iter().collect();
        for dtype in [EncoderDtype::BFloat16, EncoderDtype::Float32] {
            let before = wire_road_counts();
            for (label, batch) in [
                ("2x 3840x2160 rgb", [&rgb_4k, &rgb_4k]),
                ("2x 150x1000 gray", [&tall_gray, &tall_gray]),
                ("2x 2048x2048 gray", [&big_gray, &big_gray]),
                ("rgb then gray 2048x2048", [&big_rgb, &big_gray]),
                ("2x 2048x2048 rgb", [&big_rgb, &big_rgb]),
                ("rgb then gray 512x512", [&pass_rgb, &pass_gray]),
            ] {
                assert!(
                    default_proc.preprocess_wire(&batch, dtype).is_none(),
                    "{label} ({dtype}) declines to two-pass"
                );
            }
            assert_eq!(delta(before, wire_road_counts()), (0, 0));

            for (label, batch) in [
                ("1x 2048x2048 gray", vec![&big_gray]),
                ("2x 512x512 rgb", vec![&pass_rgb, &pass_rgb]),
                ("10x 1024x768 rgb", batch_10x1k_refs.clone()),
                (
                    "gray 2048 then passthrough 1024 rgb",
                    vec![&big_gray, &pass_1k_sq],
                ),
            ] {
                let before = wire_road_counts();
                assert!(
                    default_proc
                        .preprocess_wire(&batch, dtype)
                        .expect("admitted one-pass")
                        .is_ok(),
                    "{label} ({dtype}) stays on one-pass road"
                );
                assert_eq!(
                    delta(before, wire_road_counts()),
                    (0, 1),
                    "{label} ({dtype}) road counter"
                );
            }
        }
    }

    #[test]
    fn pixtral_append_road_cuts_off_between_8192_and_8193_pixels() {
        let mut unit_cfg = checkpoint_config();
        unit_cfg.size = Some(HashMap::from([("longest_edge".to_string(), 16_384)]));
        unit_cfg.patch_size = Some(PatchSize {
            height: Some(1),
            width: Some(1),
        });
        let unit_proc = PixtralProcessor::from_preprocessor_config(&unit_cfg);
        let default_proc = PixtralProcessor::from_preprocessor_config(&checkpoint_config());
        let max_scratch = 3 * WIRE_STRIP_PIXELS;

        let mut cutoff_dtypes = vec![(EncoderDtype::BFloat16, 2usize), (EncoderDtype::Float32, 4)];
        if f16c_kernel_runs() {
            cutoff_dtypes.push((EncoderDtype::Float16, 2));
        }
        for (dtype, elem) in cutoff_dtypes {
            for (pixels, want_append) in [(WIRE_STRIP_PIXELS, 1usize), (WIRE_STRIP_PIXELS + 1, 0)] {
                let img = lcg_rgb_image(pixels as u32, 1, pixels as u32 ^ 0x55);
                let two_pass_input = unit_proc.preprocess(&[&img]).unwrap().encoder_input;
                let expected = if dtype == EncoderDtype::Float16 {
                    let oracle = f16_oracle(&two_pass_input);
                    assert_eq!(
                        two_pass_input.write_as(dtype),
                        oracle,
                        "{pixels}x1 ({dtype}) two-pass write_as"
                    );
                    oracle
                } else {
                    two_pass_input.write_as(dtype)
                };
                assert_eq!(
                    expected.len(),
                    3 * pixels * elem,
                    "{pixels}x1 ({dtype}) must not resize away from exact pixel boundary"
                );
                let (got, d_direct, d_striped, d_append, scratch_len, scratch_cap) =
                    std::thread::scope(|scope| {
                        scope
                            .spawn(|| {
                                let before = wire_road_counts();
                                let wire = unit_proc
                                    .preprocess_wire(&[&img], dtype)
                                    .unwrap()
                                    .unwrap()
                                    .encoder_input
                                    .write_as(dtype);
                                let after = wire_road_counts();
                                let (scratch_len, scratch_cap) = WIRE_STRIP_SCRATCH.with(|c| {
                                    let b = c.borrow();
                                    (b.len(), b.capacity())
                                });
                                (
                                    wire,
                                    after.direct - before.direct,
                                    after.striped - before.striped,
                                    after.append_striped - before.append_striped,
                                    scratch_len,
                                    scratch_cap,
                                )
                            })
                            .join()
                            .expect("cold thread")
                    });
                assert_eq!(got, expected, "{pixels}x1 ({dtype}) bytes");
                assert_eq!(d_direct, 0, "{pixels}x1 ({dtype}) direct count");
                assert_eq!(d_striped, 1, "{pixels}x1 ({dtype}) striped count");
                assert_eq!(
                    d_append, want_append,
                    "{pixels}x1 ({dtype}) append road count"
                );
                let want_scratch = if want_append == 1 {
                    max_scratch
                } else if (dtype == EncoderDtype::BFloat16 && unit_proc.bf16_formula.is_some())
                    || (dtype == EncoderDtype::Float32 && unit_proc.f32_planes.is_some())
                {
                    0
                } else {
                    max_scratch
                };
                assert_eq!(
                    scratch_len, want_scratch,
                    "{pixels}x1 ({dtype}) cold-thread scratch len"
                );
                assert_eq!(
                    scratch_cap, want_scratch,
                    "{pixels}x1 ({dtype}) cold-thread scratch capacity"
                );
                assert!(
                    scratch_cap <= max_scratch,
                    "{pixels}x1 ({dtype}) scratch capacity {scratch_cap} > {max_scratch}"
                );
            }
        }

        std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    for (w, h) in [
                        (32u32, 48u32),
                        (64, 48),
                        (80, 64),
                        (96, 80),
                        (128, 64),
                    ] {
                        let img = lcg_rgb_image(w, h, w * 31 + h);
                        let _ = default_proc
                            .preprocess_wire(&[&img], EncoderDtype::Float32)
                            .unwrap()
                            .unwrap();
                        let (len, cap) = WIRE_STRIP_SCRATCH.with(|c| {
                            let b = c.borrow();
                            (b.len(), b.capacity())
                        });
                        assert_eq!(len, 3 * w as usize * h as usize, "{w}x{h} scratch len");
                        assert!(
                            cap <= max_scratch,
                            "{w}x{h} sequential growth retained scratch capacity {cap} > {max_scratch}"
                        );
                    }
                })
                .join()
                .expect("sequential growth thread");
        });
    }

    fn f32_fused_runs() -> bool {
        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        {
            std::arch::is_x86_feature_detected!("avx2")
        }
        #[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
        {
            false
        }
    }

    fn f32_planes_from_table(
        norm: &PixelNorm,
        table: &[[f32; 256]; 3],
    ) -> Option<F32PlanesFormula> {
        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        {
            F32Formula::for_table(norm, table).map(F32PlanesFormula)
        }
        #[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
        {
            let _ = (norm, table);
            None
        }
    }

    #[test]
    fn pixtral_f32_fused_planes_matches_reference_at_every_byte_lane_and_tail() {
        let ref_planes = |rgb: &[u8], norm: &PixelNorm| -> Vec<u8> {
            let pixels = rgb.len() / 3;
            let mut out = vec![0u8; pixels * 3 * 4];
            for c in 0..3 {
                let plane = &mut out[c * pixels * 4..(c + 1) * pixels * 4];
                for (i, px) in rgb.as_chunks::<3>().0.iter().enumerate() {
                    let v = (f32::from(px[c]) * norm.scale - norm.offset[c]) / norm.divisor[c];
                    plane[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            out
        };

        let clip_cfg = checkpoint_config();
        let mut scaled_cfg = checkpoint_config();
        scaled_cfg.do_normalize = Some(false);
        scaled_cfg.rescale_factor = Some(0.5 / 255.0);
        let mut no_norm_cfg = checkpoint_config();
        no_norm_cfg.do_normalize = Some(false);
        let mut scaled_norm_cfg = checkpoint_config();
        scaled_norm_cfg.rescale_factor = Some(0.3 / 255.0);
        let mut half_mean_cfg = checkpoint_config();
        half_mean_cfg.image_mean = Some(vec![0.5, 0.5, 0.5]);
        half_mean_cfg.image_std = Some(vec![0.5, 0.5, 0.5]);

        let clip_norm = pixel_norm(&clip_cfg, DEFAULT_IMAGE_MEAN, DEFAULT_IMAGE_STD, 1);
        let scaled_norm = pixel_norm(&scaled_cfg, DEFAULT_IMAGE_MEAN, DEFAULT_IMAGE_STD, 1);
        let default_clip_norm = pixel_norm(
            &PreProcessorConfig::default(),
            DEFAULT_IMAGE_MEAN,
            DEFAULT_IMAGE_STD,
            1,
        );
        let no_norm_1_255 = pixel_norm(&no_norm_cfg, DEFAULT_IMAGE_MEAN, DEFAULT_IMAGE_STD, 1);
        let clip_scaled_03_255 =
            pixel_norm(&scaled_norm_cfg, DEFAULT_IMAGE_MEAN, DEFAULT_IMAGE_STD, 1);
        let half_mean_std = pixel_norm(&half_mean_cfg, DEFAULT_IMAGE_MEAN, DEFAULT_IMAGE_STD, 1);
        let non_unit_nonzero_offset = PixelNorm {
            scale: 0.3_f32,
            offset: DEFAULT_IMAGE_MEAN.map(|v| (v * 255.0) as f32),
            divisor: DEFAULT_IMAGE_STD.map(|v| v as f32),
            channel_block: 1,
        };
        assert_ne!(
            scaled_norm.scale, 1.0,
            "scaled_cfg must exercise non-unit scale"
        );

        let has_avx2 = f32_fused_runs();
        let want_fused = usize::from(has_avx2);

        for (label, norm) in [
            ("clip_unit_scale", clip_norm),
            ("non_unit_scale", scaled_norm),
            ("default_clip", default_clip_norm),
            ("no_normalize_1_255", no_norm_1_255),
            ("clip_scaled_03_255", clip_scaled_03_255),
            ("half_mean_std", half_mean_std),
            ("non_unit_scale_nonzero_offset", non_unit_nonzero_offset),
        ] {
            let table = norm.table_f32();
            let formula = f32_planes_from_table(&norm, &table);
            assert_eq!(
                formula.is_some(),
                has_avx2,
                "{label}: reproducing verdict must match AVX2 availability"
            );

            // Every lane position 0..16 with distinct per-channel values across all 256 bytes.
            for shift in 0..16usize {
                let pixels = 256 + shift;
                let mut rgb = Vec::with_capacity(pixels * 3);
                for i in 0..pixels {
                    let v = ((i + 256 - shift) & 0xff) as u8;
                    rgb.extend_from_slice(&[v, v ^ 0x55, 255u8.wrapping_sub(v)]);
                }
                let expected = ref_planes(&rgb, &norm);
                if let Some(f) = formula {
                    let before_blocks = wire_road_counts().f32_avx2_blocks;
                    let mut got = vec![0xA5u8; expected.len()];
                    f.write_planes(&mut got, &rgb);
                    assert_eq!(
                        wire_road_counts().f32_avx2_blocks - before_blocks,
                        pixels / 16,
                        "{label}: AVX2 block count for lane shift {shift}"
                    );
                    assert_eq!(got, expected, "{label}: lane shift {shift}");
                }
                #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
                {
                    let before_blocks = wire_road_counts().f32_avx2_blocks;
                    let mut scalar = vec![0xA5u8; expected.len()];
                    write_f32_planes_scalar(
                        &mut scalar,
                        &rgb,
                        norm.scale,
                        norm.offset,
                        norm.divisor,
                    );
                    assert_eq!(
                        wire_road_counts().f32_avx2_blocks,
                        before_blocks,
                        "{label}: plain writer must not count AVX2 blocks (shift {shift})"
                    );
                    assert_eq!(scalar, expected, "{label}: scalar lane shift {shift}");
                }
            }

            // Every tail remainder 0..16 across 0..=33, plus the 48-pixel boundary.
            for pixels in (0..=33usize).chain([47, 48, 49]) {
                let mut rgb = Vec::with_capacity(pixels * 3);
                for i in 0..pixels {
                    let v = ((i * 29 + 7) & 0xff) as u8;
                    rgb.extend_from_slice(&[v, v.wrapping_mul(3).wrapping_add(11), 255 - v]);
                }
                let expected = ref_planes(&rgb, &norm);
                if let Some(f) = formula {
                    let mut got = vec![0xA5u8; expected.len()];
                    f.write_planes(&mut got, &rgb);
                    assert_eq!(got, expected, "{label}: pixels={pixels}");
                }
            }

            // One-field-at-a-time guard rejections with each mutated norm's own `table_f32()`.
            if has_avx2 {
                let mut bad_table = table;
                bad_table[1][127] = f32::from_bits(bad_table[1][127].to_bits() ^ 1);
                assert!(
                    f32_planes_from_table(&norm, &bad_table).is_none(),
                    "{label}: 1-ULP table mismatch must decline"
                );

                for (tag, bad_s) in [("NaN", f32::NAN), ("inf", f32::INFINITY)] {
                    let mut bad_scale = norm;
                    bad_scale.scale = bad_s;
                    assert!(
                        f32_planes_from_table(&bad_scale, &bad_scale.table_f32()).is_none(),
                        "{label}: non-finite scale ({tag}) must decline"
                    );
                }

                for ch in 0..3 {
                    let mut bad_off = norm;
                    bad_off.offset[ch] = f32::INFINITY;
                    assert!(
                        f32_planes_from_table(&bad_off, &bad_off.table_f32()).is_none(),
                        "{label} ch={ch}: non-finite offset must decline"
                    );

                    let mut bad_div_zero = norm;
                    bad_div_zero.divisor[ch] = 0.0;
                    assert!(
                        f32_planes_from_table(&bad_div_zero, &bad_div_zero.table_f32()).is_none(),
                        "{label} ch={ch}: zero divisor must decline"
                    );

                    let mut bad_div_nan = norm;
                    bad_div_nan.divisor[ch] = f32::NAN;
                    assert!(
                        f32_planes_from_table(&bad_div_nan, &bad_div_nan.table_f32()).is_none(),
                        "{label} ch={ch}: NaN divisor must decline"
                    );
                }
            }
        }

        // Exercise `scale != 1.0` end-to-end through `PixtralProcessor::preprocess_wire`.
        scaled_cfg.patch_size = Some(PatchSize {
            height: Some(1),
            width: Some(1),
        });
        let scaled_proc = PixtralProcessor::from_preprocessor_config(&scaled_cfg);
        let scaled_img = lcg_rgb_image(161, 145, 59);
        let before = wire_road_counts();
        let scaled_got = scaled_proc
            .preprocess_wire(&[&scaled_img], EncoderDtype::Float32)
            .expect("non-unit-scale f32 one-pass")
            .expect("non-unit-scale f32 ok")
            .encoder_input
            .write_as(EncoderDtype::Float32);
        assert_eq!(
            wire_road_counts().f32_fused - before.f32_fused,
            want_fused,
            "non-unit-scale preprocess_wire road count"
        );
        assert_eq!(
            scaled_got,
            scaled_proc
                .preprocess(&[&scaled_img])
                .expect("non-unit-scale two-pass")
                .encoder_input
                .write_as(EncoderDtype::Float32),
            "non-unit-scale preprocess_wire bytes"
        );
    }

    #[test]
    fn pixtral_f32_fused_road_selection_and_fallbacks() {
        let mut unit_cfg = checkpoint_config();
        unit_cfg.size = Some(HashMap::from([("longest_edge".to_string(), 16_384)]));
        unit_cfg.patch_size = Some(PatchSize {
            height: Some(1),
            width: Some(1),
        });
        let unit_proc = PixtralProcessor::from_preprocessor_config(&unit_cfg);
        let default_proc = PixtralProcessor::from_preprocessor_config(&checkpoint_config());
        let want_fused = usize::from(f32_fused_runs());

        let big = lcg_rgb_image(336, 336, 17);
        let before = wire_road_counts();
        let got = default_proc
            .preprocess_wire(&[&big], EncoderDtype::Float32)
            .expect("f32 one-pass")
            .expect("f32 ok")
            .encoder_input
            .write_as(EncoderDtype::Float32);
        let after = wire_road_counts();
        assert_eq!(after.f32_fused - before.f32_fused, want_fused);
        assert_eq!(
            got,
            default_proc
                .preprocess(&[&big])
                .expect("two-pass")
                .encoder_input
                .write_as(EncoderDtype::Float32)
        );

        // Threshold 1: exact `WIRE_STRIP_PIXELS` (8,192x1) stays on append; +1 (8,193x1) enters fused.
        let at_strip = lcg_rgb_image(WIRE_STRIP_PIXELS as u32, 1, 21);
        let before = wire_road_counts();
        let _ = unit_proc
            .preprocess_wire(&[&at_strip], EncoderDtype::Float32)
            .expect("f32 at strip")
            .expect("ok");
        assert_eq!(
            wire_road_counts().f32_fused - before.f32_fused,
            0,
            "8192x1 must stay on append road"
        );
        assert_eq!(
            wire_road_counts().f32_avx2_blocks - before.f32_avx2_blocks,
            0,
            "8192x1 must process 0 AVX2 fused blocks"
        );

        let over_strip = lcg_rgb_image((WIRE_STRIP_PIXELS + 1) as u32, 1, 23);
        let before = wire_road_counts();
        let got_over = unit_proc
            .preprocess_wire(&[&over_strip], EncoderDtype::Float32)
            .expect("f32 over strip")
            .expect("ok")
            .encoder_input
            .write_as(EncoderDtype::Float32);
        let after = wire_road_counts();
        assert_eq!(
            after.f32_fused - before.f32_fused,
            want_fused,
            "8193x1 must enter pooled f32_fused road"
        );
        assert_eq!(
            after.f32_avx2_blocks - before.f32_avx2_blocks,
            if f32_fused_runs() { 512 } else { 0 },
            "8193x1 must run 512 AVX2 16-pixel blocks when runtime AVX2 dispatch is active"
        );
        assert_eq!(
            got_over,
            unit_proc
                .preprocess(&[&over_strip])
                .expect("two-pass over strip")
                .encoder_input
                .write_as(EncoderDtype::Float32),
            "8193x1 bytes"
        );

        // Threshold 2: `total < APPEND_WIRE_MAX_BYTES` with `plane <= WIRE_STRIP_PIXELS`.
        // 5 * 4,369 * 12 = 262,140 B (< 256 KiB); 6 * 3,641 * 12 = 262,152 B (>= 256 KiB).
        let under_cap = lcg_rgb_image(4_369, 1, 27);
        let before = wire_road_counts();
        let _ = unit_proc
            .preprocess_wire(&[&under_cap; 5], EncoderDtype::Float32)
            .expect("f32 under 256 KiB")
            .expect("ok");
        assert_eq!(
            wire_road_counts().f32_fused - before.f32_fused,
            0,
            "262,140 B batch must stay on append road"
        );

        let at_cap = lcg_rgb_image(3_641, 1, 29);
        let before = wire_road_counts();
        let got_cap = unit_proc
            .preprocess_wire(&[&at_cap; 6], EncoderDtype::Float32)
            .expect("f32 over 256 KiB")
            .expect("ok")
            .encoder_input
            .write_as(EncoderDtype::Float32);
        assert_eq!(
            wire_road_counts().f32_fused - before.f32_fused,
            want_fused,
            "262,152 B batch must enter pooled f32_fused road"
        );
        assert_eq!(
            got_cap,
            unit_proc
                .preprocess(&[&at_cap; 6])
                .expect("two-pass over 256 KiB")
                .encoder_input
                .write_as(EncoderDtype::Float32),
            "262,152 B batch bytes"
        );

        // Multi-image same-size batch exercises the trailing-images loop with odd width tail.
        let b1 = lcg_rgb_image(161, 145, 31);
        let b2 = lcg_rgb_image(161, 145, 37);
        let before = wire_road_counts();
        let got_batch = unit_proc
            .preprocess_wire(&[&b1, &b2], EncoderDtype::Float32)
            .expect("batch f32")
            .expect("ok")
            .encoder_input
            .write_as(EncoderDtype::Float32);
        assert_eq!(wire_road_counts().f32_fused - before.f32_fused, want_fused);
        assert_eq!(
            got_batch,
            unit_proc
                .preprocess(&[&b1, &b2])
                .expect("two-pass batch")
                .encoder_input
                .write_as(EncoderDtype::Float32)
        );

        // Non-Float32 wires, small append Float32 images, and MistralCommon must not enter f32_fused.
        for dtype in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float16,
            EncoderDtype::Uint8,
        ] {
            let before = wire_road_counts();
            let _ = default_proc.preprocess_wire(&[&big], dtype);
            assert_eq!(
                wire_road_counts().f32_fused - before.f32_fused,
                0,
                "{dtype} must not enter f32_fused"
            );
        }
        for (label, img) in [
            ("48x48", lcg_rgb_image(48, 48, 41)),
            ("15x1", lcg_rgb_image(15, 1, 43)),
        ] {
            let before = wire_road_counts();
            let _ = unit_proc.preprocess_wire(&[&img], EncoderDtype::Float32);
            assert_eq!(
                wire_road_counts().f32_fused - before.f32_fused,
                0,
                "{label} must not enter f32_fused"
            );
        }
        let mut mistral_cfg = checkpoint_config();
        mistral_cfg.image_processor_type = Some(MISTRAL_COMMON_IMAGE_PROCESSOR_TYPE.to_string());
        let mistral_proc = PixtralProcessor::from_preprocessor_config(&mistral_cfg);
        let before = wire_road_counts();
        assert!(mistral_proc
            .preprocess_wire(&[&big], EncoderDtype::Float32)
            .is_none());
        assert_eq!(
            wire_road_counts().f32_fused - before.f32_fused,
            0,
            "MistralCommon must not enter f32_fused"
        );

        // Zero divisor declines `F32PlanesFormula` and falls back to `write_wire_images_striped`.
        let mut zero_std_cfg = checkpoint_config();
        zero_std_cfg.image_std = Some(vec![0.0, 0.26130258, 0.27577711]);
        let zero_std_proc = PixtralProcessor::from_preprocessor_config(&zero_std_cfg);
        assert!(zero_std_proc.f32_planes.is_none());
        let before = wire_road_counts();
        let fallback_got = zero_std_proc
            .preprocess_wire(&[&big], EncoderDtype::Float32)
            .expect("fallback f32")
            .expect("ok")
            .encoder_input
            .write_as(EncoderDtype::Float32);
        let after = wire_road_counts();
        assert_eq!(after.f32_fused - before.f32_fused, 0);
        assert_eq!(after.striped - before.striped, 1);
        assert_eq!(
            fallback_got,
            zero_std_proc
                .preprocess(&[&big])
                .expect("two-pass zero-std")
                .encoder_input
                .write_as(EncoderDtype::Float32)
        );
    }

    #[test]
    fn pixtral_f32_fused_overwrites_dirty_pool_buffer_completely() {
        static DIRTY_F32_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        let mut unit_cfg = checkpoint_config();
        unit_cfg.patch_size = Some(PatchSize {
            height: Some(1),
            width: Some(1),
        });
        let unit_proc = PixtralProcessor::from_preprocessor_config(&unit_cfg);
        let b1 = lcg_rgb_image(161, 145, 73);
        let b2 = lcg_rgb_image(161, 145, 79);
        let expected1 = unit_proc
            .preprocess(&[&b1])
            .expect("single two-pass reference")
            .encoder_input
            .write_as(EncoderDtype::Float32);
        let expected2 = unit_proc
            .preprocess(&[&b1, &b2])
            .expect("batch two-pass reference")
            .encoder_input
            .write_as(EncoderDtype::Float32);
        let want_fused = usize::from(f32_fused_runs());

        buffer_pool::with_pool(&DIRTY_F32_POOL, || {
            let _ = DIRTY_F32_POOL.trim_if_quiet() + DIRTY_F32_POOL.trim_if_quiet();

            // Single 161x145 wire is 280,140 B -> 512 KiB class; assert pool pop and pointer reuse.
            let seeded1 = vec![0xA5u8; 1usize << 19];
            let ptr1 = seeded1.as_ptr();
            buffer_pool::recycle(seeded1);
            let before = wire_road_counts();
            let out1 = unit_proc
                .preprocess_wire(&[&b1], EncoderDtype::Float32)
                .expect("dirty-pool single f32")
                .expect("ok");
            assert_eq!(wire_road_counts().f32_fused - before.f32_fused, want_fused);
            assert_eq!(
                DIRTY_F32_POOL.held(),
                0,
                "single wire must pop seeded 512 KiB buffer"
            );
            let got1 = out1
                .encoder_input
                .into_bytes_as(EncoderDtype::Float32)
                .expect("single f32 bytes");
            assert_eq!(
                got1.as_ptr(),
                ptr1,
                "single wire must reuse seeded dirty 512 KiB allocation"
            );
            assert_eq!(got1, expected1);
            drop(got1);

            // 2-image 161x145 batch wire is 560,280 B -> 1 MiB class; assert pop and pointer reuse.
            let _ = DIRTY_F32_POOL.trim_if_quiet() + DIRTY_F32_POOL.trim_if_quiet();
            let seeded2 = vec![0xA5u8; 1usize << 20];
            let ptr2 = seeded2.as_ptr();
            buffer_pool::recycle(seeded2);
            let before = wire_road_counts();
            let out2 = unit_proc
                .preprocess_wire(&[&b1, &b2], EncoderDtype::Float32)
                .expect("dirty-pool batch f32")
                .expect("ok");
            assert_eq!(wire_road_counts().f32_fused - before.f32_fused, want_fused);
            assert_eq!(
                DIRTY_F32_POOL.held(),
                0,
                "batch wire must pop seeded 1 MiB buffer"
            );
            let got2 = out2
                .encoder_input
                .into_bytes_as(EncoderDtype::Float32)
                .expect("batch f32 bytes");
            assert_eq!(
                got2.as_ptr(),
                ptr2,
                "batch wire must reuse seeded dirty 1 MiB allocation"
            );
            assert_eq!(got2, expected2);
            drop(got2);

            let _ = DIRTY_F32_POOL.trim_if_quiet() + DIRTY_F32_POOL.trim_if_quiet();
            assert_eq!(DIRTY_F32_POOL.held(), 0);
        });
    }

    #[test]
    fn pixtral_wire_refuses_unrepresentable_layout_before_resize() {
        let cfg = PreProcessorConfig {
            patch_size: Some(PatchSize {
                height: Some(1 << 30),
                width: Some(1 << 30),
            }),
            ..Default::default()
        };
        let proc = PixtralProcessor::from_preprocessor_config(&cfg);
        let default_proc = PixtralProcessor::from_preprocessor_config(&checkpoint_config());
        let img = DynamicImage::ImageRgb8(RgbImage::new(1, 1));
        let empty = DynamicImage::ImageRgb8(RgbImage::new(16, 0));
        let before = wire_road_counts();

        let refused_cases: [(&str, Vec<&DynamicImage>, EncoderDtype); 5] = [
            ("1x 1x1 f32 (12 EiB)", vec![&img], EncoderDtype::Float32),
            (
                "2x 1x1 bf16 (12 EiB)",
                vec![&img, &img],
                EncoderDtype::BFloat16,
            ),
            (
                "2x 1x1 f32 (24 EiB)",
                vec![&img, &img],
                EncoderDtype::Float32,
            ),
            (
                "3x 1x1 bf16 (18 EiB)",
                vec![&img, &img, &img],
                EncoderDtype::BFloat16,
            ),
            (
                "3x 1x1 f32 (36 EiB)",
                vec![&img, &img, &img],
                EncoderDtype::Float32,
            ),
        ];
        for (label, batch, dtype) in &refused_cases {
            let err = proc
                .preprocess_wire(batch, *dtype)
                .expect("overflowing wire returns Some")
                .expect_err("overflowing wire is refused");
            assert!(
                matches!(err, TransformError::ReserveRefused(_)),
                "{label}: expected ReserveRefused, got {err:?}"
            );
        }

        assert!(
            proc.preprocess_wire(&[&img, &img, &img], EncoderDtype::Uint8)
                .is_none(),
            "3x 1x1 (uint8) stays declined to main's road"
        );
        if proc.f16_formula().is_some() {
            for (label, batch) in [
                ("2x 1x1 f16 (12 EiB)", vec![&img, &img]),
                ("3x 1x1 f16 (18 EiB)", vec![&img, &img, &img]),
            ] {
                let err = proc
                    .preprocess_wire(&batch, EncoderDtype::Float16)
                    .expect("overflowing f16 wire returns Some")
                    .expect_err("overflowing f16 wire is refused");
                assert!(
                    matches!(err, TransformError::ReserveRefused(_)),
                    "{label}: expected ReserveRefused, got {err:?}"
                );
            }
        } else {
            assert!(
                proc.preprocess_wire(&[&img, &img, &img], EncoderDtype::Float16)
                    .is_none(),
                "3x 1x1 (float16) declines without F16Formula"
            );
        }

        for dtype in [EncoderDtype::Float32, EncoderDtype::Float16] {
            if dtype == EncoderDtype::Float16 && proc.f16_formula().is_none() {
                continue;
            }
            let empty_err = proc
                .preprocess_wire(&[&empty], dtype)
                .expect("empty image returns Some")
                .expect_err("empty image is refused");
            assert!(
                matches!(empty_err, TransformError::ShapeError(_)),
                "empty image ({dtype}) keeps ShapeError ahead of layout check, got {empty_err:?}"
            );
        }

        for dtype in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float32,
            EncoderDtype::Float16,
        ] {
            assert!(
                default_proc.preprocess_wire(&[&img, &img], dtype).is_none(),
                "representable resizing batch [1x1, 1x1] ({dtype}) still declines via tail guard"
            );
        }

        assert_eq!(wire_road_counts(), before, "refusals enter no wire road");
    }

    /// A non-reproducing `float16` norm declines one-pass `Float16` on both FMA and non-FMA hosts.
    #[test]
    fn pixtral_non_reproducing_norm_declines_float16_one_pass() {
        let cfg = PreProcessorConfig {
            image_mean: Some(vec![0.51, 0.51, 0.51]),
            image_std: Some(vec![0.003, 0.003, 0.003]),
            ..checkpoint_config()
        };
        let proc = PixtralProcessor::from_preprocessor_config(&cfg);
        assert!(
            proc.f16_formula().is_none(),
            "non-reproducing norm must decline F16Formula"
        );
        let img = lcg_rgb_image(32, 32, 99);
        assert!(
            proc.preprocess_wire(&[&img], EncoderDtype::Float16)
                .is_none(),
            "non-reproducing norm must decline one-pass Float16"
        );
        let two_pass = proc.preprocess(&[&img]).unwrap();
        let got = two_pass.encoder_input.write_as(EncoderDtype::Float16);
        let EncoderInput::U8 { patches, norm } = &two_pass.encoder_input else {
            panic!("expected EncoderInput::U8");
        };
        let table = norm.table_f32().map(|ch| ch.map(f32_to_f16_bits));
        let std_patches = patches.as_standard_layout();
        let mut want = vec![0xA5u8; got.len()];
        crate::pixel_convert::write_u16(
            &mut want,
            std_patches.as_slice().unwrap(),
            norm.channel_block,
            &table,
        );
        assert_eq!(got, want, "non-reproducing norm keeps scalar f16 bytes");
    }

    #[test]
    fn mistral_common_refuses_unrepresentable_f32_layout_before_resize() {
        let img = DynamicImage::ImageRgb8(RgbImage::new(1, 1));
        let empty = DynamicImage::ImageRgb8(RgbImage::new(16, 0));

        for (label, dim) in [
            ("1 << 30 exceeds isize::MAX (12 EiB)", 1u32 << 30),
            ("1 << 29 exceeds physical RAM (3 EiB)", 1u32 << 29),
        ] {
            let tekken = format!(
                r#"{{"image": {{"image_patch_size": {dim}, "max_image_size": {dim}, "spatial_merge_size": 1}}}}"#
            );
            let (_config, pp) = crate::mistral3_config_from_tekken_json(&tekken)
                .expect("tekken parses")
                .expect("image block present");
            let proc = PixtralProcessor::from_preprocessor_config(&pp)
                .with_patch_merge(1)
                .expect("patch fits max_size");
            proc.validate().expect("positive patch size");

            for batch in [vec![&img], vec![&img, &img]] {
                let err = proc
                    .preprocess(&batch)
                    .expect_err("unallocatable f32 tensor must be refused");
                assert!(
                    matches!(err, TransformError::ReserveRefused(_)),
                    "{label} (batch {}): expected ReserveRefused, got {err:?}",
                    batch.len()
                );
            }

            let empty_err = proc
                .preprocess(&[&empty])
                .expect_err("empty image must be refused");
            assert!(
                matches!(empty_err, TransformError::ShapeError(_)),
                "{label}: empty image keeps ShapeError ahead of layout check, got {empty_err:?}"
            );
        }
    }

    #[test]
    fn mistral_common_honors_rescale_and_normalize_overrides_while_keeping_default_bit_exact() {
        let base_config =
            |do_rescale: Option<bool>, rescale_factor: Option<f64>, do_normalize: Option<bool>| {
                PreProcessorConfig {
                    image_processor_type: Some(MISTRAL_COMMON_IMAGE_PROCESSOR_TYPE.to_string()),
                    do_rescale,
                    rescale_factor,
                    do_normalize,
                    image_mean: Some(DEFAULT_IMAGE_MEAN.to_vec()),
                    image_std: Some(DEFAULT_IMAGE_STD.to_vec()),
                    size: Some(HashMap::from([("longest_edge".to_string(), 112)])),
                    patch_size: Some(PatchSize {
                        height: Some(14),
                        width: Some(14),
                    }),
                    ..Default::default()
                }
            };

        let mean = [
            DEFAULT_IMAGE_MEAN[0] as f32,
            DEFAULT_IMAGE_MEAN[1] as f32,
            DEFAULT_IMAGE_MEAN[2] as f32,
        ];
        let std = [
            DEFAULT_IMAGE_STD[0] as f32,
            DEFAULT_IMAGE_STD[1] as f32,
            DEFAULT_IMAGE_STD[2] as f32,
        ];

        // Identity (28x28 -> 28x28), exact 2x downscale (224x224 -> 112x112), and zoom (20x20 -> 28x28).
        let images = [
            ("identity", lcg_rgb_image(28, 28, 5)),
            ("area_fast", lcg_rgb_image(224, 224, 11)),
            ("zoom", lcg_rgb_image(20, 20, 17)),
        ];

        let raw_proc = PixtralProcessor::from_preprocessor_config(&base_config(
            Some(false),
            None,
            Some(false),
        ));
        let div255_only =
            PixtralProcessor::from_preprocessor_config(&base_config(Some(true), None, Some(false)));
        let no_rescale_norm =
            PixtralProcessor::from_preprocessor_config(&base_config(Some(false), None, Some(true)));
        let custom_rescale_only = PixtralProcessor::from_preprocessor_config(&base_config(
            Some(true),
            Some(0.5),
            Some(false),
        ));
        let custom_rescale_norm = PixtralProcessor::from_preprocessor_config(&base_config(
            Some(true),
            Some(0.5),
            Some(true),
        ));
        let default_implicit =
            PixtralProcessor::from_preprocessor_config(&base_config(None, None, None));
        let default_explicit = PixtralProcessor::from_preprocessor_config(&base_config(
            Some(true),
            Some(1.0 / 255.0),
            Some(true),
        ));

        for (label, image) in &images {
            let raw = raw_proc.preprocess(&[image]).unwrap();
            let raw_vals = raw.encoder_input.as_f32();
            let (h, w) = (raw_vals.shape()[2], raw_vals.shape()[3]);

            // Identity path preserves exact u8 byte values as f32 when both are off.
            if *label == "identity" {
                let rgb = image.to_rgb8();
                for y in 0..h {
                    for x in 0..w {
                        let px = rgb.get_pixel(x as u32, y as u32).0;
                        for ch in 0..3 {
                            assert_eq!(
                                raw_vals[[0, ch, y, x]].to_bits(),
                                f32::from(px[ch]).to_bits(),
                                "identity raw pixel ({x},{y},{ch})"
                            );
                        }
                    }
                }
            }

            let div255 = div255_only.preprocess(&[image]).unwrap();
            let no_rescale = no_rescale_norm.preprocess(&[image]).unwrap();
            let mul_only = custom_rescale_only.preprocess(&[image]).unwrap();
            let mul_norm = custom_rescale_norm.preprocess(&[image]).unwrap();
            let def_imp = default_implicit.preprocess(&[image]).unwrap();
            let def_exp = default_explicit.preprocess(&[image]).unwrap();

            let div255_vals = div255.encoder_input.as_f32();
            let no_rescale_vals = no_rescale.encoder_input.as_f32();
            let mul_only_vals = mul_only.encoder_input.as_f32();
            let mul_norm_vals = mul_norm.encoder_input.as_f32();
            let def_imp_vals = def_imp.encoder_input.as_f32();
            let def_exp_vals = def_exp.encoder_input.as_f32();

            for ch in 0..3 {
                for y in 0..h {
                    for x in 0..w {
                        let idx = [0, ch, y, x];
                        let px = raw_vals[idx];
                        assert_eq!(
                            div255_vals[idx].to_bits(),
                            (px / 255.0_f32).to_bits(),
                            "{label}: do_normalize=false keeps exact px / 255.0"
                        );
                        assert_eq!(
                            no_rescale_vals[idx].to_bits(),
                            ((px - mean[ch]) / std[ch]).to_bits(),
                            "{label}: do_rescale=false skips /255 before normalize"
                        );
                        assert_eq!(
                            mul_only_vals[idx].to_bits(),
                            (px * 0.5_f32).to_bits(),
                            "{label}: custom rescale_factor=0.5 with do_normalize=false"
                        );
                        assert_eq!(
                            mul_norm_vals[idx].to_bits(),
                            (((px * 0.5_f32) - mean[ch]) / std[ch]).to_bits(),
                            "{label}: custom rescale_factor=0.5 with do_normalize=true"
                        );
                        let expected_default = ((px / 255.0_f32) - mean[ch]) / std[ch];
                        assert_eq!(
                            def_imp_vals[idx].to_bits(),
                            expected_default.to_bits(),
                            "{label}: implicit default stays bit-exact"
                        );
                        assert_eq!(
                            def_exp_vals[idx].to_bits(),
                            expected_default.to_bits(),
                            "{label}: explicit 1/255 default stays bit-exact"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn mistral_common_validate_rejects_non_finite_active_rescale_factors() {
        let cfg = |do_rescale: bool, rescale_factor: f64, do_normalize: bool| PreProcessorConfig {
            image_processor_type: Some(MISTRAL_COMMON_IMAGE_PROCESSOR_TYPE.to_string()),
            do_rescale: Some(do_rescale),
            rescale_factor: Some(rescale_factor),
            do_normalize: Some(do_normalize),
            image_mean: Some(DEFAULT_IMAGE_MEAN.to_vec()),
            image_std: Some(DEFAULT_IMAGE_STD.to_vec()),
            size: Some(HashMap::from([("longest_edge".to_string(), 1540)])),
            patch_size: Some(PatchSize {
                height: Some(14),
                width: Some(14),
            }),
            ..Default::default()
        };

        for (label, factor, do_normalize) in [
            ("NaN", f64::NAN, false),
            ("+inf", f64::INFINITY, false),
            ("-inf", f64::NEG_INFINITY, true),
            ("1e39 narrows to f32::INFINITY", 1e39, true),
            ("2e36 overflows 255 * factor in f32", 2e36, false),
            ("-2e36 overflows 255 * factor in f32", -2e36, false),
            ("1e36 overflows (255 * factor - mean) / std", 1e36, true),
        ] {
            let proc = PixtralProcessor::from_preprocessor_config(&cfg(true, factor, do_normalize));
            let err = proc
                .validate()
                .expect_err("non-finite active rescale must be refused");
            assert!(
                matches!(err, TransformError::ShapeError(_)),
                "{label}: expected ShapeError, got {err:?}"
            );
        }

        let inactive = PixtralProcessor::from_preprocessor_config(&cfg(false, 1e39, true));
        inactive
            .validate()
            .expect("inactive rescale_factor with do_rescale=false must pass");

        let finite = PixtralProcessor::from_preprocessor_config(&cfg(true, 0.5, true));
        finite
            .validate()
            .expect("finite active rescale_factor must pass");
    }

    /// 7x1 -> 2x1 white under `INTER_AREA` `f32` rounds one ULP above `255.0`, overflowing
    /// `rescale_factor = f32::MAX / 255.0`; both `validate()` and `preprocess()` must reject it.
    #[test]
    fn mistral_common_rejects_non_finite_sample_after_area_interpolation() {
        let cfg = PreProcessorConfig {
            image_processor_type: Some(MISTRAL_COMMON_IMAGE_PROCESSOR_TYPE.to_string()),
            do_rescale: Some(true),
            rescale_factor: Some(f64::from(f32::MAX / 255.0_f32)),
            do_normalize: Some(false),
            size: Some(HashMap::from([("longest_edge".to_string(), 2)])),
            patch_size: Some(PatchSize {
                height: Some(1),
                width: Some(1),
            }),
            ..Default::default()
        };
        let proc = PixtralProcessor::from_preprocessor_config(&cfg);
        assert!(
            matches!(proc.validate(), Err(TransformError::ShapeError(_))),
            "validate must refuse f32::MAX / 255.0 due to INTER_AREA rounding headroom"
        );

        let white_7x1 = DynamicImage::ImageRgb8(RgbImage::from_pixel(7, 1, Rgb([255, 255, 255])));
        let err = proc
            .preprocess(&[&white_7x1])
            .expect_err("7x1 -> 2x1 white downscale with f32::MAX / 255.0 must fail");
        assert!(
            matches!(err, TransformError::ShapeError(_)),
            "expected ShapeError on non-finite post-interpolation sample, got {err:?}"
        );
    }

    /// An integer-area cell sums exactly in `f32` up to 65793 samples: 256x256 -> 1x1 white stays
    /// exactly white, 257x257 -> 1x1 is refused, and a 1-row cell pins the bound at 65793.
    #[test]
    fn mistral_common_refuses_an_integer_area_cell_too_large_to_sum_exactly() {
        let cfg = PreProcessorConfig {
            image_processor_type: Some(MISTRAL_COMMON_IMAGE_PROCESSOR_TYPE.to_string()),
            do_normalize: Some(false),
            size: Some(HashMap::from([("longest_edge".to_string(), 1)])),
            patch_size: Some(PatchSize {
                height: Some(1),
                width: Some(1),
            }),
            ..Default::default()
        };
        let proc = PixtralProcessor::from_preprocessor_config(&cfg);
        let white = |side| DynamicImage::ImageRgb8(RgbImage::from_pixel(side, side, Rgb([255; 3])));
        // The token count refuses the same size, so the router refuses it before decoding.
        assert_eq!(proc.calculate_num_tokens(256, 256).unwrap(), 1);
        assert!(matches!(
            proc.calculate_num_tokens(257, 257),
            Err(TransformError::ShapeError(_))
        ));

        let out = proc
            .preprocess(&[&white(256)])
            .expect("a 65536-sample cell sums exactly");
        let one = 1.0_f32.to_le_bytes().repeat(3);
        assert_eq!(out.encoder_input.write_as(EncoderDtype::Float32), one);

        let err = proc
            .preprocess(&[&white(257)])
            .expect_err("a 66049-sample cell must be refused");
        assert!(matches!(err, TransformError::ShapeError(_)), "{err:?}");

        // The kernel takes any geometry, so a 1-row cell sits on the bound itself.
        let norm = InterAreaPixelNorm {
            rescale: InterAreaRescale::Div255,
            normalize: None,
        };
        let mut out = [0.0_f32; 3];
        for (cell, refused) in [(65_793_u32, false), (65_794, true)] {
            let row = vec![255_u8; 3 * cell as usize];
            let result =
                resize_inter_area_f32_rgb_into_chw(&row, cell, 1, 1, 1, norm, &mut out, 1, 1);
            assert_eq!(result.is_err(), refused, "{cell}-sample cell");
        }
    }

    #[test]
    fn pixtral_rejects_u32_overflow_in_patch_rounded_output_size() {
        let cfg = |longest_edge: u32, patch_size: u32| PreProcessorConfig {
            image_processor_type: Some(MISTRAL_COMMON_IMAGE_PROCESSOR_TYPE.to_string()),
            size: Some(HashMap::from([("longest_edge".to_string(), longest_edge)])),
            patch_size: Some(PatchSize {
                height: Some(patch_size),
                width: Some(patch_size),
            }),
            ..Default::default()
        };

        // u32::MAX = 4_294_967_295; largest multiple of 28 <= u32::MAX is 4_294_967_292.
        for edge in [u32::MAX, u32::MAX - 2] {
            let proc = PixtralProcessor::from_preprocessor_config(&cfg(edge, 14))
                .with_patch_merge(2)
                .expect("28 <= max_size");
            assert!(
                matches!(proc.validate(), Err(TransformError::ShapeError(_))),
                "edge={edge}: rounded max edge overflows u32 and must be refused by validate"
            );
            assert!(
                matches!(
                    proc.get_resize_output_size(edge, 28),
                    Err(TransformError::ShapeError(_))
                ),
                "edge={edge}: get_resize_output_size must return ShapeError without wrapping"
            );
            assert!(
                matches!(
                    proc.calculate_num_tokens(28, edge),
                    Err(TransformError::ShapeError(_))
                ),
                "edge={edge}: calculate_num_tokens must propagate ShapeError"
            );
        }

        // Exact multiple of 28 below u32::MAX (4_294_967_292) fits u32 when rounded.
        let exact = PixtralProcessor::from_preprocessor_config(&cfg(u32::MAX - 3, 14))
            .with_patch_merge(2)
            .expect("28 <= max_size");
        exact
            .validate()
            .expect("exact multiple 4_294_967_292 fits u32");
        assert_eq!(
            exact.get_resize_output_size(u32::MAX - 3, 28).unwrap(),
            (u32::MAX - 3, 28)
        );
    }

    #[test]
    fn pooled_resize_reuses_seeded_buffers_across_sizes_errors_and_parallel_road() {
        use crate::{
            buffer_pool::{allocation_capacity, with_pool, BufferPool},
            test_support::lcg_bytes,
            vision::{execution::on_caller, transforms::resize_bicubic_torch_aa},
        };
        static MAIN_POOL: BufferPool = BufferPool::new();
        static SHORT_POOL: BufferPool = BufferPool::new();
        static ERR_POOL: BufferPool = BufferPool::new();
        static ZERO_POOL: BufferPool = BufferPool::new();
        static NOOP_POOL: BufferPool = BufferPool::new();

        for pool in [&MAIN_POOL, &SHORT_POOL, &ERR_POOL, &ZERO_POOL, &NOOP_POOL] {
            let _ = pool.trim_if_quiet() + pool.trim_if_quiet();
        }

        let proc = PixtralProcessor::new();

        let img_a = DynamicImage::ImageRgb8(
            RgbImage::from_raw(513, 512, lcg_bytes(513 * 512 * 3, 11)).expect("img_a"),
        );
        let img_b = DynamicImage::ImageRgb8(
            RgbImage::from_raw(513, 512, lcg_bytes(513 * 512 * 3, 29)).expect("img_b"),
        );
        let out_bytes = 528 * 512 * 3;
        let cap = allocation_capacity(out_bytes);
        let ref_a = resize_bicubic_torch_aa(&img_a, 528, 512)
            .into_rgb8()
            .into_raw();
        let ref_b = resize_bicubic_torch_aa(&img_b, 528, 512)
            .into_rgb8()
            .into_raw();
        assert_ne!(ref_a, ref_b);

        let seeded = vec![0xA5_u8; cap];
        #[cfg(target_arch = "x86_64")]
        let ptr = seeded.as_ptr();
        MAIN_POOL.recycle(seeded);
        assert_eq!(MAIN_POOL.trim_if_quiet(), 0);
        let live_a = with_pool(&MAIN_POOL, || on_caller(|| proc.resized(&img_a))).expect("res_a");
        assert_eq!(live_a.len(), out_bytes);
        assert_eq!(&*live_a, ref_a.as_slice());
        #[cfg(target_arch = "x86_64")]
        {
            assert_eq!(MAIN_POOL.held(), 0, "resize must take seeded buffer");
            assert_eq!(live_a.as_ptr(), ptr, "live frame must be seeded buffer");
        }
        #[cfg(not(target_arch = "x86_64"))]
        assert_eq!(MAIN_POOL.held(), cap);
        with_pool(&MAIN_POOL, || drop(live_a));
        #[cfg(target_arch = "x86_64")]
        {
            assert_eq!(MAIN_POOL.trim_if_quiet(), 0, "guard must return buffer");
            assert_eq!(MAIN_POOL.held(), cap, "guard must return buffer once");
        }
        #[cfg(not(target_arch = "x86_64"))]
        assert_eq!(MAIN_POOL.trim_if_quiet(), cap);

        let live_b = with_pool(&MAIN_POOL, || on_caller(|| proc.resized(&img_b))).expect("res_b");
        assert_eq!(live_b.len(), out_bytes);
        assert_eq!(&*live_b, ref_b.as_slice());
        #[cfg(target_arch = "x86_64")]
        {
            assert_eq!(MAIN_POOL.held(), 0);
            assert_eq!(
                live_b.as_ptr(),
                ptr,
                "second image must reuse seeded buffer"
            );
        }
        with_pool(&MAIN_POOL, || drop(live_b));
        #[cfg(target_arch = "x86_64")]
        assert_eq!(MAIN_POOL.held(), cap);

        let short_a = DynamicImage::ImageRgb8(
            RgbImage::from_raw(100, 112, lcg_bytes(100 * 112 * 3, 37)).expect("short_a"),
        );
        let short_bytes = 112 * 112 * 3;
        let short_cap = allocation_capacity(256 * 1024);
        let short_ref = resize_bicubic_torch_aa(&short_a, 112, 112)
            .into_rgb8()
            .into_raw();
        let short_seed = vec![0xA5_u8; short_cap];
        #[cfg(target_arch = "x86_64")]
        let short_ptr = short_seed.as_ptr();
        SHORT_POOL.recycle(short_seed);
        assert_eq!(SHORT_POOL.trim_if_quiet(), 0);
        let live_s =
            with_pool(&SHORT_POOL, || on_caller(|| proc.resized(&short_a))).expect("short");
        assert_eq!(live_s.len(), short_bytes);
        assert_eq!(&*live_s, short_ref.as_slice());
        #[cfg(target_arch = "x86_64")]
        {
            assert_eq!(SHORT_POOL.held(), 0, "short frame must take_kept 256 KiB");
            assert_eq!(live_s.as_ptr(), short_ptr);
        }
        with_pool(&SHORT_POOL, || drop(live_s));
        #[cfg(target_arch = "x86_64")]
        {
            assert_eq!(SHORT_POOL.trim_if_quiet(), 0);
            assert_eq!(SHORT_POOL.held(), short_cap);
        }
        #[cfg(not(target_arch = "x86_64"))]
        assert_eq!(SHORT_POOL.trim_if_quiet(), short_cap);

        let zero = DynamicImage::new_rgb8(0, 0);
        let err_seed = vec![0xA5_u8; cap];
        #[cfg(target_arch = "x86_64")]
        let err_ptr = err_seed.as_ptr();
        ERR_POOL.recycle(err_seed);
        assert_eq!(ERR_POOL.trim_if_quiet(), 0);
        assert!(with_pool(&ERR_POOL, || {
            on_caller(|| proc.preprocess(&[&img_a, &zero]))
        })
        .is_err());
        #[cfg(target_arch = "x86_64")]
        {
            assert_eq!(ERR_POOL.trim_if_quiet(), 0, "error must return taken frame");
            assert_eq!(ERR_POOL.held(), cap, "error must return frame once");
            let back = ERR_POOL.take(out_bytes);
            assert_eq!(back.as_ptr(), err_ptr);
            ERR_POOL.recycle(back);
        }
        #[cfg(not(target_arch = "x86_64"))]
        assert_eq!(ERR_POOL.trim_if_quiet(), cap);

        // Error while `first` is still live inside `write_same_size_wire` must recycle `first`.
        let plane = 528 * 512;
        for (dtype, total) in [
            (EncoderDtype::Uint8, out_bytes),
            (EncoderDtype::BFloat16, usize::MAX),
        ] {
            let _ = ERR_POOL.trim_if_quiet() + ERR_POOL.trim_if_quiet();
            let live_seed = vec![0xA5_u8; cap];
            #[cfg(target_arch = "x86_64")]
            let live_ptr = live_seed.as_ptr();
            ERR_POOL.recycle(live_seed);
            assert_eq!(ERR_POOL.trim_if_quiet(), 0);
            assert!(with_pool(&ERR_POOL, || {
                on_caller(|| {
                    proc.write_same_size_wire(
                        &[&img_a],
                        (512, 528),
                        (plane, out_bytes, total),
                        dtype,
                        None,
                    )
                })
            })
            .is_err());
            #[cfg(target_arch = "x86_64")]
            {
                assert_eq!(
                    ERR_POOL.trim_if_quiet(),
                    0,
                    "live-frame error ({dtype}) must return taken frame"
                );
                assert_eq!(
                    ERR_POOL.held(),
                    cap,
                    "live-frame error ({dtype}) must return taken frame once"
                );
                let back = ERR_POOL.take(out_bytes);
                assert_eq!(back.as_ptr(), live_ptr);
                ERR_POOL.recycle(back);
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                // Non-x86 `resized` does not pool; valid `total` pops `live_seed` for `wire` and
                // drops it on error, whereas `usize::MAX` fails `try_take` before popping.
                let expected = if total == usize::MAX { cap } else { 0 };
                assert_eq!(ERR_POOL.held(), expected);
                assert_eq!(ERR_POOL.trim_if_quiet(), expected);
            }
        }

        // Zero-sized inputs must fail with ShapeError before taking from the pool.
        for (w, h) in [(0u32, 0u32), (0, 16), (16, 0)] {
            let bad = DynamicImage::new_rgb8(w, h);
            let err_r = with_pool(&ZERO_POOL, || on_caller(|| proc.resized(&bad)));
            assert!(
                matches!(err_r, Err(TransformError::ShapeError(ref msg)) if msg.contains("must be non-empty")),
                "{w}x{h} resized must return ShapeError before taking"
            );
            assert_eq!(ZERO_POOL.held(), 0);
            let err_p = with_pool(&ZERO_POOL, || on_caller(|| proc.preprocess(&[&bad])));
            assert!(matches!(err_p, Err(TransformError::ShapeError(_))));
            assert_eq!(ZERO_POOL.held(), 0);
            let err_w = with_pool(&ZERO_POOL, || {
                on_caller(|| proc.preprocess_wire(&[&bad], EncoderDtype::BFloat16))
            });
            assert!(matches!(err_w, Some(Err(TransformError::ShapeError(_)))));
            assert_eq!(ZERO_POOL.held(), 0);
        }

        let mut rgb_exact = Vec::with_capacity(allocation_capacity(512 * 512 * 3));
        rgb_exact.extend_from_slice(&lcg_bytes(512 * 512 * 3, 43));
        let exact_rgb =
            DynamicImage::ImageRgb8(RgbImage::from_raw(512, 512, rgb_exact).expect("exact_rgb"));
        let exact_rgba = DynamicImage::ImageRgba8(
            image::RgbaImage::from_raw(512, 512, lcg_bytes(512 * 512 * 4, 47)).expect("exact_rgba"),
        );
        for img in [&exact_rgb, &exact_rgba] {
            let _ = with_pool(&NOOP_POOL, || on_caller(|| proc.preprocess(&[img]))).expect("f32");
            assert_eq!(NOOP_POOL.held(), 0);
            let wire = with_pool(&NOOP_POOL, || {
                on_caller(|| proc.preprocess_wire(&[img], EncoderDtype::BFloat16))
            })
            .expect("wire")
            .expect("wire ok");
            assert_eq!(NOOP_POOL.held(), 0);
            drop(wire);
        }

        let hd = DynamicImage::ImageRgb8(
            RgbImage::from_raw(1920, 1080, lcg_bytes(1920 * 1080 * 3, 59)).expect("hd"),
        );
        let par = proc.resized(&hd).expect("hd par");
        assert_eq!(
            &*par,
            resize_bicubic_torch_aa(&hd, 1024, 576)
                .into_rgb8()
                .into_raw()
                .as_slice()
        );
    }

    #[test]
    fn unpooled_fallback_matches_reference_and_recovers_on_refused_pool_take() {
        use image::RgbImage;

        use crate::{buffer_pool::FrameBytes, test_support::lcg_bytes};

        for (w, h, tw, th, seed) in [
            (100_u32, 112_u32, 112_u32, 112_u32, 71_u32),
            (513, 512, 528, 512, 73),
            (1920, 1080, 1024, 576, 79),
        ] {
            let img = DynamicImage::ImageRgb8(
                RgbImage::from_raw(w, h, lcg_bytes(w as usize * h as usize * 3, seed))
                    .expect("img"),
            );
            let (_, _, rgb) = rgb_bytes(&img);
            let want = resize_bicubic_torch_aa_rgb(&rgb, w, h, tw, th)
                .expect("reference")
                .into_raw();
            let got = PixtralProcessor::resized_unpooled(&img, tw, th).expect("unpooled");
            assert!(matches!(got, FrameBytes::Unpooled(_)));
            assert_eq!(&*got, want.as_slice(), "{w}x{h}->{tw}x{th} unpooled bytes");
        }

        // Reachable ShapeError text on the unpooled road equals `resize_bicubic_torch_aa_rgb`.
        for (w, h, tw, th) in [
            (0_u32, 16_u32, 16_u32, 16_u32),
            (16, 0, 16, 16),
            (1, 1, 0, 16),
        ] {
            let img = DynamicImage::ImageRgb8(RgbImage::new(w, h));
            let (_, _, rgb) = rgb_bytes(&img);
            let want_err = resize_bicubic_torch_aa_rgb(&rgb, w, h, tw, th)
                .expect_err("reference error")
                .to_string();
            let got_err = PixtralProcessor::resized_unpooled(&img, tw, th)
                .err()
                .expect("unpooled error")
                .to_string();
            assert_eq!(got_err, want_err, "{w}x{h}->{tw}x{th} error text");
        }

        #[cfg(target_arch = "x86_64")]
        {
            use crate::{
                buffer_pool::{with_pool, BufferPool, SMALLEST},
                vision::execution::on_caller,
            };

            let proc = PixtralProcessor::new();
            static REFUSED_POOL: BufferPool = BufferPool::new();
            static TRUNC_POOL: BufferPool = BufferPool::new();

            let short = DynamicImage::ImageRgb8(
                RgbImage::from_raw(100, 112, lcg_bytes(100 * 112 * 3, 83)).expect("short"),
            );
            let (_, _, short_rgb) = rgb_bytes(&short);
            let short_want = resize_bicubic_torch_aa_rgb(&short_rgb, 100, 112, 112, 112)
                .expect("short ref")
                .into_raw();

            // Refused pool take falls back to the unpooled road and leaves pool holdings intact.
            let seed = vec![0xA5_u8; SMALLEST];
            REFUSED_POOL.recycle(seed);
            let held_before = REFUSED_POOL.held();
            let err = buffer_pool::try_take_kept_at_least(usize::MAX).unwrap_err();
            let fallback = with_pool(&REFUSED_POOL, || {
                on_caller(|| {
                    PixtralProcessor::resized_pooled_or_unpooled(&short, 112, 112, |_| Err(err))
                })
            })
            .expect("refused take fallback");
            assert!(matches!(fallback, FrameBytes::Unpooled(_)));
            assert_eq!(&*fallback, short_want.as_slice());
            assert_eq!(REFUSED_POOL.held(), held_before);

            // Warm buffer longer than `out_len` is truncated to `out_len` before resize writes it.
            let long_seed = vec![0xA5_u8; SMALLEST];
            let long_ptr = long_seed.as_ptr();
            TRUNC_POOL.recycle(long_seed);
            with_pool(&TRUNC_POOL, || {
                let got = on_caller(|| proc.resized(&short)).expect("truncated warm take");
                assert!(matches!(got, FrameBytes::Pooled(_)));
                assert_eq!(got.len(), 112 * 112 * 3);
                assert_eq!(got.as_ptr(), long_ptr);
                assert_eq!(&*got, short_want.as_slice());
                drop(got);
            });
            assert_eq!(TRUNC_POOL.held(), SMALLEST);
        }
    }

    #[test]
    fn resized_matches_reference_across_downscale_upscale_and_odd_sizes() {
        use crate::test_support::lcg_bytes;

        let proc = PixtralProcessor::new();
        for (w, h, seed) in [
            (1920_u32, 1080_u32, 91_u32),
            (100, 112, 97),
            (513, 512, 101),
            (37, 29, 103),
        ] {
            let img = DynamicImage::ImageRgb8(
                RgbImage::from_raw(w, h, lcg_bytes(w as usize * h as usize * 3, seed))
                    .expect("img"),
            );
            let (tw, th) = {
                let (out_h, out_w) = proc.get_resize_output_size(h, w).expect("target size");
                (out_w, out_h)
            };
            let (_, _, rgb) = rgb_bytes(&img);
            let want = resize_bicubic_torch_aa_rgb(&rgb, w, h, tw, th)
                .expect("reference")
                .into_raw();
            let got = proc.resized(&img).expect("resized");
            assert_eq!(&*got, want.as_slice(), "{w}x{h}->{tw}x{th} bytes");
        }
    }

    #[cfg(all(
        target_pointer_width = "32",
        not(target_arch = "x86_64"),
        not(debug_assertions)
    ))]
    #[test]
    fn non_x86_32bit_release_resize_returns_shape_error_on_wrapped_rgb_len() {
        let cfg = PreProcessorConfig {
            size: Some(HashMap::from([("longest_edge".to_string(), 37_838_u32)])),
            patch_size: Some(PatchSize {
                height: Some(37_838),
                width: Some(37_838),
            }),
            ..Default::default()
        };
        let proc = PixtralProcessor::from_preprocessor_config(&cfg);
        assert!(proc.validate().is_ok());
        let tiny = DynamicImage::ImageRgb8(RgbImage::new(1, 1));
        assert!(matches!(
            proc.resized(&tiny),
            Err(TransformError::ShapeError(_))
        ));
    }

    #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
    #[test]
    fn pooled_rgb_len_rejects_overflow_without_allocating() {
        // First multiplication overflows usize (wrapping_mul would produce 0).
        assert_eq!(
            PixtralProcessor::pooled_rgb_len(1_usize << 33, 1_usize << 31),
            None
        );
        // Second multiplication (* 3) overflows usize (wrapping_mul would produce 109_730 / 7.35 GB).
        assert_eq!(
            PixtralProcessor::pooled_rgb_len(3_655_983_347, 1_681_877_106),
            None
        );
        assert_eq!(
            PixtralProcessor::pooled_rgb_len(2_479_700_525, 2_479_700_525),
            None
        );
        // Exact boundary for u32 dimensions: fits vs +1 overflows.
        let max_w = u32::MAX as usize;
        let max_h = (u32::MAX / 3) as usize;
        assert_eq!(
            PixtralProcessor::pooled_rgb_len(max_w, max_h),
            Some(max_w * max_h * 3)
        );
        assert_eq!(PixtralProcessor::pooled_rgb_len(max_w, max_h + 1), None);
    }
}
