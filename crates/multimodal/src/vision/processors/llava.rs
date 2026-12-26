//! LLaVA family image processors: CLIP-based LLaVA 1.5 and multi-crop anyres LLaVA-NeXT.

use std::{borrow::Cow, sync::OnceLock};

use image::{imageops::FilterType, ColorType, DynamicImage, GenericImageView};
use ndarray::{self, Array3};
use serde_json::Value;

use super::qwen_vl_base::pixel_norm;
use crate::{
    buffer_pool,
    encoder_inputs::{f32_to_f16_bits, EncoderDtype, EncoderInput, PixelNorm},
    pixel_convert::{
        F16Formula, F16FormulaVerdict, F32Formula, PatchFormula, PatchGrid, StripWriter, WireWriter,
    },
    vision::{
        preprocessor_config::PreProcessorConfig,
        processor::{ModelSpecificValue, PreprocessedEncoderInputs, VisionPreProcessor},
        rgb_runs::RgbSplitter,
        scratch,
        transforms::{
            buffer_over_decoder_limit, center_crop, crop_rgb, expand_to_square,
            extend_planes_by_table, mean_to_rgb, paste_rgb, pil_to_filter, resize,
            resize_bicubic_torch_aa, resize_bicubic_torch_aa_cropped, resize_bicubic_torch_aa_into,
            resize_bicubic_torch_aa_squared, rgb_bytes, squared_resize_serves, stack_batch,
            to_tensor_by_table, TransformError, RGB_PIXEL_BYTES, TENSOR_PIXEL_BYTES,
        },
    },
};

pub(crate) const CLIP_MEAN: [f64; 3] = [0.48145466, 0.4578275, 0.40821073];

pub(crate) const CLIP_STD: [f64; 3] = [0.26862954, 0.26130258, 0.27577711];

const FORMULA_PLANES_MIN_PIXELS: usize = 16;

const DIRECT_BF16_MAX_PIXELS: usize = 64;

const DIRECT_F16_MAX_PIXELS: usize = 296;

/// Pixel strip length split on the stack before vector plane conversion.
const PLANES_STRIP_PIXELS: usize = 512;

/// Below this pixel count the direct per-pixel table walk beats setting up
/// `float16` strips (measured under fat-LTO, thin-LTO, and default `lto=off`).
const F16_STRIPED_PLANES_MIN_PIXELS: usize = 16;

/// Below this pixel count the direct per-pixel table walk beats setting up
/// `float32` strips (measured under fat-LTO, thin-LTO, and default `lto=off`).
const F32_STRIPED_PLANES_MIN_PIXELS: usize = 128;

#[cfg(test)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct WireRoadCounts {
    formula_patches: usize,
    formula_planes: usize,
    f16_planes: usize,
    f32_planes: usize,
    striped_tail_pixels: usize,
    direct: usize,
    u16_table: usize,
    next_table: usize,
    f16_verdicts: usize,
    f32_inits: usize,
    next_direct_canvas: usize,
    next_placed_grid: usize,
    next_overview_reuse: usize,
    next_samples_overview_reuse: usize,
}

#[cfg(test)]
thread_local! {
    static WIRE_ROAD_COUNTS: std::cell::Cell<WireRoadCounts> = const {
        std::cell::Cell::new(WireRoadCounts {
            formula_patches: 0,
            formula_planes: 0,
            f16_planes: 0,
            f32_planes: 0,
            striped_tail_pixels: 0,
            direct: 0,
            u16_table: 0,
            next_table: 0,
            f16_verdicts: 0,
            f32_inits: 0,
            next_direct_canvas: 0,
            next_placed_grid: 0,
            next_overview_reuse: 0,
            next_samples_overview_reuse: 0,
        })
    };
}

#[cfg(test)]
fn record_wire_road(update: impl FnOnce(&mut WireRoadCounts)) {
    WIRE_ROAD_COUNTS.with(|cell| {
        let mut counts = cell.get();
        update(&mut counts);
        cell.set(counts);
    });
}

#[cfg(test)]
fn take_wire_road_counts() -> WireRoadCounts {
    WIRE_ROAD_COUNTS.with(|cell| cell.replace(WireRoadCounts::default()))
}

/// The reference's pinpoints as `(width, height)` in its order: an image that fits several equally
/// well takes the first of them.
const DEFAULT_GRID_PINPOINTS: [(u32, u32); 5] =
    [(672, 336), (336, 672), (672, 672), (336, 1008), (1008, 336)];

/// Image aspect ratio handling mode.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum ImageAspectRatio {
    #[default]
    Square,
    Pad,
    Anyres,
}

impl std::str::FromStr for ImageAspectRatio {
    type Err = std::convert::Infallible;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(match s.to_lowercase().as_str() {
            "pad" => Self::Pad,
            "anyres" => Self::Anyres,
            _ if s.contains("anyres") => Self::Anyres, // anyres_max_12, etc.
            _ => Self::Square,
        })
    }
}

/// Lazy per-processor cache for `float16` and `float32` strip formulas; cloning resets.
#[derive(Default)]
struct LazyFloatWires {
    f16: OnceLock<F16FormulaVerdict>,
    f32: OnceLock<Option<F32Formula>>,
}

impl std::fmt::Debug for LazyFloatWires {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LazyFloatWires").finish_non_exhaustive()
    }
}

impl Clone for LazyFloatWires {
    fn clone(&self) -> Self {
        Self::default()
    }
}

/// `norm` and `table` are set together in `new()` and never mutated after first wire use.
#[derive(Debug, Clone)]
struct LlavaTransforms {
    mean: [f64; 3],
    filter: FilterType,
    target_size: Option<(u32, u32)>,
    exact_size: Option<(u32, u32)>,
    crop_size: Option<(u32, u32)>,
    center_crop: Option<(u32, u32)>,
    do_resize: bool,
    do_center_crop: bool,
    /// Its channel block describes no layout here; a wire sets its own.
    norm: PixelNorm,
    table: [[f32; 256]; 3],
    patch_formula: Option<PatchFormula>,
    formula_side: Option<u32>,
    /// Lazy `float16`/`float32` strip formulas settled on first wire use.
    float_wires: LazyFloatWires,
}

impl LlavaTransforms {
    fn new(config: &PreProcessorConfig) -> Self {
        let norm = pixel_norm(config, CLIP_MEAN, CLIP_STD, 1);
        let table = norm.table_f32();
        Self {
            mean: config.get_image_mean(),
            // The reference's processors default to bicubic when the config
            // omits `resample`; the crate-wide fallback is bilinear.
            filter: pil_to_filter(config.resampling.or(Some(3))),
            target_size: config.get_target_size(),
            exact_size: config.get_exact_size(),
            crop_size: config.get_crop_size(),
            center_crop: center_crop_sides(config),
            do_resize: config.do_resize.unwrap_or(true),
            do_center_crop: config.do_center_crop.unwrap_or(true),
            norm,
            patch_formula: PatchFormula::of_table(&table, &norm),
            formula_side: None,
            float_wires: LazyFloatWires::default(),
            table,
        }
    }

    fn f16_formula(&self) -> Option<F16Formula> {
        self.float_wires
            .f16
            .get_or_init(|| {
                #[cfg(test)]
                record_wire_road(|c| c.f16_verdicts += 1);
                F16FormulaVerdict::for_norm(&self.norm)
            })
            .formula()
    }

    fn f32_writer(&self) -> Option<F32Formula> {
        *self.float_wires.f32.get_or_init(|| {
            #[cfg(test)]
            record_wire_road(|c| c.f32_inits += 1);
            F32Formula::for_table(&self.norm, &self.table)
        })
    }
}

/// A `crop_size` without two positive sides is no pair: its height, as `get_crop_size` reads it,
/// serves both sides.
fn center_crop_sides(config: &PreProcessorConfig) -> Option<(u32, u32)> {
    let sides = config.crop_size.as_ref()?;
    let (height, width) = config.get_crop_size()?;
    let positive = |side: &str| sides.get(side).is_some_and(|&length| length > 0);
    if positive("height") && positive("width") {
        Some((height, width))
    } else {
        Some((height, height))
    }
}

/// LLaVA 1.5 image processor.
#[derive(Debug, Clone)]
pub struct LlavaProcessor {
    transforms: LlavaTransforms,
    pub patch_size: u32,
    pub image_size: u32,
    pub aspect_ratio: ImageAspectRatio,
}

impl Default for LlavaProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl LlavaProcessor {
    /// Create a new LLaVA 1.5 processor with default settings.
    pub fn new() -> Self {
        Self {
            transforms: LlavaTransforms::new(&PreProcessorConfig::default()),
            patch_size: 14,
            image_size: 336,
            aspect_ratio: ImageAspectRatio::Square,
        }
    }

    /// Create a processor with "pad" aspect ratio mode.
    pub fn new_with_pad() -> Self {
        Self {
            transforms: LlavaTransforms::new(&PreProcessorConfig::default()),
            patch_size: 14,
            image_size: 336,
            aspect_ratio: ImageAspectRatio::Pad,
        }
    }

    pub(crate) fn from_config(config: &Value) -> Self {
        let patch_size = config
            .get("vision_config")
            .and_then(|v| v.get("patch_size"))
            .and_then(|v| v.as_u64())
            .map(|v| v as u32)
            .unwrap_or(14);

        let image_size = config
            .get("vision_config")
            .and_then(|v| v.get("image_size"))
            .and_then(|v| v.as_u64())
            .map(|v| v as u32)
            .unwrap_or(336);

        let aspect_ratio = config
            .get("image_aspect_ratio")
            .and_then(|v| v.as_str())
            .and_then(|s| s.parse().ok())
            .unwrap_or_default();

        Self {
            transforms: LlavaTransforms::new(&PreProcessorConfig::default()),
            patch_size,
            image_size,
            aspect_ratio,
        }
    }

    /// The processor with its geometry from `model_config` and its image transforms and patch size
    /// from `config`.
    pub fn from_configs(model_config: &Value, config: &PreProcessorConfig) -> Self {
        Self::from_config(model_config).with_preprocessor_config(config)
    }

    /// Resolve the image transforms and the token patch size from `config`, keeping this
    /// processor's model geometry otherwise.
    pub fn with_preprocessor_config(mut self, config: &PreProcessorConfig) -> Self {
        self.patch_size = config.get_patch_size(self.patch_size as usize) as u32;
        self.transforms = LlavaTransforms::new(config);
        self
    }

    pub(crate) fn validate(&self) -> Result<(), TransformError> {
        if self.patch_size == 0 {
            return Err(TransformError::ShapeError(
                "LLaVA patch_size must be positive".to_string(),
            ));
        }
        Ok(())
    }

    fn target_side(&self) -> u32 {
        self.transforms
            .target_size
            .map_or(self.image_size, |(h, _w)| h)
    }

    fn resized_size(&self, kept: (u32, u32)) -> (u32, u32) {
        self.transforms
            .exact_size
            .map_or(kept, |(height, width)| (width, height))
    }

    /// With the center crop on the square stays: the pad mode applies no crop, and the reference
    /// cuts the exact pair to its crop.
    fn padded_size(&self, target: u32) -> (u32, u32) {
        if self.transforms.do_center_crop {
            (target, target)
        } else {
            self.resized_size((target, target))
        }
    }

    fn emitted_size(&self, width: u32, height: u32) -> (u32, u32) {
        let transforms = &self.transforms;
        let target = self.target_side();
        match self.aspect_ratio {
            ImageAspectRatio::Pad => {
                if transforms.do_resize {
                    self.padded_size(target)
                } else {
                    let side = width.max(height);
                    (side, side)
                }
            }
            ImageAspectRatio::Square | ImageAspectRatio::Anyres => {
                if transforms.do_center_crop {
                    let (crop_h, crop_w) = transforms.center_crop.unwrap_or((target, target));
                    (crop_w, crop_h)
                } else if transforms.do_resize {
                    self.resized_size(shortest_edge_size((width, height), target))
                } else {
                    (width, height)
                }
            }
        }
    }

    fn grid_tokens(&self, width: u32, height: u32) -> usize {
        let rows = (height / self.patch_size) as usize;
        rows.saturating_mul((width / self.patch_size) as usize)
    }

    /// Checks every decoder-limit bound that `prepared_image` enforces, in the same order and with
    /// the same error text, without touching pixels or allocating buffers.
    fn check_image_limits(
        &self,
        (w, h): (u32, u32),
        color: ColorType,
    ) -> Result<(), TransformError> {
        let transforms = &self.transforms;
        let filter = transforms.filter;
        let target_size = self.target_side();
        let (crop_h, crop_w) = transforms.center_crop.unwrap_or((target_size, target_size));

        match self.aspect_ratio {
            ImageAspectRatio::Pad => {
                let side = w.max(h);
                let (new_w, new_h) = self.padded_size(target_size);
                if matches!(color, ColorType::Rgb8)
                    && transforms.do_resize
                    && new_w == new_h
                    && filter == FilterType::CatmullRom
                {
                    hold_tensor_to_decoder_limit(new_w, new_w)?;
                    let rows = buffer_over_decoder_limit(
                        u64::from(new_w),
                        u64::from(side),
                        RGB_PIXEL_BYTES,
                    );
                    if rows.is_none() && squared_resize_serves(w, h, new_w) {
                        return Ok(());
                    }
                }
                if w != h {
                    let pixel_bytes = if transforms.do_resize {
                        RGB_PIXEL_BYTES
                    } else {
                        TENSOR_PIXEL_BYTES
                    };
                    let square = u64::from(side);
                    if let Some((bytes, limit)) =
                        buffer_over_decoder_limit(square, square, pixel_bytes)
                    {
                        return Err(TransformError::ShapeError(format!(
                            "a {w}x{h} image pads a {side}x{side} square with a buffer of {bytes} bytes, above the {limit} bytes the image decoder admits for one decoded image"
                        )));
                    }
                }
                let (out_w, out_h) = if transforms.do_resize {
                    (new_w, new_h)
                } else {
                    (side, side)
                };
                hold_tensor_to_decoder_limit(out_w, out_h)
            }
            ImageAspectRatio::Square | ImageAspectRatio::Anyres => {
                let resized_dims = if transforms.do_resize {
                    let (new_w, new_h) = self.resized_size(shortest_edge_size((w, h), target_size));
                    // The whole resize is held to the limit on every target: the crop path
                    // builds the kernels of the whole output axis before it keeps the crop's part.
                    let resize_pixel_bytes = if filter == FilterType::CatmullRom {
                        RGB_PIXEL_BYTES
                    } else {
                        u64::from(color.bytes_per_pixel())
                    };
                    let pixel_bytes = if transforms.do_center_crop {
                        resize_pixel_bytes
                    } else {
                        resize_pixel_bytes.max(TENSOR_PIXEL_BYTES)
                    };
                    if let Some((bytes, limit)) =
                        buffer_over_decoder_limit(u64::from(new_w), u64::from(new_h), pixel_bytes)
                    {
                        return Err(TransformError::ShapeError(format!(
                            "a {w}x{h} image resizes to {new_w}x{new_h} with a buffer of {bytes} bytes, above the {limit} bytes the image decoder admits for one decoded image"
                        )));
                    }
                    (new_w, new_h)
                } else {
                    (w, h)
                };
                let (out_w, out_h) = if transforms.do_center_crop {
                    (crop_w, crop_h)
                } else {
                    resized_dims
                };
                hold_tensor_to_decoder_limit(out_w, out_h)
            }
        }
    }

    /// Both the float path and the wire call this, so the wire path also holds output to the float
    /// tensor's twelve bytes a pixel and both refuse the same images.
    fn prepared_image<'a>(
        &self,
        image: &'a DynamicImage,
    ) -> Result<Cow<'a, DynamicImage>, TransformError> {
        let dims = image.dimensions();
        self.check_image_limits(dims, image.color())?;

        let transforms = &self.transforms;
        let filter = transforms.filter;
        let target_size = self.target_side();

        let (crop_h, crop_w) = transforms.center_crop.unwrap_or((target_size, target_size));

        let processed = match self.aspect_ratio {
            ImageAspectRatio::Pad => {
                let (w, h) = dims;
                let side = w.max(h);
                let (new_w, new_h) = self.padded_size(target_size);
                if let (DynamicImage::ImageRgb8(rgb), true, FilterType::CatmullRom) =
                    (image, transforms.do_resize && new_w == new_h, filter)
                {
                    let rows = buffer_over_decoder_limit(
                        u64::from(new_w),
                        u64::from(side),
                        RGB_PIXEL_BYTES,
                    );
                    if rows.is_none() {
                        let color = mean_to_rgb(&transforms.mean);
                        if let Some(resized) = resize_bicubic_torch_aa_squared(rgb, color, new_w) {
                            return Ok(Cow::Owned(DynamicImage::ImageRgb8(resized)));
                        }
                    }
                }
                let squared = if w == h {
                    Cow::Borrowed(image)
                } else {
                    let mean_color = mean_to_rgb(&transforms.mean);
                    Cow::Owned(expand_to_square(image, mean_color))
                };

                if transforms.do_resize {
                    Cow::Owned(resize_as_reference(&squared, new_w, new_h, filter).into_owned())
                } else {
                    squared
                }
            }
            ImageAspectRatio::Square | ImageAspectRatio::Anyres => {
                let resized = if transforms.do_resize {
                    let (new_w, new_h) = self.resized_size(shortest_edge_size(dims, target_size));
                    if transforms.do_center_crop
                        && filter == FilterType::CatmullRom
                        && new_w >= crop_w
                        && new_h >= crop_h
                        && (new_w > crop_w || new_h > crop_h)
                    {
                        // On x86-64 only the crop's pixels are resampled, elsewhere the whole
                        // resize is cut; both give the bytes of the resize then `center_crop`.
                        let crop = (crop_w, crop_h);
                        let origin = ((new_w - crop_w) / 2, (new_h - crop_h) / 2);
                        let cropped =
                            resize_bicubic_torch_aa_cropped(image, new_w, new_h, origin, crop);
                        return Ok(Cow::Owned(cropped));
                    }
                    resize_as_reference(image, new_w, new_h, filter)
                } else {
                    Cow::Borrowed(image)
                };

                if transforms.do_center_crop {
                    crop_or_fill(resized, crop_w, crop_h)
                } else {
                    resized
                }
            }
        };

        Ok(processed)
    }

    fn process_one_image(&self, image: &DynamicImage) -> Result<Array3<f32>, TransformError> {
        let processed = self.prepared_image(image)?;
        Ok(to_tensor_by_table(&processed, &self.transforms.table))
    }

    fn uses_patch_formula(&self, width: u32, height: u32, dtype: EncoderDtype) -> bool {
        dtype == EncoderDtype::BFloat16
            && self.transforms.patch_formula.is_some()
            && takes_the_patch_formula(width, height)
    }

    fn preprocess_into_wire(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        if dtype == EncoderDtype::Uint8 {
            return None;
        }
        Some(self.write_batch_wire(images, dtype))
    }

    fn write_batch_wire(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        TransformError::if_empty(images)?;
        let item_sizes: Vec<(u32, u32)> = images.iter().map(|img| img.dimensions()).collect();
        let first = self.prepared_image(images[0])?;
        let (w, h) = first.dimensions();
        if item_sizes.len() > 1 {
            self.check_batch_sizes(&images[1..], &item_sizes[1..], (w, h))?;
        }
        let shape = [images.len(), 3, h as usize, w as usize];
        let element_size = dtype.element_size();
        let len = batch_len(&shape, element_size, "LLaVA image output")?;
        // A pooled buffer: its bytes are a previous request's until the planes cover it.
        let mut wire = buffer_pool::try_take(len).map_err(|error| {
            TransformError::ReserveRefused(format!("cannot reserve LLaVA image output: {error}"))
        })?;
        let image_bytes = 3 * h as usize * w as usize * element_size;
        let feature_token_counts = vec![self.grid_tokens(w, h); images.len()];

        if self.uses_patch_formula(w, h, dtype) {
            if let Some(formula) = &self.transforms.patch_formula {
                self.write_wire_images_by_formula(
                    images,
                    first,
                    w,
                    &mut wire,
                    image_bytes,
                    formula,
                )?;
                return self.finish_wire(wire, dtype, shape, feature_token_counts, item_sizes);
            }
        }
        self.write_wire_images_by_table(images, first, (w, h), &mut wire, image_bytes, dtype)?;
        self.finish_wire(wire, dtype, shape, feature_token_counts, item_sizes)
    }

    /// A trailing image's own refusal comes ahead of `InvalidShape`, matching `preprocess`, without
    /// taking pool storage for the wire.
    #[inline(never)]
    fn check_batch_sizes(
        &self,
        trailing: &[&DynamicImage],
        trailing_sizes: &[(u32, u32)],
        (w, h): (u32, u32),
    ) -> Result<(), TransformError> {
        for &(iw, ih) in trailing_sizes {
            let (ew, eh) = self.emitted_size(iw, ih);
            if (ew, eh) != (w, h) {
                for (image, &size) in trailing.iter().zip(trailing_sizes) {
                    self.check_image_limits(size, image.color())?;
                }
                return Err(TransformError::InvalidShape {
                    expected: format!("[3, {h}, {w}]"),
                    actual: vec![3, eh as usize, ew as usize],
                });
            }
        }
        Ok(())
    }

    #[inline(never)]
    fn write_wire_images_by_formula(
        &self,
        images: &[&DynamicImage],
        first: Cow<'_, DynamicImage>,
        side: u32,
        wire: &mut [u8],
        image_bytes: usize,
        formula: &PatchFormula,
    ) -> Result<(), TransformError> {
        let grid = PatchGrid {
            image: (side as usize, side as usize),
            grid: (1, 1),
            patch: side as usize,
        };
        let mut first = Some(first);
        let mut slots = wire.chunks_exact_mut(image_bytes.max(1));
        for image in images {
            let prepared = match first.take() {
                Some(prepared) => prepared,
                None => self.prepared_image(image)?,
            };
            let (pw, ph) = prepared.dimensions();
            if (pw, ph) != (side, side) {
                return Err(TransformError::InvalidShape {
                    expected: format!("[3, {side}, {side}]"),
                    actual: vec![3, ph as usize, pw as usize],
                });
            }
            if let Some(slot) = slots.next() {
                #[cfg(test)]
                record_wire_road(|c| c.formula_patches += 1);
                let (_, _, raw) = rgb_bytes(&prepared);
                formula.write(slot, &raw, &grid);
            }
        }
        Ok(())
    }

    // Keep the four per-image loops separate: a shared closure helper made them larger and slower.

    #[inline(never)]
    fn write_wire_images_direct(
        &self,
        images: &[&DynamicImage],
        first: Cow<'_, DynamicImage>,
        (w, h): (u32, u32),
        wire: &mut [u8],
        image_bytes: usize,
        dtype: EncoderDtype,
    ) -> Result<(), TransformError> {
        let mut first = Some(first);
        let mut slots = wire.chunks_exact_mut(image_bytes.max(1));
        for image in images {
            let prepared = match first.take() {
                Some(prepared) => prepared,
                None => self.prepared_image(image)?,
            };
            let (pw, ph) = prepared.dimensions();
            if (pw, ph) != (w, h) {
                return Err(TransformError::InvalidShape {
                    expected: format!("[3, {h}, {w}]"),
                    actual: vec![3, ph as usize, pw as usize],
                });
            }
            if image_bytes > 0 {
                if let Some(slot) = slots.next() {
                    #[cfg(test)]
                    record_wire_road(|c| c.direct += 1);
                    let (_, _, raw) = rgb_bytes(&prepared);
                    let (rgb, _) = raw.as_chunks::<3>();
                    if !WireWriter::write_planes_from_table(
                        slot,
                        rgb,
                        &self.transforms.table,
                        dtype,
                    ) {
                        return Err(TransformError::ShapeError(format!(
                            "unsupported LLaVA wire dtype {dtype}"
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    #[inline(never)]
    fn write_wire_images_by_formula_planes(
        &self,
        images: &[&DynamicImage],
        first: Cow<'_, DynamicImage>,
        (w, h): (u32, u32),
        wire: &mut [u8],
        image_bytes: usize,
        formula: &PatchFormula,
    ) -> Result<(), TransformError> {
        let mut first = Some(first);
        let mut slots = wire.chunks_exact_mut(image_bytes.max(1));
        for image in images {
            let prepared = match first.take() {
                Some(prepared) => prepared,
                None => self.prepared_image(image)?,
            };
            let (pw, ph) = prepared.dimensions();
            if (pw, ph) != (w, h) {
                return Err(TransformError::InvalidShape {
                    expected: format!("[3, {h}, {w}]"),
                    actual: vec![3, ph as usize, pw as usize],
                });
            }
            if image_bytes > 0 {
                if let Some(slot) = slots.next() {
                    #[cfg(test)]
                    record_wire_road(|c| c.formula_planes += 1);
                    let (_, _, raw) = rgb_bytes(&prepared);
                    formula.write_planes(slot, &raw);
                }
            }
        }
        Ok(())
    }

    #[inline(never)]
    fn write_wire_images_by_table(
        &self,
        images: &[&DynamicImage],
        first: Cow<'_, DynamicImage>,
        (w, h): (u32, u32),
        wire: &mut [u8],
        image_bytes: usize,
        dtype: EncoderDtype,
    ) -> Result<(), TransformError> {
        let image_pixels = (w as usize).saturating_mul(h as usize);
        match dtype {
            EncoderDtype::BFloat16 => {
                if image_pixels >= FORMULA_PLANES_MIN_PIXELS {
                    if let Some(formula) = &self.transforms.patch_formula {
                        return self.write_wire_images_by_formula_planes(
                            images,
                            first,
                            (w, h),
                            wire,
                            image_bytes,
                            formula,
                        );
                    }
                }
                if images.len().saturating_mul(image_pixels) <= DIRECT_BF16_MAX_PIXELS {
                    return self.write_wire_images_direct(
                        images,
                        first,
                        (w, h),
                        wire,
                        image_bytes,
                        dtype,
                    );
                }
            }
            EncoderDtype::Float16 => {
                if image_pixels >= F16_STRIPED_PLANES_MIN_PIXELS {
                    if let Some(formula) = self.transforms.f16_formula() {
                        return striped_planes::write_wire_images_striped(
                            self,
                            images,
                            first,
                            (w, h),
                            wire,
                            &formula,
                        );
                    }
                }
                if images.len().saturating_mul(image_pixels) <= DIRECT_F16_MAX_PIXELS {
                    return self.write_wire_images_direct(
                        images,
                        first,
                        (w, h),
                        wire,
                        image_bytes,
                        dtype,
                    );
                }
            }
            EncoderDtype::Float32 => {
                if image_pixels >= F32_STRIPED_PLANES_MIN_PIXELS {
                    if let Some(writer) = self.transforms.f32_writer() {
                        return striped_planes::write_wire_images_striped(
                            self,
                            images,
                            first,
                            (w, h),
                            wire,
                            &writer,
                        );
                    }
                }
                return self.write_wire_images_direct(
                    images,
                    first,
                    (w, h),
                    wire,
                    image_bytes,
                    dtype,
                );
            }
            EncoderDtype::Uint8 => {}
        }
        let mut tables = [[0u16; 256]; 3];
        if !WireWriter::fill_u16_table(&mut tables, &self.transforms.table, dtype) {
            return Err(TransformError::ShapeError(format!(
                "unsupported LLaVA wire dtype {dtype}"
            )));
        }
        let mut first = Some(first);
        let mut slots = wire.chunks_exact_mut(image_bytes.max(1));
        for image in images {
            let prepared = match first.take() {
                Some(prepared) => prepared,
                None => self.prepared_image(image)?,
            };
            let (pw, ph) = prepared.dimensions();
            if (pw, ph) != (w, h) {
                return Err(TransformError::InvalidShape {
                    expected: format!("[3, {h}, {w}]"),
                    actual: vec![3, ph as usize, pw as usize],
                });
            }
            if image_bytes > 0 {
                if let Some(slot) = slots.next() {
                    #[cfg(test)]
                    record_wire_road(|c| c.u16_table += 1);
                    let (_, _, raw) = rgb_bytes(&prepared);
                    let (rgb, _) = raw.as_chunks::<3>();
                    WireWriter::write_u16_planes(slot, rgb, &tables);
                }
            }
        }
        Ok(())
    }

    fn finish_wire(
        &self,
        wire: Vec<u8>,
        dtype: EncoderDtype,
        shape: [usize; 4],
        feature_token_counts: Vec<usize>,
        item_sizes: Vec<(u32, u32)>,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        let norm = PixelNorm {
            channel_block: shape[2] * shape[3],
            ..self.transforms.norm
        };
        let encoder_input = EncoderInput::wire(wire, dtype, shape.to_vec(), norm)
            .map_err(TransformError::ShapeError)?;
        Ok(PreprocessedEncoderInputs::new(
            encoder_input,
            feature_token_counts,
            item_sizes,
        ))
    }
}

fn hold_tensor_to_decoder_limit(width: u32, height: u32) -> Result<(), TransformError> {
    match buffer_over_decoder_limit(u64::from(width), u64::from(height), TENSOR_PIXEL_BYTES) {
        Some((bytes, limit)) => Err(TransformError::ShapeError(format!(
            "a {width}x{height} image becomes a float tensor of {bytes} bytes, above the {limit} bytes the image decoder admits for one decoded image"
        ))),
        None => Ok(()),
    }
}

impl VisionPreProcessor for LlavaProcessor {
    fn default_mean(&self) -> [f64; 3] {
        CLIP_MEAN
    }

    fn default_std(&self) -> [f64; 3] {
        CLIP_STD
    }

    fn preprocess(
        &self,
        images: &[&DynamicImage],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        TransformError::if_empty(images)?;

        let item_sizes: Vec<(u32, u32)> = images.iter().map(|img| img.dimensions()).collect();

        let tensors: Vec<Array3<f32>> = images
            .iter()
            .map(|img| self.process_one_image(img))
            .collect::<Result<_, _>>()?;

        let feature_token_counts: Vec<usize> = tensors
            .iter()
            .map(|tensor| {
                let (_channels, height, width) = tensor.dim();
                self.grid_tokens(width as u32, height as u32)
            })
            .collect();

        let encoder_input = stack_batch(tensors)?;

        Ok(PreprocessedEncoderInputs::new(
            encoder_input,
            feature_token_counts,
            item_sizes,
        ))
    }

    fn preprocess_wire(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        self.preprocess_into_wire(images, dtype)
    }

    /// A size with a side of zero counts the square target.
    fn calculate_num_tokens(&self, width: u32, height: u32) -> Result<usize, TransformError> {
        if width == 0 || height == 0 {
            let side = self.target_side();
            return Ok(self.grid_tokens(side, side));
        }
        let (width, height) = self.emitted_size(width, height);
        hold_tensor_to_decoder_limit(width, height)?;
        Ok(self.grid_tokens(width, height))
    }

    fn model_name(&self) -> &'static str {
        "llava"
    }

    fn get_processed_size(&self) -> Option<(u32, u32)> {
        let size = self.target_side();
        Some((size, size))
    }
}

/// LLaVA-NeXT image processor with anyres (multi-crop) support.
#[derive(Debug, Clone)]
pub struct LlavaNextProcessor {
    pub base: LlavaProcessor,
    pub image_grid_pinpoints: Vec<(u32, u32)>,
}

impl Default for LlavaNextProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl LlavaNextProcessor {
    pub(crate) fn from_configs(model_config: &Value, config: &PreProcessorConfig) -> Self {
        Self::from_config(model_config).with_preprocessor_config(config)
    }

    pub(crate) fn with_preprocessor_config(mut self, config: &PreProcessorConfig) -> Self {
        self.base.transforms = LlavaTransforms::new(config);
        self.with_formula_side()
    }

    /// Every constructor ends here.
    fn with_formula_side(mut self) -> Self {
        let (height, width) = self.sample_size();
        let transforms = &mut self.base.transforms;
        transforms.formula_side = (transforms.patch_formula.is_some()
            && takes_the_patch_formula(width, height))
        .then_some(width);
        self
    }

    pub(crate) fn validate(&self) -> Result<(), TransformError> {
        self.base.validate()?;
        let crop = self.sample_crop();
        let zero = if self.base.image_size == 0 {
            "image_size"
        } else if crop.0 == 0 || crop.1 == 0 {
            "crop_size (or size, when it is absent)"
        } else if self.base.target_side() == 0 {
            "size"
        } else {
            let (height, width) = self.sample_size();
            let bytes = [3, height as usize, width as usize, size_of::<f32>()]
                .iter()
                .try_fold(1_usize, |n, &d| n.checked_mul(d));
            return match bytes {
                Some(_) => Ok(()),
                None => Err(TransformError::ShapeError(format!(
                    "LLaVA-NeXT sample of {height}x{width} has more bytes than usize holds"
                ))),
            };
        };
        Err(TransformError::ShapeError(format!(
            "LLaVA-NeXT {zero} must be positive"
        )))
    }

    fn sample_crop(&self) -> (u32, u32) {
        let target = self.base.target_side();
        self.base.transforms.crop_size.unwrap_or((target, target))
    }

    fn sample_size(&self) -> (u32, u32) {
        if self.base.transforms.do_center_crop {
            self.sample_crop()
        } else {
            let target = self.base.target_side();
            (target, target)
        }
    }

    /// A sample that leaves the grid no row is counted by the target and the model's image size:
    /// the reference divides by zero there.
    fn feature_grid(&self, size: (u32, u32), best: (u32, u32)) -> ((u32, u32), (u32, u32)) {
        let patch_size = self.base.patch_size;
        let (sample_h, sample_w) = self.sample_size();
        let (best_w, best_h) = best;
        let (rows, columns) = (sample_h / patch_size, sample_w / patch_size);
        let grid_rows = rows * best_h.checked_div(sample_h).unwrap_or(0);
        if grid_rows != 0 {
            let grid_columns = columns * best_w.checked_div(sample_w).unwrap_or(0);
            return ((rows, columns), (grid_rows, grid_columns));
        }
        let npatches = self.base.target_side() / patch_size;
        let (grid_w, grid_h) = self.get_anyres_grid_shape(size);
        ((npatches, npatches), (npatches * grid_h, npatches * grid_w))
    }

    pub(crate) fn new() -> Self {
        Self {
            base: LlavaProcessor::new(),
            image_grid_pinpoints: DEFAULT_GRID_PINPOINTS.to_vec(),
        }
        .with_formula_side()
    }

    pub(crate) fn from_config(config: &Value) -> Self {
        let base = LlavaProcessor::from_config(config);

        let grid_pinpoints = config
            .get("image_grid_pinpoints")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|p| {
                        let pair = p.as_array()?;
                        // HF config stores pinpoints as [height, width]
                        let h = pair.first()?.as_u64()? as u32;
                        let w = pair.get(1)?.as_u64()? as u32;
                        Some((w, h))
                    })
                    .collect()
            })
            .unwrap_or_else(|| DEFAULT_GRID_PINPOINTS.to_vec());

        Self {
            base,
            image_grid_pinpoints: grid_pinpoints,
        }
        .with_formula_side()
    }

    pub(crate) fn select_best_resolution(&self, original_size: (u32, u32)) -> (u32, u32) {
        select_best_resolution(original_size, &self.image_grid_pinpoints)
    }

    pub(crate) fn get_anyres_grid_shape(&self, image_size: (u32, u32)) -> (u32, u32) {
        let (width, height) = self.select_best_resolution(image_size);
        (width / self.base.image_size, height / self.base.image_size)
    }

    fn resize_and_pad_image(&self, image: &DynamicImage, target: (u32, u32)) -> DynamicImage {
        resize_and_pad_image(image, target, self.base.transforms.filter)
    }

    #[expect(
        clippy::unused_self,
        reason = "method logically belongs to the processor; keeps API consistent"
    )]
    fn divide_to_samples(&self, image: &DynamicImage, side: u32) -> Vec<DynamicImage> {
        divide_to_samples(image, side)
    }

    fn patch_pixels<'a>(&self, image: &'a DynamicImage) -> Cow<'a, DynamicImage> {
        let transforms = &self.base.transforms;
        let filter = transforms.filter;

        let target_size = self.base.target_side();

        let resized = if transforms.do_resize {
            resize_as_reference(image, target_size, target_size, filter)
        } else {
            Cow::Borrowed(image)
        };

        if transforms.do_center_crop {
            if let Some((crop_h, crop_w)) = transforms.crop_size {
                crop_or_fill(resized, crop_w, crop_h)
            } else {
                resized
            }
        } else {
            resized
        }
    }

    fn samples(&self, images: &[&DynamicImage]) -> Result<NextSamples, TransformError> {
        TransformError::if_empty(images)?;

        let mut per_image: Vec<Vec<DynamicImage>> = Vec::with_capacity(images.len());
        let mut feature_token_counts = Vec::with_capacity(images.len());
        let mut item_sizes = Vec::with_capacity(images.len());

        let filter = self.base.transforms.filter;
        let target_size = self.base.target_side();
        // The reference cuts squares of the crop height.
        let (sample_side, _) = self.sample_crop();

        for image in images {
            let original_size = image.dimensions();
            item_sizes.push(original_size);

            let best_resolution = self.select_best_resolution(original_size);
            feature_token_counts.push(self.validate_image_tokens(image, best_resolution)?);
            let overview = resize_as_reference(image, target_size, target_size, filter);
            let image_padded = if let Some(paste) =
                overview_canvas_paste(original_size, best_resolution, target_size)
            {
                #[cfg(test)]
                record_wire_road(|c| c.next_samples_overview_reuse += 1);
                pad_dynamic_into_canvas(&overview, best_resolution, paste)
            } else {
                self.resize_and_pad_image(image, best_resolution)
            };

            let mut samples = vec![overview.into_owned()];
            samples.extend(self.divide_to_samples(&image_padded, sample_side));

            per_image.push(samples);
        }
        Ok(NextSamples {
            per_image,
            feature_token_counts,
            item_sizes,
        })
    }

    /// Checks non-bicubic destination buffers at the source's pixel layout before resizing, then
    /// counts tokens; a source wider than RGB can pass `calculate_num_tokens` and fail here.
    fn validate_image_tokens(
        &self,
        image: &DynamicImage,
        best: (u32, u32),
    ) -> Result<usize, TransformError> {
        let size = image.dimensions();
        let pixel_bytes = u64::from(image.color().bytes_per_pixel());
        let side = self.base.target_side();
        if self.base.transforms.filter != FilterType::CatmullRom && pixel_bytes > RGB_PIXEL_BYTES {
            let resized = padded_placement(size, best).0;
            let what = if resized == best {
                "LLaVA-NeXT canvas"
            } else {
                "LLaVA-NeXT resize"
            };
            for (dst, label) in [((side, side), "LLaVA-NeXT overview"), (resized, what)] {
                if size != dst {
                    check_pixel_limit(dst, pixel_bytes, label)?;
                }
            }
        }
        self.calculate_num_tokens(size.0, size.1)
    }

    fn plan_direct_batch(
        &self,
        images: &[&DynamicImage],
    ) -> Result<Option<NextDirectBatch>, TransformError> {
        TransformError::if_empty(images)?;
        let side = self.base.target_side();
        if !self.base.transforms.do_resize || side == 0 || self.sample_crop() != (side, side) {
            return Ok(None);
        }
        let mut plans = Vec::with_capacity(images.len());
        let mut feature_token_counts = Vec::with_capacity(images.len());
        let mut max_patches = 0usize;
        for image in images {
            let target = self.select_best_resolution(image.dimensions());
            feature_token_counts.push(self.validate_image_tokens(image, target)?);
            let (tw, th) = target;
            if tw == 0 || th == 0 || !tw.is_multiple_of(side) || !th.is_multiple_of(side) {
                return Ok(None);
            }
            let grid = ((tw / side) as usize, (th / side) as usize);
            max_patches = max_patches.max(grid.0 * grid.1 + 1);
            plans.push(NextCanvasPlan { target, grid });
        }
        Ok(Some(NextDirectBatch {
            side,
            max_patches,
            plans,
            feature_token_counts,
        }))
    }

    fn write_direct_wire(
        &self,
        images: &[&DynamicImage],
        batch: NextDirectBatch,
        dtype: EncoderDtype,
        mut write: impl FnMut(&mut [u8], &[u8], Option<NextCanvasPlan>),
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        let filter = self.base.transforms.filter;
        let overview_size = (batch.side, batch.side);
        self.write_direct_wire_with(
            images,
            batch,
            dtype,
            |overview_dst, tiles_dst, image, plan, overview| {
                write(overview_dst, overview.as_slice(), None);
                let canvas = if let Some(paste) =
                    overview_canvas_paste(image.dimensions(), plan.target, overview_size.0)
                {
                    #[cfg(test)]
                    record_wire_road(|c| c.next_overview_reuse += 1);
                    if paste == (0, 0) && plan.target == overview_size {
                        overview
                    } else {
                        let c = pad_rgb_into_canvas(
                            overview.as_slice(),
                            overview_size,
                            paste,
                            plan.target,
                        )?;
                        drop(overview);
                        c
                    }
                } else {
                    drop(overview);
                    resize_and_pad_canvas(image, plan.target, filter)?
                };
                write(tiles_dst, canvas.as_slice(), Some(plan));
                drop(canvas);
                Ok(())
            },
        )
    }

    #[inline]
    fn write_direct_placed_bf16(
        &self,
        images: &[&DynamicImage],
        batch: NextDirectBatch,
        formula: &PatchFormula,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        let (side, patch, filter) = (batch.side, batch.side as usize, self.base.transforms.filter);
        self.write_direct_wire_with(
            images,
            batch,
            EncoderDtype::BFloat16,
            |overview_dst, tiles_dst, image, plan, overview| {
                let ov_layout = PatchGrid {
                    image: (patch, patch),
                    grid: (1, 1),
                    patch,
                };
                formula.write(overview_dst, overview.as_slice(), &ov_layout);
                let _ = checked_rgb_len(plan.target, "LLaVA-NeXT canvas")?;
                #[cfg(test)]
                record_wire_road(|c| c.next_placed_grid += 1);
                let tile_grid = |sz| PatchGrid {
                    image: sz,
                    grid: plan.grid,
                    patch,
                };
                if let Some((px, py)) = overview_canvas_paste(image.dimensions(), plan.target, side)
                {
                    #[cfg(test)]
                    record_wire_road(|c| c.next_overview_reuse += 1);
                    let layout = tile_grid((patch, patch));
                    formula.write_placed(
                        tiles_dst,
                        overview.as_slice(),
                        &layout,
                        (px as usize, py as usize),
                    );
                    drop(overview);
                } else {
                    let ((new_w, new_h), paste) = padded_placement(image.dimensions(), plan.target);
                    drop(overview);
                    if new_w == 0 || new_h == 0 {
                        let empty = tile_grid((0, 0));
                        formula.write_placed(tiles_dst, &[], &empty, (0, 0));
                    } else {
                        let label = canvas_resize_label(resizes_into_canvas(
                            (new_w, new_h),
                            paste,
                            plan.target,
                            filter,
                        ));
                        let pic = resize_to_rgb_pooled(image, (new_w, new_h), filter, label)?;
                        let layout = tile_grid((new_w as usize, new_h as usize));
                        let origin = (paste.0 as usize, paste.1 as usize);
                        formula.write_placed(tiles_dst, pic.as_slice(), &layout, origin);
                        drop(pic);
                    }
                }
                Ok(())
            },
        )
    }

    fn write_direct_wire_with(
        &self,
        images: &[&DynamicImage],
        batch: NextDirectBatch,
        dtype: EncoderDtype,
        mut write_image: impl FnMut(
            &mut [u8],
            &mut [u8],
            &DynamicImage,
            NextCanvasPlan,
            RgbBuf<'_>,
        ) -> Result<(), TransformError>,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        assert_eq!(images.len(), batch.plans.len(), "one canvas plan per image");
        let side = batch.side as usize;
        let filter = self.base.transforms.filter;
        let shape = [images.len(), batch.max_patches, 3, side, side];
        let elem = dtype.element_size();
        let patch_bytes = batch_len(&[3, side, side], elem, "LLaVA-NeXT patch")?;
        let len = batch_len(&shape, elem, "LLaVA-NeXT patch output")?;
        let mut wire = take_pooled(len, "LLaVA-NeXT patch output")?;
        let written = (|| -> Result<(), TransformError> {
            let slots = wire.chunks_exact_mut(batch.max_patches * patch_bytes);
            for ((image, &plan), slot) in images.iter().zip(&batch.plans).zip(slots) {
                #[cfg(test)]
                record_wire_road(|c| c.next_direct_canvas += 1);
                let (overview_dst, rest) = slot.split_at_mut(patch_bytes);
                let overview_size = (batch.side, batch.side);
                let overview =
                    resize_to_rgb_pooled(image, overview_size, filter, "LLaVA-NeXT overview")?;
                let (tiles_dst, pad_dst) =
                    rest.split_at_mut(plan.grid.0 * plan.grid.1 * patch_bytes);
                write_image(overview_dst, tiles_dst, image, plan, overview)?;
                pad_dst.fill(0);
            }
            Ok(())
        })();
        if let Err(error) = written {
            buffer_pool::recycle(wire);
            return Err(error);
        }
        let norm = PixelNorm {
            channel_block: side * side,
            ..self.base.transforms.norm
        };
        let encoder_input = EncoderInput::wire(wire, dtype, shape.to_vec(), norm)
            .map_err(TransformError::ShapeError)?;
        Ok(with_image_sizes(
            encoder_input,
            batch.feature_token_counts,
            images.iter().map(|image| image.dimensions()).collect(),
        ))
    }

    /// [`VisionPreProcessor::preprocess_wire`] when the `bfloat16` patch formula
    /// does not apply: routes `float16` and `float32` through the striped planes
    /// writer when available, otherwise falls back to the table road.
    #[inline(never)]
    fn preprocess_wire_non_bf16(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        let (sample_h, sample_w) = self.sample_size();
        let sample_pixels = (sample_h as usize).saturating_mul(sample_w as usize);
        match dtype {
            EncoderDtype::Float16 => {
                if sample_pixels >= F16_STRIPED_PLANES_MIN_PIXELS {
                    if let Some(formula) = self.base.transforms.f16_formula() {
                        return Some(self.write_wire_by_planes(images, &formula));
                    }
                }
            }
            EncoderDtype::Float32 => {
                if sample_pixels >= F32_STRIPED_PLANES_MIN_PIXELS {
                    if let Some(writer) = self.base.transforms.f32_writer() {
                        return Some(self.write_wire_by_planes(images, &writer));
                    }
                }
            }
            EncoderDtype::BFloat16 | EncoderDtype::Uint8 => {}
        }
        self.preprocess_wire_by_table(images, dtype)
    }

    /// Writes every sample's three planes into a pooled wire through `writer`,
    /// out of line from the `bfloat16` patch formula road.
    #[inline(never)]
    fn write_wire_by_planes<W: striped_planes::PlaneFormula>(
        &self,
        images: &[&DynamicImage],
        writer: &W,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        let transforms = &self.base.transforms;
        if let Some(batch) = self.plan_direct_batch(images)? {
            let side = batch.side as usize;
            let splitter = RgbSplitter::detect();
            let mut scratch = [[0u8; PLANES_STRIP_PIXELS]; 3];
            return self.write_direct_wire(images, batch, W::DTYPE, |dst, rgb, plan| {
                let (canvas_w, grid) =
                    plan.map_or((side, (1, 1)), |p| (p.target.0 as usize, p.grid));
                let patch_bytes = dst.len() / (grid.0 * grid.1);
                for (index, slot) in dst.chunks_exact_mut(patch_bytes).enumerate() {
                    let origin = ((index % grid.0) * side, (index / grid.0) * side);
                    #[cfg(test)]
                    striped_planes::count_plane(W::DTYPE);
                    striped_planes::write_rgb_tile_planes_striped(
                        slot,
                        (rgb, canvas_w, origin, side),
                        splitter,
                        &mut scratch,
                        writer,
                        &transforms.table,
                    );
                }
            });
        }
        let samples = self.samples(images)?;
        let (wire, shape) = striped_planes::batch_patches_by_planes(
            &samples.per_image,
            writer,
            &transforms.table,
            |sample| self.patch_pixels(sample),
        )?;
        let norm = PixelNorm {
            channel_block: shape[3] * shape[4],
            ..transforms.norm
        };
        let encoder_input = EncoderInput::wire(wire, W::DTYPE, shape.to_vec(), norm)
            .map_err(TransformError::ShapeError)?;
        Ok(with_image_sizes(
            encoder_input,
            samples.feature_token_counts,
            samples.item_sizes,
        ))
    }

    #[inline(always)]
    fn preprocess_wire_by_table(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        let writer = WireWriter::of_table(&self.base.transforms.table, dtype)?;
        self.write_wire_by_table(images, &writer, dtype)
    }

    #[expect(
        clippy::unnecessary_wraps,
        reason = "the caller's answer is this `Option`, so the walk writes it in place"
    )]
    #[inline(never)]
    fn write_wire_by_table(
        &self,
        images: &[&DynamicImage],
        writer: &WireWriter,
        dtype: EncoderDtype,
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        let transforms = &self.base.transforms;
        Some(self.samples(images).and_then(|samples| {
            let (wire, shape) = batch_patches_into_wire(&samples.per_image, writer, |sample| {
                self.patch_pixels(sample)
            })?;
            let norm = PixelNorm {
                channel_block: shape[3] * shape[4],
                ..transforms.norm
            };
            let encoder_input = EncoderInput::wire(wire, dtype, shape.to_vec(), norm)
                .map_err(TransformError::ShapeError)?;
            Ok(with_image_sizes(
                encoder_input,
                samples.feature_token_counts,
                samples.item_sizes,
            ))
        }))
    }

    #[inline(always)]
    fn takes_patch_formula(&self, dtype: EncoderDtype) -> bool {
        dtype == EncoderDtype::BFloat16 && self.base.transforms.formula_side.is_some()
    }

    /// The model geometry is a public field and can change after construction; where the sample
    /// size is no longer the settled side, the table writes it.
    #[inline(never)]
    fn preprocess_wire_by_formula(
        &self,
        images: &[&DynamicImage],
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        let transforms = &self.base.transforms;
        let (Some(side), Some(formula)) = (transforms.formula_side, &transforms.patch_formula)
        else {
            return self.preprocess_wire_by_table(images, EncoderDtype::BFloat16);
        };
        if self.sample_size() != (side, side) {
            return self.preprocess_wire_by_table(images, EncoderDtype::BFloat16);
        }
        match self.plan_direct_batch(images) {
            Ok(Some(batch)) => {
                return Some(self.write_direct_placed_bf16(images, batch, formula));
            }
            Err(error) => return Some(Err(error)),
            Ok(None) => {}
        }
        Some(self.samples(images).and_then(|samples| {
            let (wire, shape) =
                batch_patches_by_formula(&samples.per_image, formula, side, |sample| {
                    self.patch_pixels(sample)
                })?;
            let norm = PixelNorm {
                channel_block: shape[3] * shape[4],
                ..transforms.norm
            };
            let encoder_input =
                EncoderInput::wire(wire, EncoderDtype::BFloat16, shape.to_vec(), norm)
                    .map_err(TransformError::ShapeError)?;
            Ok(with_image_sizes(
                encoder_input,
                samples.feature_token_counts,
                samples.item_sizes,
            ))
        }))
    }
}

enum RgbBuf<'a> {
    Borrowed(&'a [u8]),
    Recycled(Vec<u8>),
}

impl Drop for RgbBuf<'_> {
    fn drop(&mut self) {
        if let Self::Recycled(buf) = self {
            buffer_pool::recycle(std::mem::take(buf));
        }
    }
}

impl RgbBuf<'_> {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Borrowed(slice) => slice,
            Self::Recycled(vec) => vec,
        }
    }
}

#[derive(Clone, Copy)]
struct NextCanvasPlan {
    target: (u32, u32),
    grid: (usize, usize),
}

struct NextDirectBatch {
    side: u32,
    max_patches: usize,
    plans: Vec<NextCanvasPlan>,
    feature_token_counts: Vec<usize>,
}

struct NextSamples {
    per_image: Vec<Vec<DynamicImage>>,
    feature_token_counts: Vec<usize>,
    item_sizes: Vec<(u32, u32)>,
}

/// The `image_sizes` tensor is `[num_images, 2]` in (height, width) order, matching the HF
/// LlavaNextImageProcessor output the engine expects.
fn with_image_sizes(
    encoder_input: EncoderInput,
    feature_token_counts: Vec<usize>,
    item_sizes: Vec<(u32, u32)>,
) -> PreprocessedEncoderInputs {
    let num_images = item_sizes.len();
    let image_sizes_flat: Vec<i64> = item_sizes
        .iter()
        .flat_map(|&(w, h)| [h as i64, w as i64])
        .collect();
    let mut result =
        PreprocessedEncoderInputs::new(encoder_input, feature_token_counts, item_sizes);
    result.model_specific.insert(
        "image_sizes".to_string(),
        ModelSpecificValue::int_2d(image_sizes_flat, num_images, 2),
    );
    result
}

impl VisionPreProcessor for LlavaNextProcessor {
    fn default_mean(&self) -> [f64; 3] {
        CLIP_MEAN
    }

    fn default_std(&self) -> [f64; 3] {
        CLIP_STD
    }

    fn preprocess(
        &self,
        images: &[&DynamicImage],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        let samples = self.samples(images)?;

        // Build 5D encoder_input [num_images, max_patches, C, H, W] matching the
        // HF LlavaNextImageProcessor output the engine expects with Batched layout.
        let table = &self.base.transforms.table;
        let encoder_input = batch_patches(&samples.per_image, table, |sample| {
            self.patch_pixels(sample)
        })?;
        Ok(with_image_sizes(
            encoder_input.into(),
            samples.feature_token_counts,
            samples.item_sizes,
        ))
    }

    fn preprocess_wire(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        if self.takes_patch_formula(dtype) {
            return self.preprocess_wire_by_formula(images);
        }
        self.preprocess_wire_non_bf16(images, dtype)
    }

    /// Holds the RGB overview and canvas destination limits only; this method does not receive
    /// the source pixel layout, so a wider-than-RGB source on a non-bicubic filter can pass here
    /// and be refused with `ShapeError` during preprocessing.
    fn calculate_num_tokens(&self, width: u32, height: u32) -> Result<usize, TransformError> {
        let side = self.base.target_side();
        check_pixel_limit((side, side), RGB_PIXEL_BYTES, "LLaVA-NeXT overview")?;
        let best = self.select_best_resolution((width, height));
        check_pixel_limit(best, RGB_PIXEL_BYTES, "LLaVA-NeXT canvas")?;
        let ((sample_rows, sample_columns), (grid_rows, grid_columns)) =
            self.feature_grid((width, height), best);

        let base_features = sample_rows as usize * sample_columns as usize;

        // Unpadded dimensions as the reference's `_get_unpadded_features`: double precision,
        // rounded to seven decimals and truncated; the engine refuses mismatched placeholder
        // counts.
        let current_w = f64::from(grid_columns);
        let current_h = f64::from(grid_rows);
        let aspect_ratio = f64::from(width) / f64::from(height);
        let current_aspect = current_w / current_h;

        let (feat_h, feat_w) = if aspect_ratio > current_aspect {
            let new_h = unpadded_side(f64::from(height) * (current_w / f64::from(width)));
            let padding = ((current_h - new_h) / 2.0).floor();
            (current_h - 2.0 * padding, current_w)
        } else {
            let new_w = unpadded_side(f64::from(width) * (current_h / f64::from(height)));
            let padding = ((current_w - new_w) / 2.0).floor();
            (current_h, current_w - 2.0 * padding)
        };

        let unpadded_features = (feat_h * feat_w) as usize;
        let newline_features = feat_h as usize; // one newline token per row

        Ok(unpadded_features + newline_features + base_features)
    }

    fn model_name(&self) -> &'static str {
        "llava-next"
    }

    fn get_processed_size(&self) -> Option<(u32, u32)> {
        let size = self.base.target_side();
        Some((size, size))
    }
}

// ============================================================================
// Helper Functions (ported from mistral.rs)
// ============================================================================

fn select_best_resolution(
    original_size: (u32, u32),
    possible_resolutions: &[(u32, u32)],
) -> (u32, u32) {
    let (original_width, original_height) = original_size;
    let mut best_fit = (0, 0);
    // The reference's arithmetic: double precision, truncation to integers.
    let original_width_f = f64::from(original_width);
    let original_height_f = f64::from(original_height);
    let mut max_effective_resolution = 0_u64;
    let mut min_wasted_resolution = u64::MAX;

    for &(width, height) in possible_resolutions {
        let scale =
            (f64::from(width) / original_width_f).min(f64::from(height) / original_height_f);
        let (downscaled_width, downscaled_height) = (
            (original_width_f * scale) as u64,
            (original_height_f * scale) as u64,
        );
        let effective_resolution = std::cmp::min(
            downscaled_width.saturating_mul(downscaled_height),
            u64::from(original_width) * u64::from(original_height),
        );
        let wasted_resolution =
            (u64::from(width) * u64::from(height)).saturating_sub(effective_resolution);

        if effective_resolution > max_effective_resolution
            || (effective_resolution == max_effective_resolution
                && wasted_resolution < min_wasted_resolution)
        {
            best_fit = (width, height);
            max_effective_resolution = effective_resolution;
            min_wasted_resolution = wasted_resolution;
        }
    }
    best_fit
}

/// The reference's `int(round(x, 7))`: a value under half of 1e-7 below an integer counts as that
/// integer, anything else rounds down.
fn unpadded_side(value: f64) -> f64 {
    ((value * 1e7).round() / 1e7).floor()
}

fn padded_placement(
    (original_width, original_height): (u32, u32),
    (target_width, target_height): (u32, u32),
) -> ((u32, u32), (u32, u32)) {
    // The reference's arithmetic: double precision, the ceiling to an integer.
    let scale_w = f64::from(target_width) / f64::from(original_width);
    let scale_h = f64::from(target_height) / f64::from(original_height);

    let (new_width, new_height) = if scale_w < scale_h {
        (
            target_width,
            std::cmp::min(
                (f64::from(original_height) * scale_w).ceil() as u32,
                target_height,
            ),
        )
    } else {
        (
            std::cmp::min(
                (f64::from(original_width) * scale_h).ceil() as u32,
                target_width,
            ),
            target_height,
        )
    };

    let paste_x = (target_width - new_width) / 2;
    let paste_y = (target_height - new_height) / 2;
    ((new_width, new_height), (paste_x, paste_y))
}

#[inline(always)]
fn overview_canvas_paste(size: (u32, u32), target: (u32, u32), side: u32) -> Option<(u32, u32)> {
    let (scaled, paste) = padded_placement(size, target);
    (scaled == (side, side)).then_some(paste)
}

/// Converts a pre-resized image to RGB8 and centers it on a black canvas without resampling.
fn pad_dynamic_into_canvas(
    resized: &DynamicImage,
    (target_width, target_height): (u32, u32),
    (paste_x, paste_y): (u32, u32),
) -> DynamicImage {
    // An alpha channel is dropped as the reference's RGB conversion drops it, at every size, so
    // nothing blends over the black canvas.
    let rgb = match resized {
        DynamicImage::ImageRgb8(rgb) => Cow::Borrowed(rgb),
        other => Cow::Owned(other.to_rgb8()),
    };
    DynamicImage::ImageRgb8(paste_rgb(
        &rgb,
        target_width,
        target_height,
        paste_x,
        paste_y,
        [0, 0, 0],
    ))
}

fn resize_and_pad_image(
    image: &DynamicImage,
    target: (u32, u32),
    filter: FilterType,
) -> DynamicImage {
    let ((new_width, new_height), paste) = padded_placement(image.dimensions(), target);
    let resized = resize_as_reference(image, new_width, new_height, filter);
    pad_dynamic_into_canvas(&resized, target, paste)
}

fn check_pixel_limit(size: (u32, u32), pixel_bytes: u64, what: &str) -> Result<(), TransformError> {
    if let Some((_, limit)) =
        buffer_over_decoder_limit(u64::from(size.0), u64::from(size.1), pixel_bytes)
    {
        let bytes = u128::from(size.0) * u128::from(size.1) * u128::from(pixel_bytes);
        return Err(TransformError::ShapeError(format!(
            "{what} ({}x{}) needs {bytes} bytes, above the {limit} bytes decoder limit",
            size.0, size.1
        )));
    }
    Ok(())
}

fn checked_rgb_len(size: (u32, u32), what: &str) -> Result<usize, TransformError> {
    check_pixel_limit(size, RGB_PIXEL_BYTES, what)?;
    batch_len(&[size.0 as usize, size.1 as usize], 3, what)
}

fn take_pooled(len: usize, what: &str) -> Result<Vec<u8>, TransformError> {
    #[cfg(test)]
    tests::maybe_fail_take(what)?;
    buffer_pool::try_take(len)
        .map_err(|error| TransformError::ReserveRefused(format!("cannot reserve {what}: {error}")))
}

fn resize_to_rgb_pooled<'a>(
    image: &'a DynamicImage,
    (width, height): (u32, u32),
    filter: FilterType,
    what: &str,
) -> Result<RgbBuf<'a>, TransformError> {
    let bytes = checked_rgb_len((width, height), what)?;
    if image.dimensions() == (width, height) {
        if let DynamicImage::ImageRgb8(rgb) = image {
            return Ok(RgbBuf::Borrowed(&rgb.as_raw()[..bytes]));
        }
    }
    let mut out = take_pooled(bytes, what)?;
    if image.dimensions() == (width, height) {
        out.copy_from_slice(&rgb_bytes(image).2);
    } else if filter == FilterType::CatmullRom {
        resize_bicubic_torch_aa_into(image, width, height, &mut out);
    } else {
        out.copy_from_slice(&rgb_bytes(&resize(image, width, height, filter)).2);
    }
    Ok(RgbBuf::Recycled(out))
}

/// Writes every byte of a black-padded pooled RGB canvas from a pre-resized image; pooled buffers
/// arrive unzeroed, so all four margin bands are filled explicitly.
fn pad_rgb_into_canvas(
    src: &[u8],
    (new_w, new_h): (u32, u32),
    (paste_x, paste_y): (u32, u32),
    target: (u32, u32),
) -> Result<RgbBuf<'static>, TransformError> {
    assert_eq!(
        Some(src.len()),
        (new_w as usize)
            .checked_mul(new_h as usize)
            .and_then(|pixels| pixels.checked_mul(3)),
        "canvas RGB slice length mismatch"
    );
    let canvas_bytes = checked_rgb_len(target, "LLaVA-NeXT canvas")?;
    let mut canvas = take_pooled(canvas_bytes, "LLaVA-NeXT canvas")?;
    let row_bytes = target.0 as usize * 3;
    let (top_bytes, pic_bytes) = (paste_y as usize * row_bytes, new_h as usize * row_bytes);
    if paste_x == 0 && new_w == target.0 {
        canvas[top_bytes..top_bytes + pic_bytes].copy_from_slice(src);
    } else {
        let (src_row_bytes, left_bytes) = (new_w as usize * 3, paste_x as usize * 3);
        for (dst_row, src_row) in canvas[top_bytes..top_bytes + pic_bytes]
            .chunks_exact_mut(row_bytes)
            .zip(src.chunks_exact(src_row_bytes))
        {
            dst_row[..left_bytes].fill(0);
            dst_row[left_bytes..left_bytes + src_row_bytes].copy_from_slice(src_row);
            dst_row[left_bytes + src_row_bytes..].fill(0);
        }
    }
    canvas[..top_bytes].fill(0);
    canvas[top_bytes + pic_bytes..].fill(0);
    Ok(RgbBuf::Recycled(canvas))
}

/// Whether the picture is resized directly into (or already fills) the canvas-sized buffer.
#[inline]
fn resizes_into_canvas(
    scaled: (u32, u32),
    paste: (u32, u32),
    target: (u32, u32),
    filter: FilterType,
) -> bool {
    (paste == (0, 0) && scaled == target)
        || (paste.0 == 0 && scaled.0 == target.0 && filter == FilterType::CatmullRom)
}

#[inline]
fn canvas_resize_label(into_canvas: bool) -> &'static str {
    if into_canvas {
        "LLaVA-NeXT canvas"
    } else {
        "LLaVA-NeXT resize"
    }
}

/// Resizes `image` to fit inside `target` and writes every byte of the black-padded RGB canvas
/// into a fallibly reserved pooled buffer without zero-filling picture bytes.
fn resize_and_pad_canvas(
    image: &DynamicImage,
    target: (u32, u32),
    filter: FilterType,
) -> Result<RgbBuf<'_>, TransformError> {
    let canvas_bytes = checked_rgb_len(target, "LLaVA-NeXT canvas")?;
    let ((new_w, new_h), (paste_x, paste_y)) = padded_placement(image.dimensions(), target);
    if paste_x == 0 && paste_y == 0 && (new_w, new_h) == target {
        return resize_to_rgb_pooled(image, target, filter, "LLaVA-NeXT canvas");
    }
    if new_w == 0 || new_h == 0 {
        let mut canvas = take_pooled(canvas_bytes, "LLaVA-NeXT canvas")?;
        canvas.fill(0);
        return Ok(RgbBuf::Recycled(canvas));
    }
    let into_canvas = resizes_into_canvas((new_w, new_h), (paste_x, paste_y), target, filter);
    let label = canvas_resize_label(into_canvas);
    if into_canvas {
        let row_bytes = target.0 as usize * 3;
        let (top_bytes, pic_bytes) = (paste_y as usize * row_bytes, new_h as usize * row_bytes);
        let mut canvas = take_pooled(canvas_bytes, label)?;
        let dst = &mut canvas[top_bytes..top_bytes + pic_bytes];
        resize_bicubic_torch_aa_into(image, new_w, new_h, dst);
        canvas[..top_bytes].fill(0);
        canvas[top_bytes + pic_bytes..].fill(0);
        return Ok(RgbBuf::Recycled(canvas));
    }
    let resized = resize_to_rgb_pooled(image, (new_w, new_h), filter, label)?;
    pad_rgb_into_canvas(
        resized.as_slice(),
        (new_w, new_h),
        (paste_x, paste_y),
        target,
    )
}

/// The long side is `size * long / short` truncated (the reference's `int()`), not rounded; one
/// pixel moves every sample of the resize and crop.
fn shortest_edge_size((width, height): (u32, u32), size: u32) -> (u32, u32) {
    let (short, long) = if width <= height {
        (width, height)
    } else {
        (height, width)
    };
    let long = ((u64::from(size) * u64::from(long)) as f64 / f64::from(short)) as u32;
    if width <= height {
        (size, long)
    } else {
        (long, size)
    }
}

/// The reference's bicubic is torchvision's `uint8` antialiased kernel, which the SIMD Catmull-Rom
/// does not reproduce.
fn resize_as_reference(
    image: &DynamicImage,
    width: u32,
    height: u32,
    filter: FilterType,
) -> Cow<'_, DynamicImage> {
    if image.dimensions() == (width, height) {
        return Cow::Borrowed(image);
    }
    Cow::Owned(if filter == FilterType::CatmullRom {
        resize_bicubic_torch_aa(image, width, height)
    } else {
        resize(image, width, height, filter)
    })
}

fn divide_to_samples(image: &DynamicImage, side: u32) -> Vec<DynamicImage> {
    let (width, height) = image.dimensions();
    let mut samples = Vec::new();

    for y in (0..height).step_by(side as usize) {
        for x in (0..width).step_by(side as usize) {
            let patch = match image {
                DynamicImage::ImageRgb8(rgb) => {
                    DynamicImage::ImageRgb8(crop_rgb(rgb, x, y, side, side))
                }
                other => other.crop_imm(x, y, side, side),
            };
            samples.push(patch);
        }
    }
    samples
}

/// Center crop of the reference's default backend: a longer side is cut, a shorter one filled with
/// zeros (lower half of the gap before), before rescale, so a fill reads as black.
fn crop_or_fill(image: Cow<'_, DynamicImage>, crop_w: u32, crop_h: u32) -> Cow<'_, DynamicImage> {
    let (width, height) = image.dimensions();
    if (width, height) == (crop_w, crop_h) {
        return image;
    }
    let cut = if width > crop_w || height > crop_h {
        Cow::Owned(center_crop(&image, crop_w, crop_h))
    } else {
        image
    };
    let (width, height) = cut.dimensions();
    if (width, height) == (crop_w, crop_h) {
        return cut;
    }
    let rgb = match &*cut {
        DynamicImage::ImageRgb8(rgb) => Cow::Borrowed(rgb),
        other => Cow::Owned(other.to_rgb8()),
    };
    Cow::Owned(DynamicImage::ImageRgb8(paste_rgb(
        &rgb,
        crop_w,
        crop_h,
        (crop_w - width) / 2,
        (crop_h - height) / 2,
        [0, 0, 0],
    )))
}

fn batch_patches<'a>(
    samples_per_image: &'a [Vec<DynamicImage>],
    table: &[[f32; 256]; 3],
    mut pixels: impl FnMut(&'a DynamicImage) -> Cow<'a, DynamicImage>,
) -> Result<ndarray::Array5<f32>, TransformError> {
    let num_images = samples_per_image.len();
    let max_patches = samples_per_image.iter().map(Vec::len).max().unwrap_or(0);
    let mut first = samples_per_image.iter().flatten().next().map(&mut pixels);
    let Some((w, h)) = first.as_ref().map(|patch| patch.dimensions()) else {
        return Err(TransformError::EmptyBatch);
    };
    let shape = [num_images, max_patches, 3, h as usize, w as usize];
    let len = batch_len(&shape, 1, "LLaVA-NeXT patch output")?;
    let patch_len = 3 * h as usize * w as usize;
    // From the float pool: the batch is sent from another thread than this
    // one, and its storage comes round by the pool's shelf.
    let mut data = scratch::try_take_f32_cap(len).map_err(|error| {
        TransformError::ReserveRefused(format!("cannot reserve LLaVA-NeXT patch output: {error}"))
    })?;
    for samples in samples_per_image {
        for sample in samples {
            let patch = first.take().unwrap_or_else(|| pixels(sample));
            let (patch_w, patch_h) = patch.dimensions();
            if (patch_w, patch_h) != (w, h) {
                return Err(TransformError::InvalidShape {
                    expected: format!("[3, {h}, {w}]"),
                    actual: vec![3, patch_h as usize, patch_w as usize],
                });
            }
            let (_, _, raw) = rgb_bytes(&patch);
            extend_planes_by_table(&mut data, &raw, table);
        }
        data.resize(data.len() + (max_patches - samples.len()) * patch_len, 0.0);
    }
    #[expect(
        clippy::expect_used,
        reason = "data holds num_images * max_patches * 3 * h * w elements by construction"
    )]
    let tensor =
        ndarray::Array5::from_shape_vec(shape, data).expect("patch tensor matches its shape");
    Ok(tensor)
}

fn batch_patches_into_wire<'a>(
    samples_per_image: &'a [Vec<DynamicImage>],
    writer: &WireWriter,
    mut pixels: impl FnMut(&'a DynamicImage) -> Cow<'a, DynamicImage>,
) -> Result<(Vec<u8>, [usize; 5]), TransformError> {
    let num_images = samples_per_image.len();
    let max_patches = samples_per_image.iter().map(Vec::len).max().unwrap_or(0);
    let mut first = samples_per_image.iter().flatten().next().map(&mut pixels);
    let Some((w, h)) = first.as_ref().map(|patch| patch.dimensions()) else {
        return Err(TransformError::EmptyBatch);
    };
    let shape = [num_images, max_patches, 3, h as usize, w as usize];
    let len = batch_len(&shape, writer.element_size(), "LLaVA-NeXT patch output")?;
    let plane_bytes = h as usize * w as usize * writer.element_size();
    // A pooled buffer: its bytes are a previous request's until the planes
    // and the padding are written, and the two cover it.
    let mut wire = buffer_pool::try_take(len).map_err(|error| {
        TransformError::ReserveRefused(format!("cannot reserve LLaVA-NeXT patch output: {error}"))
    })?;
    let mut planes = wire.chunks_exact_mut(plane_bytes.max(1));
    for samples in samples_per_image {
        for sample in samples {
            let patch = first.take().unwrap_or_else(|| pixels(sample));
            let (patch_w, patch_h) = patch.dimensions();
            if (patch_w, patch_h) != (w, h) {
                return Err(TransformError::InvalidShape {
                    expected: format!("[3, {h}, {w}]"),
                    actual: vec![3, patch_h as usize, patch_w as usize],
                });
            }
            let (_, _, raw) = rgb_bytes(&patch);
            let (rgb, _) = raw.as_chunks::<3>();
            #[cfg(test)]
            record_wire_road(|c| c.next_table += 1);
            for (channel, plane) in planes.by_ref().take(3).enumerate() {
                writer.write_channel(plane, rgb, channel);
            }
        }
        for plane in planes.by_ref().take(3 * (max_patches - samples.len())) {
            plane.fill(0);
        }
    }
    Ok((wire, shape))
}

/// Out-of-line `#[inline(never)]` striped `float16`/`float32` plane writers;
/// submodule separation also preserved `write_batch_wire`'s measured layout
/// (not a CGU guarantee).
mod striped_planes {
    use super::{
        batch_len, buffer_pool, f32_to_f16_bits, rgb_bytes, Cow, DynamicImage, EncoderDtype,
        F16Formula, F32Formula, GenericImageView, LlavaProcessor, RgbSplitter, StripWriter,
        TransformError, PLANES_STRIP_PIXELS,
    };

    /// Ties a striped plane formula to its wire dtype and indexed tail encoding.
    pub(super) trait PlaneFormula: StripWriter {
        const DTYPE: EncoderDtype;
        fn write_tail(planes: [&mut [u8]; 3], tail_rgb: &[[u8; 3]], table: &[[f32; 256]; 3]);
    }

    impl PlaneFormula for F16Formula {
        const DTYPE: EncoderDtype = EncoderDtype::Float16;
        #[inline(always)]
        fn write_tail(planes: [&mut [u8]; 3], tail_rgb: &[[u8; 3]], table: &[[f32; 256]; 3]) {
            let [r, g, b] = planes.map(|p| p.as_chunks_mut::<2>().0);
            for (i, &p) in tail_rgb.iter().enumerate() {
                r[i] = f32_to_f16_bits(table[0][usize::from(p[0])]).to_le_bytes();
                g[i] = f32_to_f16_bits(table[1][usize::from(p[1])]).to_le_bytes();
                b[i] = f32_to_f16_bits(table[2][usize::from(p[2])]).to_le_bytes();
            }
        }
    }

    impl PlaneFormula for F32Formula {
        const DTYPE: EncoderDtype = EncoderDtype::Float32;
        #[inline(always)]
        fn write_tail(planes: [&mut [u8]; 3], tail_rgb: &[[u8; 3]], table: &[[f32; 256]; 3]) {
            let [r, g, b] = planes.map(|p| p.as_chunks_mut::<4>().0);
            for (i, &p) in tail_rgb.iter().enumerate() {
                r[i] = table[0][usize::from(p[0])].to_le_bytes();
                g[i] = table[1][usize::from(p[1])].to_le_bytes();
                b[i] = table[2][usize::from(p[2])].to_le_bytes();
            }
        }
    }

    #[cfg(test)]
    pub(super) fn count_plane(dtype: EncoderDtype) {
        super::record_wire_road(|c| match dtype {
            EncoderDtype::Float16 => c.f16_planes += 1,
            _ => c.f32_planes += 1,
        });
    }

    /// Writes each image's `[3, h, w]` planes into `wire` through stack-strip
    /// channel splitting and `writer`, out of line from the `bfloat16` roads.
    #[inline(never)]
    pub(super) fn write_wire_images_striped<W: PlaneFormula>(
        processor: &LlavaProcessor,
        images: &[&DynamicImage],
        first: Cow<'_, DynamicImage>,
        (w, h): (u32, u32),
        wire: &mut [u8],
        writer: &W,
    ) -> Result<(), TransformError> {
        let image_bytes = 3 * w as usize * h as usize * W::DTYPE.element_size();
        debug_assert_eq!(wire.len(), images.len() * image_bytes);
        let splitter = RgbSplitter::detect();
        let mut scratch = [[0u8; PLANES_STRIP_PIXELS]; 3];
        let mut first = Some(first);
        let mut slots = wire.chunks_exact_mut(image_bytes.max(1));
        for image in images {
            let prepared = match first.take() {
                Some(prepared) => prepared,
                None => processor.prepared_image(image)?,
            };
            let (pw, ph) = prepared.dimensions();
            if (pw, ph) != (w, h) {
                return Err(TransformError::InvalidShape {
                    expected: format!("[3, {h}, {w}]"),
                    actual: vec![3, ph as usize, pw as usize],
                });
            }
            if image_bytes > 0 {
                if let Some(slot) = slots.next() {
                    #[cfg(test)]
                    count_plane(W::DTYPE);
                    let (_, _, raw) = rgb_bytes(&prepared);
                    write_rgb_planes_striped(
                        slot,
                        &raw,
                        splitter,
                        &mut scratch,
                        writer,
                        &processor.transforms.table,
                    );
                }
            }
        }
        Ok(())
    }

    /// Splits interleaved RGB `raw` in stack-resident 16-pixel-aligned strips
    /// through `writer`, writing any `1..=15` leftover pixels via `W::write_tail`.
    #[inline(always)]
    fn write_rgb_row_striped<W: PlaneFormula>(
        [r_plane, g_plane, b_plane]: [&mut [u8]; 3],
        raw: &[u8],
        splitter: RgbSplitter,
        scratch: &mut [[u8; PLANES_STRIP_PIXELS]; 3],
        writer: &W,
        table: &[[f32; 256]; 3],
    ) {
        let pixels = raw.len() / 3;
        let elem = W::DTYPE.element_size();
        let [r_buf, g_buf, b_buf] = scratch;
        let vec_pixels = pixels & !15;
        let mut offset = 0;
        while offset < vec_pixels {
            let n = (vec_pixels - offset).min(PLANES_STRIP_PIXELS);
            let rgb_start = offset * 3;
            let out_start = offset * elem;
            let out_end = out_start + n * elem;
            splitter.split(
                &raw[rgb_start..rgb_start + n * 3],
                &mut r_buf[..n],
                &mut g_buf[..n],
                &mut b_buf[..n],
            );
            writer.write_run(&mut r_plane[out_start..out_end], &r_buf[..n], 0);
            writer.write_run(&mut g_plane[out_start..out_end], &g_buf[..n], 1);
            writer.write_run(&mut b_plane[out_start..out_end], &b_buf[..n], 2);
            offset += n;
        }
        let tail_pixels = pixels - vec_pixels;
        if tail_pixels > 0 {
            #[cfg(test)]
            super::record_wire_road(|c| c.striped_tail_pixels += tail_pixels);
            let (tail_rgb, _) = raw[vec_pixels * 3..].as_chunks::<3>();
            let out_off = vec_pixels * elem;
            W::write_tail(
                [
                    &mut r_plane[out_off..],
                    &mut g_plane[out_off..],
                    &mut b_plane[out_off..],
                ],
                &tail_rgb[..tail_pixels],
                table,
            );
        }
    }

    pub(super) fn write_rgb_planes_striped<W: PlaneFormula>(
        dst: &mut [u8],
        raw: &[u8],
        splitter: RgbSplitter,
        scratch: &mut [[u8; PLANES_STRIP_PIXELS]; 3],
        writer: &W,
        table: &[[f32; 256]; 3],
    ) {
        let pixels = raw.len() / 3;
        let plane_bytes = pixels * W::DTYPE.element_size();
        assert_eq!(raw.len(), pixels * 3, "packed RGB plane input mismatch");
        assert_eq!(dst.len(), 3 * plane_bytes, "destination length mismatch");
        if pixels == 0 {
            return;
        }
        let (r_plane, rest) = dst.split_at_mut(plane_bytes);
        let (g_plane, b_plane) = rest.split_at_mut(plane_bytes);
        let planes = [r_plane, g_plane, b_plane];
        write_rgb_row_striped(planes, raw, splitter, scratch, writer, table);
    }

    pub(super) fn write_rgb_tile_planes_striped<W: PlaneFormula>(
        dst: &mut [u8],
        (canvas, canvas_w, origin, side): (&[u8], usize, (usize, usize), usize),
        splitter: RgbSplitter,
        scratch: &mut [[u8; PLANES_STRIP_PIXELS]; 3],
        writer: &W,
        table: &[[f32; 256]; 3],
    ) {
        let elem = W::DTYPE.element_size();
        let (plane_bytes, row_bytes) = (side * side * elem, side * elem);
        assert_eq!(dst.len(), 3 * plane_bytes, "destination length mismatch");
        let (r_plane, rest) = dst.split_at_mut(plane_bytes);
        let (g_plane, b_plane) = rest.split_at_mut(plane_bytes);
        for dy in 0..side {
            let src_row = &canvas[((origin.1 + dy) * canvas_w + origin.0) * 3..][..side * 3];
            let out = dy * row_bytes..(dy + 1) * row_bytes;
            let planes = [
                &mut r_plane[out.clone()],
                &mut g_plane[out.clone()],
                &mut b_plane[out],
            ];
            write_rgb_row_striped(planes, src_row, splitter, scratch, writer, table);
        }
    }

    /// [`super::batch_patches_into_wire`] written through stack-strip splitting
    /// and `writer`, preserving patch preparation and wire reservation order.
    pub(super) fn batch_patches_by_planes<'a, W: PlaneFormula>(
        samples_per_image: &'a [Vec<DynamicImage>],
        writer: &W,
        table: &[[f32; 256]; 3],
        mut pixels: impl FnMut(&'a DynamicImage) -> Cow<'a, DynamicImage>,
    ) -> Result<(Vec<u8>, [usize; 5]), TransformError> {
        let num_images = samples_per_image.len();
        let max_patches = samples_per_image.iter().map(Vec::len).max().unwrap_or(0);
        let mut first = samples_per_image.iter().flatten().next().map(&mut pixels);
        let Some((w, h)) = first.as_ref().map(|patch| patch.dimensions()) else {
            return Err(TransformError::EmptyBatch);
        };
        let shape = [num_images, max_patches, 3, h as usize, w as usize];
        let elem = W::DTYPE.element_size();
        let len = batch_len(&shape, elem, "LLaVA-NeXT patch output")?;
        let patch_bytes = 3 * h as usize * w as usize * elem;
        let mut wire = buffer_pool::try_take(len).map_err(|error| {
            TransformError::ReserveRefused(format!(
                "cannot reserve LLaVA-NeXT patch output: {error}"
            ))
        })?;
        let splitter = RgbSplitter::detect();
        let mut scratch = [[0u8; PLANES_STRIP_PIXELS]; 3];
        let mut patches = wire.chunks_exact_mut(patch_bytes.max(1));
        for samples in samples_per_image {
            for sample in samples {
                let patch = first.take().unwrap_or_else(|| pixels(sample));
                let (patch_w, patch_h) = patch.dimensions();
                if (patch_w, patch_h) != (w, h) {
                    return Err(TransformError::InvalidShape {
                        expected: format!("[3, {h}, {w}]"),
                        actual: vec![3, patch_h as usize, patch_w as usize],
                    });
                }
                if patch_bytes > 0 {
                    if let Some(slot) = patches.next() {
                        #[cfg(test)]
                        count_plane(W::DTYPE);
                        let (_, _, raw) = rgb_bytes(&patch);
                        write_rgb_planes_striped(slot, &raw, splitter, &mut scratch, writer, table);
                    }
                }
            }
            if patch_bytes > 0 {
                for slot in patches.by_ref().take(max_patches - samples.len()) {
                    slot.fill(0);
                }
            }
        }
        Ok((wire, shape))
    }
}

fn batch_patches_by_formula<'a>(
    samples_per_image: &'a [Vec<DynamicImage>],
    formula: &PatchFormula,
    side: u32,
    mut pixels: impl FnMut(&'a DynamicImage) -> Cow<'a, DynamicImage>,
) -> Result<(Vec<u8>, [usize; 5]), TransformError> {
    let num_images = samples_per_image.len();
    let max_patches = samples_per_image.iter().map(Vec::len).max().unwrap_or(0);
    if max_patches == 0 {
        return Err(TransformError::EmptyBatch);
    }
    let shape = [num_images, max_patches, 3, side as usize, side as usize];
    let element_size = EncoderDtype::BFloat16.element_size();
    let len = batch_len(&shape, element_size, "LLaVA-NeXT patch output")?;
    let plane_bytes = side as usize * side as usize * element_size;
    let grid = PatchGrid {
        image: (side as usize, side as usize),
        grid: (1, 1),
        patch: side as usize,
    };
    // The first patch is prepared before the wire is reserved, as the table walk does, so a refused
    // wire is met after the patch's own buffers are taken.
    let mut first = samples_per_image.iter().flatten().next().map(&mut pixels);
    // A pooled buffer: its bytes are a previous request's until the patches
    // and the padding are written, and the two cover it.
    let mut wire = buffer_pool::try_take(len).map_err(|error| {
        TransformError::ReserveRefused(format!("cannot reserve LLaVA-NeXT patch output: {error}"))
    })?;
    let mut patches = wire.chunks_exact_mut(3 * plane_bytes);
    for samples in samples_per_image {
        for (sample, cells) in samples.iter().zip(patches.by_ref()) {
            let patch = first.take().unwrap_or_else(|| pixels(sample));
            let (patch_w, patch_h) = patch.dimensions();
            if (patch_w, patch_h) != (side, side) {
                return Err(TransformError::InvalidShape {
                    expected: format!("[3, {side}, {side}]"),
                    actual: vec![3, patch_h as usize, patch_w as usize],
                });
            }
            let (_, _, raw) = rgb_bytes(&patch);
            formula.write(cells, &raw, &grid);
        }
        for cells in patches.by_ref().take(max_patches - samples.len()) {
            for plane in cells.chunks_exact_mut(plane_bytes) {
                plane.fill(0);
            }
        }
    }
    Ok((wire, shape))
}

const PATCH_FORMULA_STEP: u32 = 16;

fn takes_the_patch_formula(width: u32, height: u32) -> bool {
    width == height && width > 0 && width.is_multiple_of(PATCH_FORMULA_STEP)
}

fn batch_len<const R: usize>(
    shape: &[usize; R],
    element_size: usize,
    what: &str,
) -> Result<usize, TransformError> {
    shape
        .iter()
        .try_fold(element_size, |n, &d| n.checked_mul(d))
        .ok_or_else(|| {
            TransformError::ReserveRefused(format!(
                "cannot reserve {what}: {shape:?} overflows usize"
            ))
        })
}

#[cfg(test)]
mod tests {
    use image::{GrayImage, Rgb, RgbImage};

    use super::*;
    use crate::{
        test_support::{create_test_image, gradient_rgb, hex, lcg_bytes, lcg_rgb_image},
        vision::execution::on_caller,
    };

    #[test]
    fn test_llava_processor_default() {
        let processor = LlavaProcessor::new();
        assert_eq!(processor.patch_size, 14);
        assert_eq!(processor.image_size, 336);
        assert_eq!(processor.aspect_ratio, ImageAspectRatio::Square);
    }

    #[test]
    fn test_llava_processor_with_pad() {
        let processor = LlavaProcessor::new_with_pad();
        assert_eq!(processor.patch_size, 14);
        assert_eq!(processor.image_size, 336);
        assert_eq!(processor.aspect_ratio, ImageAspectRatio::Pad);
    }

    #[test]
    fn test_llava_token_calculation() {
        let processor = LlavaProcessor::new();

        let tokens = processor.calculate_num_tokens(336, 336).unwrap();
        assert_eq!(tokens, 576);
    }

    #[test]
    fn test_llava_preprocess_square() {
        let config = PreProcessorConfig {
            do_resize: Some(true),
            do_center_crop: Some(true),
            do_normalize: Some(true),
            image_mean: Some(CLIP_MEAN.to_vec()),
            image_std: Some(CLIP_STD.to_vec()),
            ..Default::default()
        };
        let processor = LlavaProcessor::new().with_preprocessor_config(&config);

        let image = create_test_image(336, 336, Rgb([128, 128, 128]));
        let result = processor.preprocess(&[&image]).unwrap();

        assert_eq!(result.batch_size(), 1);
        assert_eq!(result.height().unwrap(), 336);
        assert_eq!(result.width().unwrap(), 336);
        assert_eq!(result.feature_token_counts[0], 576);
    }

    #[test]
    fn test_llava_preprocess_rectangular_square_mode() {
        let config = PreProcessorConfig {
            do_resize: Some(true),
            do_center_crop: Some(true),
            do_normalize: Some(true),
            size: Some([("shortest_edge".to_string(), 336)].into_iter().collect()),
            crop_size: Some(
                [("height".to_string(), 336), ("width".to_string(), 336)]
                    .into_iter()
                    .collect(),
            ),
            ..Default::default()
        };
        let processor = LlavaProcessor::new().with_preprocessor_config(&config);

        let image = create_test_image(200, 400, Rgb([128, 128, 128]));
        let result = processor.preprocess(&[&image]).unwrap();

        assert_eq!(result.batch_size(), 1);
        assert_eq!(result.height().unwrap(), 336);
        assert_eq!(result.width().unwrap(), 336);
    }

    #[test]
    fn test_llava_preprocess_rectangular_pad_mode() {
        let config = PreProcessorConfig {
            do_resize: Some(true),
            do_center_crop: Some(false),
            do_normalize: Some(true),
            ..Default::default()
        };
        let processor = LlavaProcessor::new_with_pad().with_preprocessor_config(&config);

        let image = create_test_image(200, 400, Rgb([128, 128, 128]));
        let result = processor.preprocess(&[&image]).unwrap();

        assert_eq!(result.batch_size(), 1);
        assert_eq!(result.height().unwrap(), 336);
        assert_eq!(result.width().unwrap(), 336);
    }

    #[test]
    fn a_thin_images_pad_is_held_to_the_decoders_allocation_limit() {
        let processor = LlavaProcessor::new_with_pad();
        let limit = image::Limits::default().max_alloc.unwrap();
        assert_eq!(limit, 512 * 1024 * 1024);
        assert_eq!(
            buffer_over_decoder_limit(13_377, 13_377, RGB_PIXEL_BYTES),
            None
        );
        assert_eq!(
            buffer_over_decoder_limit(13_378, 13_378, RGB_PIXEL_BYTES),
            Some((536_912_652, limit))
        );
        let gray = DynamicImage::new_luma8(13_378, 1);
        let error = processor.preprocess(&[&gray]).unwrap_err().to_string();
        assert!(
            error.contains(
                "13378x1 image pads a 13378x13378 square with a buffer of 536912652 bytes"
            ),
            "{error}"
        );
        assert_eq!(
            buffer_over_decoder_limit(6_688, 6_688, TENSOR_PIXEL_BYTES),
            None
        );
        assert_eq!(
            buffer_over_decoder_limit(6_689, 6_689, RGB_PIXEL_BYTES),
            None
        );
        let mut unresized = LlavaProcessor::new_with_pad();
        unresized.transforms.do_resize = false;
        let strip = DynamicImage::new_luma8(6_689, 1);
        let error = unresized.preprocess(&[&strip]).unwrap_err().to_string();
        assert!(
            error.contains("6689x1 image pads a 6689x6689 square with a buffer of 536912652 bytes"),
            "{error}"
        );
        assert!(buffer_over_decoder_limit(336, 532_611, RGB_PIXEL_BYTES).is_some());
        let long = DynamicImage::new_rgb8(532_611, 1);
        assert!(processor.preprocess(&[&long]).is_err());
        let thin = DynamicImage::new_rgb8(13_378, 1);
        assert_eq!(
            processor.preprocess(&[&thin]).is_ok(),
            cfg!(target_arch = "x86_64")
        );
    }

    #[test]
    fn a_kept_images_float_tensor_is_held_to_the_decoders_allocation_limit() {
        let limit = image::Limits::default().max_alloc.unwrap();
        assert_eq!(
            buffer_over_decoder_limit(6_688, 6_688, TENSOR_PIXEL_BYTES),
            None
        );
        assert_eq!(
            buffer_over_decoder_limit(6_689, 6_689, TENSOR_PIXEL_BYTES),
            Some((536_912_652, limit))
        );
        let gray = DynamicImage::new_luma8(6_689, 6_689);
        let mut padded = LlavaProcessor::new_with_pad();
        padded.transforms.do_resize = false;
        let mut cropless = LlavaProcessor::new();
        cropless.transforms.do_resize = false;
        cropless.transforms.do_center_crop = false;
        for processor in [&padded, &cropless] {
            let error = processor.preprocess(&[&gray]).unwrap_err().to_string();
            assert!(
                error.contains("6689x6689 image becomes a float tensor of 536912652 bytes"),
                "{error}"
            );
        }
    }

    fn assert_a_6700_tensor_alone_passes_the_limit() {
        let limit = image::Limits::default().max_alloc.unwrap();
        assert_eq!(
            buffer_over_decoder_limit(13_400, 6_700, RGB_PIXEL_BYTES),
            None
        );
        assert_eq!(
            buffer_over_decoder_limit(6_700, 6_700, TENSOR_PIXEL_BYTES),
            Some((538_680_000, limit))
        );
    }

    #[test]
    fn the_pad_fast_paths_float_tensor_is_held_before_it_runs() {
        assert_a_6700_tensor_alone_passes_the_limit();
        let mut processor = LlavaProcessor::new_with_pad();
        processor.transforms.target_size = Some((6_700, 6_700));
        processor.transforms.filter = FilterType::CatmullRom;
        let wide = DynamicImage::new_rgb8(2, 1);
        let error = processor.preprocess(&[&wide]).unwrap_err().to_string();
        assert!(
            error.contains("6700x6700 image becomes a float tensor of 538680000 bytes"),
            "{error}"
        );
    }

    #[test]
    fn the_crop_paths_float_tensor_is_held_before_it_runs() {
        assert_a_6700_tensor_alone_passes_the_limit();
        let mut processor = LlavaProcessor::new();
        processor.transforms.target_size = Some((6_700, 6_700));
        processor.transforms.center_crop = Some((6_700, 6_700));
        processor.transforms.do_center_crop = true;
        processor.transforms.filter = FilterType::CatmullRom;
        let wide = DynamicImage::new_rgb8(2, 1);
        let error = processor.preprocess(&[&wide]).unwrap_err().to_string();
        assert!(
            error.contains("6700x6700 image becomes a float tensor of 538680000 bytes"),
            "{error}"
        );
    }

    #[test]
    fn the_count_holds_the_float_tensor_by_the_size_alone() {
        assert_a_6700_tensor_alone_passes_the_limit();
        let mut padded = LlavaProcessor::new_with_pad();
        padded.transforms.do_resize = false;
        let mut cropless = LlavaProcessor::new();
        cropless.transforms.do_resize = false;
        cropless.transforms.do_center_crop = false;
        for processor in [&padded, &cropless] {
            assert_eq!(
                processor.calculate_num_tokens(6_688, 6_688).unwrap(),
                processor.grid_tokens(6_688, 6_688)
            );
            let error = processor
                .calculate_num_tokens(6_689, 6_689)
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("6689x6689 image becomes a float tensor of 536912652 bytes"),
                "{error}"
            );
        }
        let mut target = LlavaProcessor::new_with_pad();
        target.transforms.target_size = Some((6_700, 6_700));
        let error = target.calculate_num_tokens(2, 1).unwrap_err().to_string();
        assert!(
            error.contains("6700x6700 image becomes a float tensor of 538680000 bytes"),
            "{error}"
        );
    }

    #[test]
    fn a_thin_images_resize_is_held_to_the_decoders_allocation_limit() {
        let limit = image::Limits::default().max_alloc.unwrap();
        assert_eq!(shortest_edge_size((1, 1_585), 336), (336, 532_560));
        assert_eq!(
            buffer_over_decoder_limit(336, 532_560, RGB_PIXEL_BYTES),
            None
        );
        assert_eq!(shortest_edge_size((1, 1_586), 336), (336, 532_896));
        assert_eq!(
            buffer_over_decoder_limit(336, 532_896, RGB_PIXEL_BYTES),
            Some((537_159_168, limit))
        );
        let mut processor = LlavaProcessor::new();
        processor.transforms.do_center_crop = true;
        processor.transforms.filter = FilterType::CatmullRom;
        let thin = DynamicImage::new_rgb8(1, 1_586);
        let error = processor.preprocess(&[&thin]).unwrap_err().to_string();
        assert!(
            error.contains("1x1586 image resizes to 336x532896 with a buffer of 537159168 bytes"),
            "{error}"
        );
        // The bicubic resize builds RGB from any source: a gray strip is
        // counted at three bytes a pixel, not at its own one.
        assert_eq!(buffer_over_decoder_limit(336, 532_896, 1), None);
        let gray = DynamicImage::new_luma8(1, 1_586);
        let error = processor.preprocess(&[&gray]).unwrap_err().to_string();
        assert!(
            error.contains("1x1586 image resizes to 336x532896 with a buffer of 537159168 bytes"),
            "{error}"
        );
    }

    /// A filter other than the bicubic one resizes in the pixel layout of
    /// the source, so an image that kept its alpha channel is counted at four
    /// bytes a pixel: the four-byte line at its two sides, by the plan alone,
    /// and a strip under the RGB line refused past the four-byte one.
    #[test]
    fn a_thin_images_resize_is_counted_in_its_own_pixel_layout() {
        let limit = image::Limits::default().max_alloc.unwrap();
        assert_eq!(buffer_over_decoder_limit(336, 399_457, 4), None);
        assert_eq!(
            buffer_over_decoder_limit(336, 399_458, 4),
            Some((536_871_552, limit))
        );
        assert_eq!(shortest_edge_size((1, 1_189), 336), (336, 399_504));
        assert_eq!(
            buffer_over_decoder_limit(336, 399_504, RGB_PIXEL_BYTES),
            None
        );
        let mut processor = LlavaProcessor::new();
        processor.transforms.do_center_crop = true;
        processor.transforms.filter = FilterType::Triangle;
        let thin = DynamicImage::new_rgba8(1, 1_189);
        let error = processor.preprocess(&[&thin]).unwrap_err().to_string();
        assert!(
            error.contains("1x1189 image resizes to 336x399504 with a buffer of 536933376 bytes"),
            "{error}"
        );
    }

    #[test]
    fn a_thin_images_float_tensor_is_held_with_the_crop_off() {
        let limit = image::Limits::default().max_alloc.unwrap();
        assert_eq!(TENSOR_PIXEL_BYTES, 12);
        assert_eq!(
            buffer_over_decoder_limit(336, 133_152, TENSOR_PIXEL_BYTES),
            None
        );
        assert_eq!(
            buffer_over_decoder_limit(336, 133_153, TENSOR_PIXEL_BYTES),
            Some((536_872_896, limit))
        );
        assert_eq!(shortest_edge_size((1, 397), 336), (336, 133_392));
        assert_eq!(
            buffer_over_decoder_limit(336, 133_392, RGB_PIXEL_BYTES),
            None
        );
        let mut processor = LlavaProcessor::new();
        processor.transforms.do_center_crop = false;
        processor.transforms.filter = FilterType::CatmullRom;
        let thin = DynamicImage::new_rgb8(1, 397);
        let error = processor.preprocess(&[&thin]).unwrap_err().to_string();
        assert!(
            error.contains("1x397 image resizes to 336x133392 with a buffer of 537836544 bytes"),
            "{error}"
        );
    }

    #[test]
    fn test_select_best_resolution() {
        let pinpoints = vec![(336, 672), (672, 336), (672, 672), (1008, 336), (336, 1008)];

        let best = select_best_resolution((500, 500), &pinpoints);
        assert_eq!(best, (672, 672));

        let best = select_best_resolution((800, 400), &pinpoints);
        assert_eq!(best, (672, 336));

        let best = select_best_resolution((400, 800), &pinpoints);
        assert_eq!(best, (336, 672));
    }

    #[test]
    fn test_llava_next_processor_default() {
        let processor = LlavaNextProcessor::new();
        assert!(!processor.image_grid_pinpoints.is_empty());
        assert_eq!(processor.base.patch_size, 14);
    }

    #[test]
    fn test_llava_next_preprocess() {
        let config = PreProcessorConfig {
            do_resize: Some(true),
            do_center_crop: Some(false),
            do_normalize: Some(true),
            ..Default::default()
        };
        let processor = LlavaNextProcessor::new().with_preprocessor_config(&config);

        let image = create_test_image(500, 500, Rgb([128, 128, 128]));
        let result = processor.preprocess(&[&image]).unwrap();

        assert_eq!(result.batch_size(), 1);
        assert!(result.encoder_input.shape()[1] > 1);
    }

    #[test]
    fn the_anyres_cut_is_a_square_of_the_crop_height() {
        let config = PreProcessorConfig::from_json(
            r#"{"crop_size": {"height": 336, "width": 224}, "do_center_crop": true,
                "do_resize": true, "size": {"shortest_edge": 336}}"#,
        )
        .unwrap();
        let processor = LlavaNextProcessor::new().with_preprocessor_config(&config);

        let image = create_test_image(672, 672, Rgb([128, 128, 128]));
        let result = processor.preprocess(&[&image]).unwrap();

        assert_eq!(result.encoder_input.shape(), &[1, 5, 3, 336, 224]);
    }

    #[test]
    fn test_divide_to_samples() {
        let image = create_test_image(672, 672, Rgb([128, 128, 128]));
        let samples = divide_to_samples(&image, 336);

        assert_eq!(samples.len(), 4);

        for sample in &samples {
            assert_eq!(sample.width(), 336);
            assert_eq!(sample.height(), 336);
        }
    }

    fn gradient(width: u32, height: u32, seed: usize) -> RgbImage {
        RgbImage::from_raw(
            width,
            height,
            gradient_rgb(width as usize, height as usize, seed),
        )
        .expect("gradient size")
    }

    #[test]
    fn the_padded_image_is_the_generic_paste_on_black() {
        for (width, height, target) in [(100u32, 40u32, (672u32, 336u32)), (40, 100, (336, 672))] {
            let image = DynamicImage::ImageRgb8(gradient(width, height, 3));
            let padded = resize_and_pad_image(&image, target, FilterType::CatmullRom);
            let (scale_w, scale_h) = (
                target.0 as f64 / width as f64,
                target.1 as f64 / height as f64,
            );
            let (new_w, new_h) = if scale_w < scale_h {
                (
                    target.0,
                    ((height as f64 * scale_w).ceil() as u32).min(target.1),
                )
            } else {
                (
                    ((width as f64 * scale_h).ceil() as u32).min(target.0),
                    target.1,
                )
            };
            let resized = resize_as_reference(&image, new_w, new_h, FilterType::CatmullRom);
            let mut expected = DynamicImage::new_rgb8(target.0, target.1);
            image::imageops::overlay(
                &mut expected,
                &*resized,
                i64::from((target.0 - new_w) / 2),
                i64::from((target.1 - new_h) / 2),
            );
            assert_eq!(padded.dimensions(), (target.0, target.1));
            assert_eq!(padded.as_bytes(), expected.as_bytes(), "{width}x{height}");
        }
    }

    #[test]
    fn an_image_with_alpha_is_pasted_by_its_stored_colours_at_every_size() {
        for (width, height) in [(672u32, 672u32), (673, 672)] {
            let rgba = image::RgbaImage::from_fn(width, height, |x, y| {
                image::Rgba([(x % 256) as u8, (y % 256) as u8, 200, 0])
            });
            let opaque = DynamicImage::ImageRgb8(DynamicImage::ImageRgba8(rgba.clone()).to_rgb8());
            let padded = resize_and_pad_image(
                &DynamicImage::ImageRgba8(rgba),
                (672, 672),
                FilterType::CatmullRom,
            );
            let expected = resize_and_pad_image(&opaque, (672, 672), FilterType::CatmullRom);
            assert_eq!(padded.as_bytes(), expected.as_bytes(), "{width}x{height}");
        }
    }

    #[test]
    fn the_crops_are_the_generic_crops() {
        for (width, height) in [(672, 672), (700, 500), (336, 1008)] {
            let image = DynamicImage::ImageRgb8(gradient(width, height, 5));
            let samples = divide_to_samples(&image, 336);
            let mut expected = Vec::new();
            for y in (0..height).step_by(336) {
                for x in (0..width).step_by(336) {
                    expected.push(image.crop_imm(x, y, 336, 336));
                }
            }
            assert_eq!(samples.len(), expected.len(), "{width}x{height}");
            for (sample, expected) in samples.iter().zip(&expected) {
                assert_eq!(
                    sample.dimensions(),
                    expected.dimensions(),
                    "{width}x{height}"
                );
                assert_eq!(sample.as_bytes(), expected.as_bytes(), "{width}x{height}");
            }
        }
    }

    #[test]
    fn llava_next_direct_canvas_writes_margins_on_poisoned_pool_and_matches_reference() {
        static DIRTY_CANVAS_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        let processor = LlavaNextProcessor::new();
        let cases: &[(u32, u32, (u32, u32))] = &[
            (100, 80, (336, 336)),
            (672, 671, (672, 672)),
            (671, 672, (672, 672)),
            (672, 670, (672, 672)),
            (670, 672, (672, 672)),
            (672, 501, (672, 672)),
            (501, 672, (672, 672)),
            (1000, 400, (672, 336)),
            (400, 1000, (336, 672)),
            (1024, 768, (672, 672)),
            (768, 1024, (672, 672)),
            (1008, 336, (1008, 336)),
            (336, 1008, (336, 1008)),
        ];
        let poison_classes = |extra: usize| {
            let mut bufs = Vec::with_capacity(8);
            for len in [512 << 10, 1 << 20, 2 << 20] {
                for _ in 0..2 {
                    let mut b = buffer_pool::try_take(len).unwrap();
                    b.fill(0xA5);
                    bufs.push(b);
                }
            }
            let mut extra_buf = buffer_pool::try_take(extra).unwrap();
            extra_buf.fill(0xA5);
            bufs.push(extra_buf);
            for b in bufs {
                buffer_pool::recycle(b);
            }
        };
        buffer_pool::with_pool(&DIRTY_CANVAS_POOL, || {
            for &(w, h, target) in cases {
                let image = DynamicImage::ImageRgb8(gradient(w, h, (w + h) as usize));
                let want_canvas = resize_and_pad_image(&image, target, FilterType::CatmullRom);
                let canvas_bytes = target.0 as usize * target.1 as usize * 3;
                poison_classes(canvas_bytes);
                assert!(
                    DIRTY_CANVAS_POOL.held() >= (512 << 10) + (1 << 20) + (2 << 20),
                    "{w}x{h}: 0xA5 classes must enter pool"
                );
                let got_canvas =
                    on_caller(|| resize_and_pad_canvas(&image, target, FilterType::CatmullRom))
                        .unwrap();
                assert_eq!(
                    got_canvas.as_slice(),
                    want_canvas.as_bytes(),
                    "{w}x{h}->{target:?}: poisoned canvas mismatch"
                );
                drop(got_canvas);
                let _ = DIRTY_CANVAS_POOL.trim_if_quiet() + DIRTY_CANVAS_POOL.trim_if_quiet();

                let two_pass = processor.preprocess(&[&image]).unwrap();
                for dtype in [
                    EncoderDtype::BFloat16,
                    EncoderDtype::Float16,
                    EncoderDtype::Float32,
                ] {
                    let want = two_pass.encoder_input.write_as(dtype);
                    poison_classes(want.len());
                    let _ = take_wire_road_counts();
                    let wire = on_caller(|| processor.preprocess_wire(&[&image], dtype))
                        .unwrap()
                        .unwrap();
                    let counts = take_wire_road_counts();
                    let expect_direct = match dtype {
                        EncoderDtype::BFloat16 => processor.takes_patch_formula(dtype),
                        EncoderDtype::Float16 => processor.base.transforms.f16_formula().is_some(),
                        EncoderDtype::Float32 => processor.base.transforms.f32_writer().is_some(),
                        EncoderDtype::Uint8 => false,
                    };
                    assert_eq!(
                        counts.next_direct_canvas,
                        usize::from(expect_direct),
                        "{w}x{h} {dtype}: direct canvas road mismatch"
                    );
                    assert_eq!(
                        wire.encoder_input.write_as(dtype),
                        want,
                        "{w}x{h} {dtype}: direct wire mismatch against two-pass"
                    );
                    let _ = DIRTY_CANVAS_POOL.trim_if_quiet() + DIRTY_CANVAS_POOL.trim_if_quiet();
                }
            }
        });
    }

    #[test]
    fn llava_next_direct_canvas_drops_alpha_on_black_margins() {
        let processor = LlavaNextProcessor::new();
        for (w, h) in [(1024u32, 768u32), (768, 1024), (672, 500), (672, 672)] {
            let rgba = DynamicImage::ImageRgba8(image::RgbaImage::from_fn(w, h, |x, y| {
                image::Rgba([
                    (x % 251) as u8,
                    (y % 241) as u8,
                    190,
                    if (x + y) % 2 == 0 { 0 } else { 128 },
                ])
            }));
            let lumaa = DynamicImage::ImageLumaA8(image::GrayAlphaImage::from_fn(w, h, |x, y| {
                image::LumaA([((x + y) % 251) as u8, if x % 2 == 0 { 0 } else { 96 }])
            }));
            for (kind, alpha_img) in [("RGBA", &rgba), ("LumaA", &lumaa)] {
                let opaque = DynamicImage::ImageRgb8(alpha_img.to_rgb8());
                let two_pass = processor.preprocess(&[&opaque]).unwrap();
                for dtype in [
                    EncoderDtype::BFloat16,
                    EncoderDtype::Float16,
                    EncoderDtype::Float32,
                ] {
                    let want = two_pass.encoder_input.write_as(dtype);
                    let _ = take_wire_road_counts();
                    let got = processor
                        .preprocess_wire(&[alpha_img], dtype)
                        .unwrap()
                        .unwrap()
                        .encoder_input
                        .write_as(dtype);
                    let counts = take_wire_road_counts();
                    let expect_direct = match dtype {
                        EncoderDtype::BFloat16 => processor.takes_patch_formula(dtype),
                        EncoderDtype::Float16 => processor.base.transforms.f16_formula().is_some(),
                        EncoderDtype::Float32 => processor.base.transforms.f32_writer().is_some(),
                        EncoderDtype::Uint8 => false,
                    };
                    assert_eq!(
                        counts.next_direct_canvas,
                        usize::from(expect_direct),
                        "{kind} {w}x{h} {dtype}: direct road counter mismatch"
                    );
                    assert_eq!(got, want, "{kind} {w}x{h} {dtype}: alpha must be dropped");
                }
            }
        }
    }

    #[test]
    fn check_pixel_limit_reports_exact_byte_count_past_u64_max() {
        let err = check_pixel_limit((u32::MAX, u32::MAX), RGB_PIXEL_BYTES, "canvas")
            .expect_err("u32::MAX square must be refused");
        let TransformError::ShapeError(msg) = err else {
            panic!("expected ShapeError, got {err:?}");
        };
        assert!(
            msg.contains("needs 55340232195358851075 bytes"),
            "unexpected message: {msg}"
        );

        let edge = check_pixel_limit((13_378, 13_378), RGB_PIXEL_BYTES, "canvas")
            .expect_err("13_378 square must be refused");
        let TransformError::ShapeError(edge_msg) = edge else {
            panic!("expected ShapeError, got {edge:?}");
        };
        assert!(
            edge_msg.contains("needs 536912652 bytes"),
            "unexpected message: {edge_msg}"
        );
    }

    #[test]
    fn llava_next_direct_canvas_refuses_wrapping_target_before_allocation() {
        static REFUSAL_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        let img = DynamicImage::ImageRgb8(gradient(64, 64, 1));
        assert!(checked_rgb_len((13_377, 13_377), "decoder limit").is_ok());
        let mut at_limit = LlavaNextProcessor::new();
        at_limit.image_grid_pinpoints = vec![(13_377, 13_377)];
        assert!(
            at_limit.calculate_num_tokens(64, 64).is_ok(),
            "13_377x13_377 must pass token preflight"
        );
        assert!(matches!(
            checked_rgb_len((13_378, 13_378), "decoder limit"),
            Err(TransformError::ShapeError(_))
        ));
        buffer_pool::with_pool(&REFUSAL_POOL, || {
            let sentinel = buffer_pool::try_take(512 * 1024).unwrap();
            let sentinel_cap = sentinel.capacity();
            buffer_pool::recycle(sentinel);
            assert_eq!(REFUSAL_POOL.held(), sentinel_cap);
            for target in [
                (u32::MAX, u32::MAX),
                (2_477_260_801, 2_477_260_801),
                (1 << 30, 1 << 30),
                (13_378, 13_378),
            ] {
                assert!(
                    matches!(
                        resize_and_pad_canvas(&img, target, FilterType::CatmullRom),
                        Err(TransformError::ShapeError(_))
                    ),
                    "{target:?}: expected ShapeError"
                );
                assert_eq!(
                    REFUSAL_POOL.held(),
                    sentinel_cap,
                    "{target:?}: overflow refusal must not take or retain any pooled buffer"
                );
            }
            type RefusalCase<'a> = (&'a str, &'a DynamicImage, Option<u32>, &'a [(u32, u32)]);
            let wrap_side = u32::MAX / 336 * 336;
            let square_512 = DynamicImage::ImageRgb8(gradient(512, 512, 3));
            let cases: &[RefusalCase<'_>] = &[
                ("wrap_pinpoint", &img, None, &[(wrap_side, wrap_side)]),
                (
                    "over_isize_pinpoint",
                    &img,
                    None,
                    &[(2_477_260_801, 2_477_260_801)],
                ),
                ("over_limit_pinpoint", &img, None, &[(13_378, 13_378)]),
                (
                    "aligned_over_limit_13440",
                    &square_512,
                    None,
                    &[(13_440, 13_440)],
                ),
                (
                    "huge_vs_336",
                    &square_512,
                    None,
                    &[(336, 336), (1 << 30, 1 << 30)],
                ),
                ("over_limit_overview", &img, Some(13_378), &[(336, 336)]),
            ];
            for &(label, case_img, overview_side, pinpoints) in cases {
                let mut proc = LlavaNextProcessor::new();
                if let Some(side) = overview_side {
                    proc.base.image_size = side;
                    proc.base.transforms.crop_size = None;
                    proc.base.transforms.target_size = None;
                }
                proc.image_grid_pinpoints = pinpoints.to_vec();
                let (w, h) = case_img.dimensions();
                assert!(
                    matches!(
                        proc.calculate_num_tokens(w, h),
                        Err(TransformError::ShapeError(_))
                    ),
                    "{label} {pinpoints:?}: calculate_num_tokens must return ShapeError"
                );
                let _ = take_wire_road_counts();
                assert!(
                    matches!(
                        proc.preprocess(&[case_img]),
                        Err(TransformError::ShapeError(_))
                    ),
                    "{label} {pinpoints:?}: preprocess must return ShapeError"
                );
                for dtype in [
                    EncoderDtype::BFloat16,
                    EncoderDtype::Float16,
                    EncoderDtype::Float32,
                ] {
                    assert!(
                        matches!(
                            proc.preprocess_wire(&[case_img], dtype),
                            Some(Err(TransformError::ShapeError(_)))
                        ),
                        "{label} {pinpoints:?} {dtype}: preprocess_wire must return ShapeError"
                    );
                }
                assert!(
                    proc.preprocess_wire(&[case_img], EncoderDtype::Uint8)
                        .is_none(),
                    "{label} {pinpoints:?}: uint8 wire must decline to preprocess()"
                );
                assert_eq!(
                    take_wire_road_counts().next_direct_canvas,
                    0,
                    "{label} {pinpoints:?}: refusal must happen before allocating any canvas"
                );
                assert_eq!(
                    REFUSAL_POOL.held(),
                    sentinel_cap,
                    "{label} {pinpoints:?}: refusal must leave pool untouched"
                );
            }
            let _ = REFUSAL_POOL.trim_if_quiet() + REFUSAL_POOL.trim_if_quiet();
            assert_eq!(REFUSAL_POOL.held(), 0);
        });
    }

    #[test]
    fn llava_next_non_bicubic_source_layout_cap_refuses_before_pool_use() {
        static SOURCE_CAP_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        let rgb8 = DynamicImage::ImageRgb8(gradient(64, 64, 3));
        let rgba8 = DynamicImage::ImageRgba8(image::RgbaImage::from_pixel(
            64,
            64,
            image::Rgba([10, 20, 30, 128]),
        ));
        let rgba8_rect = DynamicImage::ImageRgba8(image::RgbaImage::from_pixel(
            64,
            63,
            image::Rgba([10, 20, 30, 128]),
        ));
        let rgb16 = DynamicImage::ImageRgb16(image::ImageBuffer::from_pixel(
            64,
            64,
            Rgb([100u16, 200, 300]),
        ));
        let rgba16 = DynamicImage::ImageRgba16(image::ImageBuffer::from_pixel(
            64,
            64,
            image::Rgba([100u16, 200, 300, 400]),
        ));

        assert!(check_pixel_limit((8_192, 8_192), 8, "rgba16 exact limit").is_ok());
        assert!(matches!(
            check_pixel_limit((8_193, 8_193), 8, "rgba16 over limit"),
            Err(TransformError::ShapeError(_))
        ));

        let bilinear = |side: u32, pinpoints: Vec<(u32, u32)>| {
            let mut proc =
                LlavaNextProcessor::new().with_preprocessor_config(&PreProcessorConfig {
                    resampling: Some(2),
                    size: Some(std::collections::HashMap::from([(
                        "shortest_edge".to_string(),
                        side,
                    )])),
                    crop_size: Some(std::collections::HashMap::from([
                        ("height".to_string(), side),
                        ("width".to_string(), side),
                    ])),
                    ..reference_config()
                });
            proc.image_grid_pinpoints = pinpoints;
            proc
        };

        let bicubic = {
            let mut proc = LlavaNextProcessor::new();
            proc.image_grid_pinpoints = vec![(11_760, 11_760)];
            proc
        };
        assert!(bicubic
            .validate_image_tokens(&rgba8, (11_760, 11_760))
            .is_ok());
        assert!(bilinear(336, vec![(11_760, 11_760)])
            .validate_image_tokens(&rgb8, (11_760, 11_760))
            .is_ok());
        assert!(bilinear(336, vec![(11_585, 11_585)])
            .validate_image_tokens(&rgba8, (11_585, 11_585))
            .is_ok());
        assert!(matches!(
            bilinear(336, vec![(11_586, 11_586)]).validate_image_tokens(&rgba8, (11_586, 11_586)),
            Err(TransformError::ShapeError(_))
        ));
        assert!(bilinear(336, vec![(9_459, 9_459)])
            .validate_image_tokens(&rgb16, (9_459, 9_459))
            .is_ok());
        assert!(matches!(
            bilinear(336, vec![(9_460, 9_460)]).validate_image_tokens(&rgb16, (9_460, 9_460)),
            Err(TransformError::ShapeError(_))
        ));
        assert!(bilinear(336, vec![(8_192, 8_192)])
            .validate_image_tokens(&rgba16, (8_192, 8_192))
            .is_ok());
        assert!(matches!(
            bilinear(336, vec![(8_193, 8_193)]).validate_image_tokens(&rgba16, (8_193, 8_193)),
            Err(TransformError::ShapeError(_))
        ));

        let site_cases: [(&str, LlavaNextProcessor, &DynamicImage, &str); 5] = [
            (
                "overview_rgba8",
                bilinear(11_760, vec![(11_760, 11_760)]),
                &rgba8,
                "LLaVA-NeXT overview",
            ),
            (
                "overview_rgb16",
                bilinear(11_760, vec![(11_760, 11_760)]),
                &rgb16,
                "LLaVA-NeXT overview",
            ),
            (
                "canvas_rgba8",
                bilinear(336, vec![(11_760, 11_760)]),
                &rgba8,
                "LLaVA-NeXT canvas",
            ),
            (
                "canvas_rgb16",
                bilinear(336, vec![(11_760, 11_760)]),
                &rgb16,
                "LLaVA-NeXT canvas",
            ),
            (
                "padded_resize_rgba8",
                bilinear(336, vec![(12_096, 12_096)]),
                &rgba8_rect,
                "LLaVA-NeXT resize",
            ),
        ];

        buffer_pool::with_pool(&SOURCE_CAP_POOL, || {
            for warm in [false, true] {
                let expected_held = if warm {
                    let sentinel = buffer_pool::try_take(512 * 1024).unwrap();
                    let cap = sentinel.capacity();
                    buffer_pool::recycle(sentinel);
                    cap
                } else {
                    0
                };
                for (name, proc, img, want_label) in &site_cases {
                    let side = proc.base.target_side();
                    assert_eq!(
                        proc.sample_size(),
                        (side, side),
                        "{name}: sample_size must match target_side so bf16 enters plan_direct_batch"
                    );
                    let pre_msg = match proc.preprocess(&[*img]) {
                        Err(TransformError::ShapeError(msg)) => msg,
                        other => panic!("{name}: preprocess expected ShapeError, got {other:?}"),
                    };
                    assert!(
                        pre_msg.contains(want_label),
                        "{name}: preprocess label {pre_msg:?} missing {want_label:?}"
                    );
                    assert_eq!(
                        SOURCE_CAP_POOL.held(),
                        expected_held,
                        "{name} warm={warm}: preprocess refusal changed pool held"
                    );
                    let plan_msg = match proc.plan_direct_batch(&[*img]) {
                        Err(TransformError::ShapeError(msg)) => msg,
                        _ => panic!("{name}: plan_direct_batch expected ShapeError"),
                    };
                    assert_eq!(
                        plan_msg, pre_msg,
                        "{name}: plan_direct_batch message differed from preprocess"
                    );
                    for dtype in [
                        EncoderDtype::BFloat16,
                        EncoderDtype::Float16,
                        EncoderDtype::Float32,
                    ] {
                        let _ = take_wire_road_counts();
                        let wire_msg = match proc.preprocess_wire(&[*img], dtype) {
                            Some(Err(TransformError::ShapeError(msg))) => msg,
                            other => panic!(
                                "{name} {dtype}: preprocess_wire expected ShapeError, got {other:?}"
                            ),
                        };
                        let counts = take_wire_road_counts();
                        assert_eq!(
                            (counts.next_direct_canvas, counts.next_table),
                            (0, 0),
                            "{name} {dtype}: refusal must happen before direct or table wire write"
                        );
                        assert_eq!(
                            wire_msg, pre_msg,
                            "{name} {dtype}: preprocess_wire message differed from preprocess"
                        );
                        assert_eq!(
                            SOURCE_CAP_POOL.held(),
                            expected_held,
                            "{name} {dtype} warm={warm}: preprocess_wire refusal changed pool held"
                        );
                    }
                }
                let _ = SOURCE_CAP_POOL.trim_if_quiet() + SOURCE_CAP_POOL.trim_if_quiet();
                assert_eq!(SOURCE_CAP_POOL.held(), 0);
            }
        });
    }

    #[test]
    fn llava_next_direct_canvas_refuses_overflowing_f32_patch_bytes() {
        let mut proc = LlavaNextProcessor::new();
        let huge = 1_400_000_000u32;
        let empty_batch = NextDirectBatch {
            side: huge,
            max_patches: 0,
            plans: Vec::new(),
            feature_token_counts: Vec::new(),
        };
        assert!(matches!(
            proc.write_direct_wire(&[], empty_batch, EncoderDtype::Float32, |_, _, _| {}),
            Err(TransformError::ReserveRefused(_))
        ));
        proc.base.image_size = huge;
        proc.base.transforms.crop_size = None;
        proc.base.transforms.target_size = None;
        proc.image_grid_pinpoints = vec![(336, 336)];
        let img = DynamicImage::ImageRgb8(gradient(64, 64, 7));
        assert!(matches!(
            proc.calculate_num_tokens(64, 64),
            Err(TransformError::ShapeError(_))
        ));
        assert!(matches!(
            proc.preprocess_wire(&[&img], EncoderDtype::Float32),
            Some(Err(TransformError::ShapeError(_)))
        ));
    }

    #[test]
    #[should_panic(expected = "one canvas plan per image")]
    fn llava_next_direct_canvas_panics_on_mismatched_images_and_plans() {
        let processor = LlavaNextProcessor::new();
        let img = DynamicImage::ImageRgb8(gradient(64, 64, 5));
        let batch = NextDirectBatch {
            side: 336,
            max_patches: 5,
            plans: vec![NextCanvasPlan {
                target: (672, 672),
                grid: (2, 2),
            }],
            feature_token_counts: vec![1, 1],
        };
        let _ =
            processor.write_direct_wire(&[&img, &img], batch, EncoderDtype::BFloat16, |_, _, _| {});
    }

    #[test]
    fn llava_next_direct_canvas_non_multiple_grid_and_non_bicubic_match_two_pass() {
        let mut cfg224 = crop_config(224, 224);
        cfg224.size = Some([("shortest_edge".to_string(), 224)].into_iter().collect());
        let proc224 = LlavaNextProcessor::new().with_preprocessor_config(&cfg224);
        let img800 = DynamicImage::ImageRgb8(gradient(800, 400, 13));
        let img400 = DynamicImage::ImageRgb8(gradient(400, 800, 15));
        let img1366 = DynamicImage::ImageRgb8(gradient(1366, 768, 17));
        let grid_cases: &[(&str, &[&DynamicImage], bool)] = &[
            ("800x400 th fallback", &[&img800], false),
            ("400x800 tw fallback", &[&img400], false),
            ("1366x768 direct 3x3", &[&img1366], true),
            ("mixed fallback second", &[&img1366, &img800], false),
        ];
        for &(label, batch, want_direct) in grid_cases {
            let two_pass = proc224.preprocess(batch).unwrap();
            for dtype in [
                EncoderDtype::BFloat16,
                EncoderDtype::Float16,
                EncoderDtype::Float32,
            ] {
                let want = two_pass.encoder_input.write_as(dtype);
                let _ = take_wire_road_counts();
                let got = proc224
                    .preprocess_wire(batch, dtype)
                    .unwrap()
                    .unwrap()
                    .encoder_input
                    .write_as(dtype);
                let counts = take_wire_road_counts();
                let expect_direct = want_direct
                    && match dtype {
                        EncoderDtype::BFloat16 => proc224.takes_patch_formula(dtype),
                        EncoderDtype::Float16 => proc224.base.transforms.f16_formula().is_some(),
                        EncoderDtype::Float32 => proc224.base.transforms.f32_writer().is_some(),
                        EncoderDtype::Uint8 => false,
                    };
                assert_eq!(
                    counts.next_direct_canvas,
                    if expect_direct { batch.len() } else { 0 },
                    "{label} {dtype}: direct canvas counter mismatch"
                );
                assert_eq!(
                    got, want,
                    "{label} {dtype}: output mismatch against two-pass"
                );
            }
        }

        let bilinear = LlavaNextProcessor::new().with_preprocessor_config(&PreProcessorConfig {
            resampling: Some(2),
            ..reference_config()
        });
        for (label, w, h) in [
            ("bilinear letterbox", 1024u32, 768u32),
            ("bilinear pillarbox", 768, 1024),
            ("bilinear exact-fit resized", 1000, 500),
            ("bilinear exact-fit borrowed", 672, 336),
        ] {
            let image = DynamicImage::ImageRgb8(gradient(w, h, (w + h) as usize));
            let two_pass = bilinear.preprocess(&[&image]).unwrap();
            for dtype in [
                EncoderDtype::BFloat16,
                EncoderDtype::Float16,
                EncoderDtype::Float32,
            ] {
                let want = two_pass.encoder_input.write_as(dtype);
                let _ = take_wire_road_counts();
                let got = bilinear
                    .preprocess_wire(&[&image], dtype)
                    .unwrap()
                    .unwrap()
                    .encoder_input
                    .write_as(dtype);
                let counts = take_wire_road_counts();
                let expect_direct = match dtype {
                    EncoderDtype::BFloat16 => bilinear.takes_patch_formula(dtype),
                    EncoderDtype::Float16 => bilinear.base.transforms.f16_formula().is_some(),
                    EncoderDtype::Float32 => bilinear.base.transforms.f32_writer().is_some(),
                    EncoderDtype::Uint8 => false,
                };
                assert_eq!(
                    counts.next_direct_canvas,
                    usize::from(expect_direct),
                    "{label} {dtype}: direct canvas counter mismatch"
                );
                assert_eq!(
                    got, want,
                    "{label} {dtype}: bilinear mismatch against two-pass"
                );
            }
        }
    }

    #[test]
    fn llava_next_direct_canvas_recycles_warm_wire_and_over_largest_on_mid_request_err() {
        static MID_ERR_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        let processor = LlavaNextProcessor::new();
        let img = DynamicImage::ImageRgb8(gradient(64, 64, 9));
        let bad_plan = NextCanvasPlan {
            target: (u32::MAX, u32::MAX),
            grid: (2, 2),
        };
        buffer_pool::with_pool(&MID_ERR_POOL, || {
            let wire_len = 5 * 3 * 336 * 336 * EncoderDtype::BFloat16.element_size();
            let warm_wire = buffer_pool::try_take(wire_len).unwrap();
            let warm_overview = buffer_pool::try_take(336 * 336 * 3).unwrap();
            buffer_pool::recycle(warm_wire);
            buffer_pool::recycle(warm_overview);
            let held_before = MID_ERR_POOL.held();

            let batch = NextDirectBatch {
                side: 336,
                max_patches: 5,
                plans: vec![bad_plan],
                feature_token_counts: vec![1],
            };
            let mid_err = on_caller(|| {
                processor.write_direct_wire(&[&img], batch, EncoderDtype::BFloat16, |_, _, _| {})
            });
            assert!(matches!(mid_err, Err(TransformError::ShapeError(_))));
            let band_cap = if cfg!(target_arch = "x86_64") {
                buffer_pool::SMALLEST
            } else {
                0
            };
            let wire_cap = buffer_pool::allocation_capacity(wire_len);
            let want_held = held_before + band_cap;
            assert_eq!(
                MID_ERR_POOL.held(),
                want_held,
                "mid-request Err must return warm wire ({wire_cap} B) and kept resize band ({band_cap} B): held={} expected={want_held} (held_before={held_before})",
                MID_ERR_POOL.held()
            );
            let recycled_wire = buffer_pool::try_take(wire_len).unwrap();
            assert_eq!(
                MID_ERR_POOL.held(),
                want_held - wire_cap,
                "warm wire class ({wire_cap} B) was not returned to pool on mid-request Err (held={})",
                MID_ERR_POOL.held()
            );
            buffer_pool::recycle(recycled_wire);

            // 20 * 5 * 3 * 336 * 336 * 4 = 135,475,200 B > buffer_pool::LARGEST (128 MiB).
            let over_images = vec![&img; 20];
            let over_batch = NextDirectBatch {
                side: 336,
                max_patches: 5,
                plans: vec![bad_plan; 20],
                feature_token_counts: vec![1; 20],
            };
            assert!(matches!(
                processor.write_direct_wire(
                    &over_images,
                    over_batch,
                    EncoderDtype::Float32,
                    |_, _, _| {}
                ),
                Err(TransformError::ShapeError(_))
            ));
            let held_after_over = MID_ERR_POOL.held();
            let probe = buffer_pool::try_take(buffer_pool::LARGEST + 16).unwrap();
            buffer_pool::recycle(probe);
            assert_eq!(
                MID_ERR_POOL.held(),
                held_after_over,
                "over-LARGEST wire must recycle so out_over returns to 0"
            );
            let _ = MID_ERR_POOL.trim_if_quiet() + MID_ERR_POOL.trim_if_quiet();
            assert_eq!(MID_ERR_POOL.held(), 0);
        });
    }

    #[test]
    fn llava_next_direct_canvas_reuses_resize_band_buffer_for_pillarbox_canvas() {
        static PILLARBOX_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        let img = DynamicImage::ImageRgb8(gradient(400, 1000, 11));
        buffer_pool::with_pool(&PILLARBOX_POOL, || {
            let _ = PILLARBOX_POOL.trim_if_quiet() + PILLARBOX_POOL.trim_if_quiet();
            assert_eq!(PILLARBOX_POOL.held(), 0);
            let canvas =
                on_caller(|| resize_and_pad_canvas(&img, (336, 672), FilterType::CatmullRom))
                    .unwrap();
            drop(canvas);
            assert_eq!(
                PILLARBOX_POOL.held(),
                2 * (1 << 20),
                "taking canvas after resize must reuse the 1 MiB band buffer (2 MiB held, not 3 MiB)"
            );
            let _ = PILLARBOX_POOL.trim_if_quiet() + PILLARBOX_POOL.trim_if_quiet();
            assert_eq!(PILLARBOX_POOL.held(), 0);
        });
    }

    #[test]
    fn llava_next_striped_planes_panics_on_mismatched_dst_len() {
        struct CopyPlane;
        impl StripWriter for CopyPlane {
            fn element_size(&self) -> usize {
                4
            }
            fn write_run(&self, dst: &mut [u8], _src: &[u8], _channel: usize) {
                dst.fill(0);
            }
        }
        impl striped_planes::PlaneFormula for CopyPlane {
            const DTYPE: EncoderDtype = EncoderDtype::Float32;
            fn write_tail(_: [&mut [u8]; 3], _: &[[u8; 3]], _: &[[f32; 256]; 3]) {}
        }
        let raw = vec![7u8; 16 * 16 * 3];
        let splitter = RgbSplitter::detect();
        let mut scratch = [[0u8; PLANES_STRIP_PIXELS]; 3];
        let table = [[0.0f32; 256]; 3];
        let exact = 3 * 16 * 16 * EncoderDtype::Float32.element_size();
        for bad_len in [exact - 4, exact + 8] {
            let mut dst = vec![0xA5u8; bad_len];
            let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                striped_planes::write_rgb_planes_striped(
                    &mut dst,
                    &raw,
                    splitter,
                    &mut scratch,
                    &CopyPlane,
                    &table,
                );
            }))
            .is_err();
            assert!(panicked, "plane mismatch len {bad_len} must panic");
        }
    }

    #[test]
    fn llava_next_direct_canvas_tile_planes_panics_on_mismatched_dst_len() {
        struct CopyPlane;
        impl StripWriter for CopyPlane {
            fn element_size(&self) -> usize {
                4
            }
            fn write_run(&self, dst: &mut [u8], _src: &[u8], _channel: usize) {
                dst.fill(0);
            }
        }
        impl striped_planes::PlaneFormula for CopyPlane {
            const DTYPE: EncoderDtype = EncoderDtype::Float32;
            fn write_tail(_: [&mut [u8]; 3], _: &[[u8; 3]], _: &[[f32; 256]; 3]) {}
        }
        let canvas = vec![7u8; 32 * 32 * 3];
        let splitter = RgbSplitter::detect();
        let mut scratch = [[0u8; PLANES_STRIP_PIXELS]; 3];
        let table = [[0.0f32; 256]; 3];
        let exact = 3 * 16 * 16 * EncoderDtype::Float32.element_size();
        for bad_len in [exact - 4, exact + 8] {
            let mut dst = vec![0xA5u8; bad_len];
            let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                striped_planes::write_rgb_tile_planes_striped(
                    &mut dst,
                    (&canvas, 32, (0, 0), 16),
                    splitter,
                    &mut scratch,
                    &CopyPlane,
                    &table,
                );
            }))
            .is_err();
            assert!(panicked, "tile plane mismatch len {bad_len} must panic");
        }
    }

    #[test]
    fn llava_next_direct_canvas_multi_strip_tiles_match_two_pass() {
        for (side, (w, h)) in [(512u32, (900u32, 480u32)), (529, (900, 500))] {
            let processor = of_sample(side, side);
            let image = DynamicImage::ImageRgb8(gradient(w, h, side as usize));
            let two_pass = processor.preprocess(&[&image]).unwrap();
            for dtype in [EncoderDtype::Float16, EncoderDtype::Float32] {
                let want = two_pass.encoder_input.write_as(dtype);
                let _ = take_wire_road_counts();
                let got = processor
                    .preprocess_wire(&[&image], dtype)
                    .unwrap()
                    .unwrap()
                    .encoder_input
                    .write_as(dtype);
                let counts = take_wire_road_counts();
                let expect_direct = match dtype {
                    EncoderDtype::Float16 => processor.base.transforms.f16_formula().is_some(),
                    EncoderDtype::Float32 => processor.base.transforms.f32_writer().is_some(),
                    _ => false,
                };
                assert_eq!(
                    counts.next_direct_canvas,
                    usize::from(expect_direct),
                    "side={side} {dtype}: direct canvas road mismatch"
                );
                assert_eq!(
                    got, want,
                    "side={side} {dtype}: multi-strip tile output mismatch"
                );
            }
        }
    }

    #[test]
    fn a_patch_of_another_shape_is_refused_not_broadcast() {
        let samples = vec![vec![
            DynamicImage::ImageRgb8(gradient(336, 336, 3)),
            DynamicImage::ImageRgb8(gradient(1, 336, 5)),
        ]];
        let processor = LlavaNextProcessor::new();
        assert!(matches!(
            batch_patches(&samples, &processor.base.transforms.table, Cow::Borrowed),
            Err(TransformError::InvalidShape { .. })
        ));
    }

    #[test]
    fn the_batch_tensor_holds_every_patch_and_zero_padding() {
        let config = PreProcessorConfig {
            do_resize: Some(true),
            do_center_crop: Some(false),
            do_normalize: Some(true),
            ..Default::default()
        };
        let processor = LlavaNextProcessor::new().with_preprocessor_config(&config);
        let square = DynamicImage::ImageRgb8(gradient(500, 500, 7));
        let wide = DynamicImage::ImageRgb8(gradient(100, 50, 11));
        let result = processor.preprocess(&[&square, &wide]).unwrap();
        let tensor = result.encoder_input.as_f32();
        assert_eq!(tensor.shape(), &[2, 5, 3, 336, 336]);

        let filter = processor.base.transforms.filter;
        let mut expected = ndarray::Array5::<f32>::zeros((2, 5, 3, 336, 336));
        for (i, image) in [&square, &wide].into_iter().enumerate() {
            let best_resolution = processor.select_best_resolution(image.dimensions());
            let padded = processor.resize_and_pad_image(image, best_resolution);
            let mut samples = vec![resize_as_reference(image, 336, 336, filter).into_owned()];
            samples.extend(processor.divide_to_samples(&padded, 336));
            for (j, sample) in samples.iter().enumerate() {
                expected
                    .slice_mut(ndarray::s![i, j, .., .., ..])
                    .assign(&to_tensor_by_table(
                        &processor.patch_pixels(sample),
                        &processor.base.transforms.table,
                    ));
            }
        }
        assert_eq!(tensor.as_slice().unwrap(), expected.as_slice().unwrap());
    }

    fn assert_the_next_wire_is_the_written_tensor(
        processor: &LlavaNextProcessor,
        batch: &[&DynamicImage],
        case: &str,
    ) {
        let two_pass = processor.preprocess(batch).unwrap();
        assert!(
            matches!(two_pass.encoder_input, EncoderInput::F32(_)),
            "{case}"
        );
        for dtype in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float16,
            EncoderDtype::Float32,
        ] {
            let one_pass = processor
                .preprocess_wire(batch, dtype)
                .expect("a float dtype is written in one pass")
                .unwrap();
            assert!(
                matches!(&one_pass.encoder_input, EncoderInput::Wire { dtype: own, .. } if *own == dtype),
                "{case} {dtype}: no wire of its dtype"
            );
            assert_eq!(
                one_pass.encoder_input.shape(),
                two_pass.encoder_input.shape(),
                "{case} {dtype}"
            );
            assert_eq!(
                one_pass.feature_token_counts, two_pass.feature_token_counts,
                "{case} {dtype}"
            );
            assert_eq!(one_pass.item_sizes, two_pass.item_sizes, "{case} {dtype}");
            assert_eq!(
                one_pass.model_specific.len(),
                two_pass.model_specific.len(),
                "{case} {dtype}"
            );
            for (key, value) in &two_pass.model_specific {
                assert_eq!(
                    format!("{:?}", one_pass.model_specific[key]),
                    format!("{value:?}"),
                    "{case} {dtype} {key}"
                );
            }
            let expected = two_pass.encoder_input.write_as(dtype);
            assert!(!expected.is_empty(), "{case} {dtype}");
            let wire = one_pass.encoder_input.into_bytes_as(dtype).unwrap();
            assert!(
                wire == expected,
                "{case} {dtype}: the one-pass wire differs from the written tensor"
            );
        }
    }

    #[test]
    fn the_llava_next_one_pass_wire_is_the_float_tensor_written_in_every_dtype() {
        let gray =
            DynamicImage::ImageLuma8(GrayImage::from_raw(99, 101, lcg_bytes(99 * 101, 7)).unwrap());
        let translucent = DynamicImage::ImageRgba8(
            image::RgbaImage::from_raw(121, 90, lcg_bytes(121 * 90 * 4, 8)).unwrap(),
        );
        let odd = lcg_rgb_image(333, 197, 1);
        let thin = lcg_rgb_image(1001, 77, 2);
        let tall = lcg_rgb_image(77, 1001, 3);
        let exact = lcg_rgb_image(336, 336, 4);
        let wide = lcg_rgb_image(1000, 400, 5);
        let square = lcg_rgb_image(700, 700, 6);

        let default = LlavaNextProcessor::new();
        let patches =
            |image: &DynamicImage| default.preprocess(&[image]).unwrap().encoder_input.shape()[1];
        assert!(
            patches(&wide) < patches(&square),
            "the batch below pads its first image"
        );
        for (case, batch) in [
            ("333x197", vec![&odd]),
            ("1001x77", vec![&thin]),
            ("77x1001", vec![&tall]),
            ("336x336", vec![&exact]),
            ("gray 99x101", vec![&gray]),
            ("rgba 121x90", vec![&translucent]),
            ("a batch of two patch counts", vec![&wide, &square]),
        ] {
            assert_the_next_wire_is_the_written_tensor(&default, &batch, case);
        }

        let reference = LlavaNextProcessor::new().with_preprocessor_config(&reference_config());
        assert_the_next_wire_is_the_written_tensor(
            &reference,
            &[&odd, &square],
            "reference config",
        );
        assert_the_next_wire_is_the_written_tensor(
            &anyres_with_crop(224, 300),
            &[&odd],
            "crop 224x300",
        );
        let own_norm = LlavaNextProcessor::new().with_preprocessor_config(&PreProcessorConfig {
            image_mean: Some(vec![0.25, 0.5, 0.75]),
            image_std: Some(vec![0.125, 0.25, 0.375]),
            ..reference_config()
        });
        assert_the_next_wire_is_the_written_tensor(&own_norm, &[&odd], "own mean and std");
        let raw = LlavaNextProcessor::new().with_preprocessor_config(&PreProcessorConfig {
            do_rescale: Some(false),
            do_normalize: Some(false),
            ..reference_config()
        });
        assert_the_next_wire_is_the_written_tensor(&raw, &[&odd], "no rescale or normalize");
    }

    fn of_sample(height: u32, width: u32) -> LlavaNextProcessor {
        let model = serde_json::json!({
            "image_grid_pinpoints": [[height, 2 * height], [2 * height, height], [2 * height, 2 * height]],
            "vision_config": {"image_size": height.max(width), "patch_size": 1},
        });
        let mut config = crop_config(height, width);
        config.size = Some(
            [("shortest_edge".to_string(), height.max(width))]
                .into_iter()
                .collect(),
        );
        LlavaNextProcessor::from_configs(&model, &config)
    }

    #[test]
    fn the_llava_next_wire_of_every_sample_side_is_the_float_tensor_written() {
        let one = lcg_rgb_image(1, 1, 21);
        let wide = lcg_rgb_image(97, 31, 22);
        let square = lcg_rgb_image(64, 64, 23);
        let thin = lcg_rgb_image(301, 5, 24);
        let tall = lcg_rgb_image(5, 301, 25);
        let sides = (1..=48).map(|side| (side, side));
        for (height, width) in sides.chain([(16, 24), (24, 16), (1, 7), (33, 32)]) {
            let processor = of_sample(height, width);
            let shape = processor.preprocess(&[&wide, &square]).unwrap();
            assert_eq!(
                &shape.encoder_input.shape()[1..],
                &[5, 3, height as usize, width as usize],
                "{height}x{width}"
            );
            for (case, batch) in [
                ("a batch of three and five samples", vec![&wide, &square]),
                ("1x1", vec![&one]),
                ("301x5 and 5x301", vec![&thin, &tall]),
            ] {
                let case = format!("sample {height}x{width}, {case}");
                assert_the_next_wire_is_the_written_tensor(&processor, &batch, &case);
            }
        }
    }

    #[test]
    fn the_patch_formula_takes_square_samples_of_whole_steps() {
        for side in [16, 32, 48, 64, 336, 1024] {
            assert!(takes_the_patch_formula(side, side), "{side}");
        }
        for side in [0, 1, 8, 15, 17, 24, 33, 200, 337] {
            assert!(!takes_the_patch_formula(side, side), "{side}");
        }
        for (width, height) in [(336, 320), (16, 32), (300, 336)] {
            assert!(!takes_the_patch_formula(width, height), "{width}x{height}");
        }
    }

    fn bf16_wire(processor: &LlavaNextProcessor, batch: &[&DynamicImage]) -> Vec<u8> {
        let inputs = processor
            .preprocess_wire(batch, EncoderDtype::BFloat16)
            .expect("bfloat16 is written in one pass")
            .unwrap();
        match inputs.encoder_input {
            EncoderInput::Wire { bytes, .. } => bytes,
            _ => panic!("no wire"),
        }
    }

    fn tie_config() -> PreProcessorConfig {
        let mut config = reference_config();
        config.do_normalize = Some(false);
        config.rescale_factor = Some(1.003_906_25);
        config
    }

    #[test]
    fn production_takes_the_patch_formula_where_the_rule_and_the_check_allow() {
        let formula = cfg!(target_arch = "x86_64") && vector_unit();
        for (case, side, processor) in [
            ("default", 336, LlavaNextProcessor::new()),
            (
                "model config alone",
                336,
                LlavaNextProcessor::from_config(&serde_json::json!({})),
            ),
            (
                "reference",
                336,
                LlavaNextProcessor::new().with_preprocessor_config(&reference_config()),
            ),
            ("16", 16, of_sample(16, 16)),
            ("32", 32, of_sample(32, 32)),
            ("48", 48, of_sample(48, 48)),
        ] {
            assert_eq!(
                processor.takes_patch_formula(EncoderDtype::BFloat16),
                formula,
                "{case}"
            );
            assert_eq!(
                processor.base.transforms.formula_side,
                formula.then_some(side),
                "{case}"
            );
            for dtype in [
                EncoderDtype::Float16,
                EncoderDtype::Float32,
                EncoderDtype::Uint8,
            ] {
                assert!(!processor.takes_patch_formula(dtype), "{case} {dtype}");
            }
        }
        let tie = LlavaNextProcessor::new().with_preprocessor_config(&tie_config());
        for (case, processor) in [
            ("17", of_sample(17, 17)),
            ("24", of_sample(24, 24)),
            ("336x320", of_sample(336, 320)),
            ("tie", tie),
        ] {
            assert!(
                !processor.takes_patch_formula(EncoderDtype::BFloat16),
                "{case}"
            );
        }
    }

    #[test]
    fn the_registry_road_settles_the_patch_formula_on_both_config_roads() {
        let model = serde_json::json!({
            "model_type": "llava_next",
            "image_token_index": 32000,
            "image_grid_pinpoints": [[336, 672], [672, 336], [672, 672], [1008, 336], [336, 1008]],
            "vision_config": {"model_type": "clip_vision_model", "image_size": 336, "patch_size": 14},
        });
        let released = PreProcessorConfig::from_json(
            r#"{"aspect_ratio_setting": "anyres", "crop_size": {"height": 336, "width": 336},
                "do_center_crop": true, "do_convert_rgb": true, "do_normalize": true,
                "do_pad": true, "do_rescale": true, "do_resize": true,
                "image_grid_pinpoints": [[336, 672], [672, 336], [672, 672], [1008, 336], [336, 1008]],
                "image_mean": [0.48145466, 0.4578275, 0.40821073],
                "image_processor_type": "LlavaNextImageProcessor",
                "image_std": [0.26862954, 0.26130258, 0.27577711],
                "processor_class": "LlavaNextProcessor", "resample": 3,
                "rescale_factor": 0.00392156862745098, "size": {"shortest_edge": 336}}"#,
        )
        .unwrap();
        let (mean, std) = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]);
        let mut overlaid = serde_json::to_value(&released).unwrap();
        overlaid["image_mean"] = serde_json::json!(mean);
        overlaid["image_std"] = serde_json::json!(std);
        let overlaid: PreProcessorConfig = serde_json::from_value(overlaid).unwrap();
        let mut imagenet = released.clone();
        imagenet.image_mean = Some(mean.to_vec());
        imagenet.image_std = Some(std.to_vec());
        let image = lcg_rgb_image(97, 31, 38);
        let mut wires = Vec::new();
        for (case, config) in [
            ("parsed", &released),
            ("kwargs laid over", &overlaid),
            ("ImageNet configured", &imagenet),
        ] {
            let processor = LlavaNextProcessor::from_configs(&model, config);
            processor.validate().unwrap();
            assert_eq!(processor.sample_size(), (336, 336), "{case}");
            assert_eq!(
                processor.takes_patch_formula(EncoderDtype::BFloat16),
                vector_unit(),
                "{case}"
            );
            assert_eq!(
                processor.base.transforms.formula_side,
                vector_unit().then_some(336),
                "{case}"
            );
            assert_the_next_wire_is_the_written_tensor(&processor, &[&image], case);
            wires.push(bf16_wire(&processor, &[&image]));
        }
        assert_eq!(
            wires[1], wires[2],
            "the kwargs are ImageNet's normalization"
        );
        assert_ne!(wires[0], wires[1], "the kwargs change the normalization");
    }

    fn vector_unit() -> bool {
        #[cfg(target_arch = "x86_64")]
        return std::arch::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        false
    }

    #[test]
    fn the_formula_road_refuses_an_uncountable_batch_before_it_prepares_a_patch() {
        let processor = LlavaNextProcessor::new();
        let Some(formula) = processor.base.transforms.patch_formula.as_ref() else {
            return;
        };
        let sample = || lcg_rgb_image(1, 1, 5);
        let samples = vec![
            (0..5).map(|_| sample()).collect::<Vec<_>>(),
            (0..5).map(|_| sample()).collect(),
        ];
        let mut prepared = 0;
        let refused = batch_patches_by_formula(&samples, formula, 1 << 30, |image| {
            prepared += 1;
            Cow::Borrowed(image)
        });
        assert!(
            matches!(&refused, Err(TransformError::ReserveRefused(reason)) if reason.contains("overflows usize")),
            "{refused:?}"
        );
        assert_eq!(prepared, 0);
    }

    #[test]
    fn the_patch_formula_writes_every_patch_of_a_batch() {
        if !LlavaNextProcessor::new().takes_patch_formula(EncoderDtype::BFloat16) {
            return;
        }
        let mut imagenet = reference_config();
        imagenet.image_mean = Some(vec![0.485, 0.456, 0.406]);
        imagenet.image_std = Some(vec![0.229, 0.224, 0.225]);
        let other = LlavaNextProcessor::new().with_preprocessor_config(&imagenet);
        assert!(
            other.base.transforms.patch_formula.is_some(),
            "the formula reproduces ImageNet's table"
        );
        let own = LlavaNextProcessor::new().with_preprocessor_config(&reference_config());
        let mut swapped = own.clone();
        swapped
            .base
            .transforms
            .patch_formula
            .clone_from(&other.base.transforms.patch_formula);
        let wide = lcg_rgb_image(97, 31, 31);
        let square = lcg_rgb_image(500, 500, 32);
        let samples = |image: &DynamicImage| own.samples(&[image]).unwrap().per_image[0].len();
        assert_eq!(samples(&square), 5);
        assert_eq!(samples(&wide), 3);
        for batch in [vec![&square, &wide], vec![&wide, &square], vec![&square]] {
            let written = bf16_wire(&swapped, &batch);
            assert_eq!(written, bf16_wire(&other, &batch));
            assert_ne!(written, bf16_wire(&own, &batch));
        }
    }

    #[test]
    fn a_sample_size_changed_after_the_processor_was_made_is_written_by_the_table() {
        let mut config = reference_config();
        config.do_center_crop = Some(false);
        config.size = None;
        let mut processor = LlavaNextProcessor::new().with_preprocessor_config(&config);
        assert_eq!(processor.sample_size(), (336, 336));
        processor.base.image_size = 24;
        assert_eq!(processor.sample_size(), (24, 24));
        let image = lcg_rgb_image(97, 31, 35);
        assert_the_next_wire_is_the_written_tensor(&processor, &[&image], "image size 24");
    }

    #[test]
    fn a_crop_changed_after_the_processor_was_made_is_written_by_the_table() {
        let mut processor = LlavaNextProcessor::new().with_preprocessor_config(&reference_config());
        let settled = processor.base.transforms.formula_side;
        assert_eq!(settled.is_some(), vector_unit());
        processor.base.transforms.crop_size = Some((24, 24));
        assert_eq!(processor.sample_size(), (24, 24));
        assert_eq!(processor.base.transforms.formula_side, settled);
        let image = lcg_rgb_image(97, 31, 36);
        assert_the_next_wire_is_the_written_tensor(&processor, &[&image], "crop 24 in place");
    }

    #[test]
    fn a_base_given_another_config_after_the_processor_was_made_is_written_by_the_table() {
        let mut imagenet = reference_config();
        imagenet.image_mean = Some(vec![0.485, 0.456, 0.406]);
        imagenet.image_std = Some(vec![0.229, 0.224, 0.225]);
        let image = lcg_rgb_image(97, 31, 37);
        for (case, config) in [
            ("crop 24", crop_config(24, 24)),
            ("tie normalization", tie_config()),
            ("ImageNet normalization", imagenet),
        ] {
            let mut processor =
                LlavaNextProcessor::new().with_preprocessor_config(&reference_config());
            processor.base = processor.base.with_preprocessor_config(&config);
            assert_eq!(processor.base.transforms.formula_side, None, "{case}");
            assert_the_next_wire_is_the_written_tensor(&processor, &[&image], case);
        }
    }

    #[test]
    fn a_normalization_the_formula_does_not_reproduce_is_written_by_the_table() {
        let processor = LlavaNextProcessor::new().with_preprocessor_config(&tie_config());
        let image = lcg_rgb_image(1000, 700, 33);
        let square = lcg_rgb_image(336, 336, 34);
        assert_the_next_wire_is_the_written_tensor(&processor, &[&image], "tie, one image");
        assert_the_next_wire_is_the_written_tensor(
            &processor,
            &[&square, &image],
            "tie, a batch of three and five samples",
        );
    }

    #[test]
    fn the_llava_next_one_pass_wire_refuses_what_the_float_path_refuses_and_leaves_uint8_alone() {
        let processor = LlavaNextProcessor::new();
        let samples = vec![vec![
            DynamicImage::ImageRgb8(gradient(336, 336, 3)),
            DynamicImage::ImageRgb8(gradient(1, 336, 5)),
        ]];
        let writer = WireWriter::of_table(&processor.base.transforms.table, EncoderDtype::BFloat16)
            .expect("bfloat16 has a writer");
        assert!(matches!(
            batch_patches_into_wire(&samples, &writer, Cow::Borrowed),
            Err(TransformError::InvalidShape { .. })
        ));
        assert!(matches!(
            processor.preprocess_wire(&[], EncoderDtype::Float32),
            Some(Err(TransformError::EmptyBatch))
        ));
        let image = lcg_rgb_image(64, 48, 9);
        assert!(processor
            .preprocess_wire(&[&image], EncoderDtype::Uint8)
            .is_none());
    }

    #[test]
    fn a_llava_next_resize_target_of_zero_is_refused() {
        let refusal = |json: &str| {
            let config = PreProcessorConfig::from_json(json).unwrap();
            LlavaNextProcessor::new()
                .with_preprocessor_config(&config)
                .validate()
                .map_err(|error| error.to_string())
        };
        let beside_a_crop = refusal(
            r#"{"size": {"shortest_edge": 0}, "crop_size": {"height": 336, "width": 336}}"#,
        )
        .unwrap_err();
        assert!(
            beside_a_crop.contains("LLaVA-NeXT size must be positive"),
            "{beside_a_crop}"
        );
        let no_crop = refusal(r#"{"size": {"shortest_edge": 0}}"#).unwrap_err();
        assert!(no_crop.contains("must be positive"), "{no_crop}");
        assert!(LlavaNextProcessor::new()
            .with_preprocessor_config(&reference_config())
            .validate()
            .is_ok());
    }

    #[test]
    fn the_batch_length_refuses_a_size_that_overflows() {
        let crop =
            |side| LlavaNextProcessor::new().with_preprocessor_config(&crop_config(side, side));
        assert!(crop(336).validate().is_ok());
        let refusal = crop(u32::MAX).validate().unwrap_err().to_string();
        assert!(refusal.contains("more bytes than usize holds"), "{refusal}");

        let patch = 3 * 336 * 336;
        let refused = |result: Result<usize, TransformError>| {
            matches!(
                result,
                Err(TransformError::ReserveRefused(reason)) if reason.contains("overflows usize")
            )
        };
        let images = usize::MAX / (patch * 2) + 1;
        let shape = [images, 1, 3, 336, 336];
        assert_eq!(
            batch_len(&shape, 1, "LLaVA-NeXT patch output").ok(),
            Some(images * patch)
        );
        for element_size in [2, 4] {
            assert!(
                refused(batch_len(&shape, element_size, "LLaVA-NeXT patch output")),
                "{element_size}"
            );
        }
        let over = usize::MAX / patch + 1;
        assert!(refused(batch_len(
            &[over, 1, 3, 336, 336],
            1,
            "LLaVA-NeXT patch output"
        )));
        assert!(refused(batch_len(
            &[1, over, 3, 336, 336],
            1,
            "LLaVA-NeXT patch output"
        )));
        let most = usize::MAX / (patch * 4);
        assert_eq!(
            batch_len(&[1, most, 3, 336, 336], 4, "LLaVA-NeXT patch output").ok(),
            Some(most * patch * 4)
        );
    }

    fn reference_config() -> PreProcessorConfig {
        PreProcessorConfig::from_json(
            r#"{"crop_size": {"height": 336, "width": 336}, "do_center_crop": true,
                "do_convert_rgb": true, "do_normalize": true, "do_rescale": true,
                "do_resize": true,
                "image_mean": [0.48145466, 0.4578275, 0.40821073],
                "image_std": [0.26862954, 0.26130258, 0.27577711],
                "resample": 3, "rescale_factor": 0.00392156862745098,
                "size": {"shortest_edge": 336}}"#,
        )
        .unwrap()
    }

    fn crop_config(height: u32, width: u32) -> PreProcessorConfig {
        let mut config = reference_config();
        config.crop_size = Some(
            [("height".to_string(), height), ("width".to_string(), width)]
                .into_iter()
                .collect(),
        );
        config
    }

    fn anyres_with_crop(height: u32, width: u32) -> LlavaNextProcessor {
        LlavaNextProcessor::new().with_preprocessor_config(&crop_config(height, width))
    }

    fn token_counts(processor: &LlavaNextProcessor) -> [usize; 4] {
        [(70, 100), (1366, 768), (640, 480), (100, 31)]
            .map(|(width, height)| processor.calculate_num_tokens(width, height).unwrap_or(0))
    }

    fn f32_at(bytes: &[u8], index: usize) -> f32 {
        f32::from_le_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap())
    }

    struct Pinned {
        width: u32,
        height: u32,
        seed: u32,
        digest: &'static str,
        witnesses: &'static [(usize, f32, f32)],
    }

    fn assert_pinned(bytes: &[u8], case: &Pinned) {
        use sha2::{Digest, Sha256};

        let Pinned {
            width,
            height,
            digest,
            witnesses,
            ..
        } = case;
        for &(index, previous, reference) in *witnesses {
            let value = f32_at(bytes, index);
            assert!(
                value.to_bits() == reference.to_bits(),
                "{width}x{height} element {index}: {value} (the previous code gave {previous}, \
                 the reference {reference})"
            );
        }
        assert_eq!(hex(&Sha256::digest(bytes)), *digest, "{width}x{height}");
    }

    #[test]
    fn shortest_edge_resize_truncates_the_long_side_as_the_reference() {
        assert_eq!(shortest_edge_size((47, 22), 336), (717, 336)); // 717.8: not 718
        assert_eq!(shortest_edge_size((22, 47), 336), (336, 717));
        assert_eq!(shortest_edge_size((1024, 768), 336), (448, 336));
        assert_eq!(shortest_edge_size((336, 336), 336), (336, 336));
    }

    #[test]
    fn a_config_without_resample_resizes_bicubic_like_the_reference() {
        let bicubic = LlavaTransforms::new(&PreProcessorConfig::default());
        assert_eq!(bicubic.filter, FilterType::CatmullRom);
        let bilinear = PreProcessorConfig {
            resampling: Some(2),
            ..Default::default()
        };
        assert_eq!(LlavaTransforms::new(&bilinear).filter, FilterType::Triangle);
    }

    #[test]
    fn a_size_of_a_height_and_a_width_is_the_size_of_the_resized_image() {
        use sha2::{Digest, Sha256};

        let images = [
            (47, 22, 17),
            (22, 47, 19),
            (1000, 700, 31),
            (700, 1000, 37),
            (500, 300, 41),
            (60, 60, 43),
        ];
        let mut wrong = Vec::new();
        let mut read = |pad, keys: &str, images: &[_], shape, digests: &[&str]| {
            let [rows, columns]: [usize; 2] = shape;
            let tokens = (rows / 14) * (columns / 14);
            let model = serde_json::json!({
                "image_aspect_ratio": if pad { "pad" } else { "square" },
                "vision_config": {"patch_size": 14, "image_size": 336}
            });
            let config = PreProcessorConfig::from_json(&format!(
                r#"{{{keys}, "do_convert_rgb": true, "do_normalize": true,
                    "do_rescale": true, "rescale_factor": 0.00392156862745098,
                    "image_mean": [0.48145466, 0.4578275, 0.40821073],
                    "image_std": [0.26862954, 0.26130258, 0.27577711]}}"#
            ))
            .unwrap();
            let processor = LlavaProcessor::from_configs(&model, &config);
            for (index, &(width, height, seed)) in images.iter().enumerate() {
                let image = lcg_rgb_image(width, height, seed);
                let result = processor.preprocess(&[&image]).unwrap();
                let made = (
                    result.encoder_input.shape().to_vec(),
                    result.feature_token_counts.clone(),
                    processor.calculate_num_tokens(width, height).unwrap(),
                );
                let bytes = result.encoder_input.write_as(EncoderDtype::Float32);
                let digest = hex(&Sha256::digest(&bytes));
                let pinned = digests.get(index).copied().unwrap_or(digest.as_str());
                if made != (vec![1, 3, rows, columns], vec![tokens], tokens) || pinned != digest {
                    wrong.push(format!(
                        "pad {pad} {keys} {width}x{height}: {made:?} {digest}"
                    ));
                }
            }
        };

        let pair = r#""size": {"height": 448, "width": 448}, "do_center_crop": false"#;
        let square = [
            "77064a6a10ce1fa1e4d8b056ebb0c7bd45c3e0cdf79b8baaa30eaa85ceaeaff5",
            "f5a7b72b7b90c536eac5f7f640cba53906b4d58f60ef8ffd5c138ba90e6d78ce",
            "a3d855e5676916a563d3e3c4d859fcf00655c9df46be23307aab5292c6d60d9d",
            "93cee85e8c437c918b6e4bdbcab9d341a2594bb87e937157679753d8b507e4ee",
            "606e96f81a49a0a8dab0070f2fee8d20997ab02f0acaa5e02021356e2cd298b6",
            "634b53138a81768369b63553258d5492a2622f7cf88f8b3e3aa7ada45392feef",
        ];
        read(false, pair, &images, [448, 448], &square);
        let list = r#""size": [448, 448], "do_center_crop": false"#;
        read(false, list, &images, [448, 448], &square);
        read(
            false,
            r#""size": {"height": 448, "width": 448}, "crop_size": {"height": 336, "width": 336}"#,
            &images,
            [336, 336],
            &[
                "8e3b15ae4e23d8526f5ec37f898cdc6dc8146c69d90b257141777f873d1056f7",
                "c512f963c4ba6b6596ab972f1112c6fefeae61cfdea000fefc19b81cf8ee3904",
                "048b512eed30156fdb1a68600cdfcbdb0b48442b9448460ba417da662c149901",
                "a6860c30357b04bb23d5421eb58b0fb1e9b06b06572c77692ae08dcb64efc87b",
                "039b2355a63df55ad137b838b52f3862c6b0d3de0a998acaa6b5ce0ed32b3383",
                "e882cceda4a469970a4b914f9a1924d16848a088d6a54d4b5e2fdee478612911",
            ],
        );
        let wide = r#""size": {"height": 336, "width": 448}, "do_center_crop": false"#;
        read(
            false,
            wide,
            &images,
            [336, 448],
            &[
                "b2097e66bbdc04970230fa53614df6bd911955893f3c3275a45bd88d4737d849",
                "5eb7034f32fadf8ab4140ebc22cc735fece02fbeafda102b3cbe669849fd7c1b",
                "a85e154924368f90d237c4e51ab66b26eb5d3464b4de73366a4cc63dd5235f20",
                "071472a42421c8e872e95adb07e9266667dfd970440ed48296887ef14f9de67e",
                "4a51150dc99fd9f79b7e62fa9f20b1a84d05ebb8ac2efad86b7e8f1572f4dbcc",
                "ebcb67eef83277f5c60fdf44c7abb0e2954d59f8fe2eecd941c3facd30356f57",
            ],
        );
        read(
            false,
            r#""size": {"height": 336, "width": 448}, "crop_size": {"height": 224, "width": 224}"#,
            &images,
            [224, 224],
            &[
                "eea0d7966ef40457702cc1bf2578baf8f01d4415d6d166a764503a40d1463396",
                "5f463d8dcf568e388fcea286b36e597558136503a451cf61798dfe0279321b03",
                "40987ec75c61ec5cafc9897bbc1d0998eeb79ab70c9a928f90e53c3ecf6c5190",
            ],
        );
        let crop = r#""crop_size": {"height": 336, "width": 336}"#;
        for (size, digests) in [
            (
                r#"{"height": 336, "width": 224}"#,
                [
                    "c9d8645aabfa013fbab9fbdcb8f2b97bfb0e1f8396883d6d0e3ef11b408bc277",
                    "6e6d3de0e59f3162d9a8f74cdf20fc71534e11ec88d8f73947450eeb95569a47",
                    "9c5b8cb4f2ec8f375ca309b2f6a0ec789f0a5cc994d1196b1877e1bccbfcdd96",
                ],
            ),
            (
                r#"{"height": 448, "width": 224}"#,
                [
                    "41cd1d8e8a7bb554db5438af87175767e2426aca121392498c8077fceacfa9ce",
                    "9e2dd2aeea2f527caf3f5e29a05f059165fec4477a0f9e1b9954d12efa8fe92d",
                    "ab7477f1e76b1ba1b198f3f4e8958d79fd93b245642ff855ac9e2adf2b3f8065",
                ],
            ),
            (
                r#"{"height": 224, "width": 280}"#,
                [
                    "171d3eea6d8f4747278fd9447eb367710fcc39c976c68457a2a5820cf8d2db13",
                    "0905187deec34986391790d3261b47188e588ae321dc8296ee167364da18b051",
                    "123891309234cedc758c2f4f360aa82cb4cd76ae0602c15544f65e279f4e3bc0",
                ],
            ),
        ] {
            let keys = format!(r#""size": {size}, {crop}"#);
            read(false, &keys, &images, [336, 336], &digests);
        }
        read(
            true,
            wide,
            &images,
            [336, 448],
            &[
                "94c0df244d2d317d6c944819c1b529f68d64f6c2f8a29d48defe5289f1b1677f",
                "cac8de204083a5043c16d5171116a8060b28074b00c61a76d7fe067e40f1bc33",
                "6ad4494662c5cebacd786aeee5e94048d13e28514c99b015942697cca80ff7bf",
            ],
        );
        read(
            true,
            r#""size": {"height": 336, "width": 448}"#,
            &images[2..3],
            [336, 336],
            &[],
        );
        let bilinear = format!(r#"{pair}, "resample": 2"#);
        read(false, &bilinear, &images, [448, 448], &[]);

        for (size, shape) in [
            (r#"{"shortest_edge": 448}"#, [448, 640]),
            ("448", [448, 640]),
            ("[448]", [448, 640]),
            (
                r#"{"height": 448, "width": 448, "shortest_edge": 336}"#,
                [448, 640],
            ),
            (r#"{"height": 448}"#, [448, 640]),
            (r#"{"height": 448, "width": 0}"#, [448, 640]),
            (
                r#"{"height": 448, "width": 448}, "do_resize": false"#,
                [700, 1000],
            ),
        ] {
            let keys = format!(r#""size": {size}, "do_center_crop": false"#);
            read(false, &keys, &images[2..3], shape, &[]);
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    #[test]
    fn anyres_token_counts_truncate_the_unpadded_side_as_the_reference() {
        let processor = LlavaNextProcessor::new();
        for (width, height, tokens) in [
            (1366, 768, 1850),  // rounded: 1948
            (2560, 1080, 1944), // rounded: 1992
            (100, 31, 1262),    // rounded: 1360
            (1920, 1080, 1948),
            (1024, 768, 2340),
        ] {
            assert_eq!(
                processor.calculate_num_tokens(width, height).unwrap_or(0),
                tokens,
                "{width}x{height}"
            );
        }
    }

    #[test]
    fn the_anyres_count_follows_a_crop_larger_than_the_size_as_the_reference() {
        let stock = [984, 1850, 2340, 1262];
        assert_eq!(token_counts(&anyres_with_crop(336, 336)), stock);
        assert_eq!(
            token_counts(&anyres_with_crop(336, 449)),
            [1176, 1362, 1560, 1098]
        );
        assert_eq!(
            token_counts(&anyres_with_crop(449, 336)),
            [stock[0], 2042, 2144, stock[3]]
        );
        assert_eq!(
            token_counts(&anyres_with_crop(448, 448)),
            [stock[0], 1618, 1816, stock[3]]
        );
        assert_eq!(token_counts(&anyres_with_crop(336, 700)), [1200; 4]);
        assert_eq!(
            token_counts(&anyres_with_crop(322, 700)),
            [1151, 1150, 1150, 1151]
        );
    }

    #[test]
    fn the_anyres_count_follows_a_crop_smaller_than_the_size_as_the_reference() {
        assert_eq!(
            token_counts(&anyres_with_crop(224, 224)),
            [464, 1530, 2020, 942]
        );
        assert_eq!(
            token_counts(&anyres_with_crop(336, 224)),
            [792, 1658, 2148, 1070]
        );
        assert_eq!(
            token_counts(&anyres_with_crop(224, 336)),
            [592, 1658, 2148, 1070]
        );

        let mut config = crop_config(224, 224);
        config.do_center_crop = Some(false);
        let processor = LlavaNextProcessor::new().with_preprocessor_config(&config);
        assert_eq!(token_counts(&processor), [984, 1850, 2340, 1262]);
    }

    #[test]
    fn the_anyres_count_follows_a_size_other_than_the_models_image_size_as_the_reference() {
        let mut config = crop_config(224, 224);
        config.size = Some([("shortest_edge".to_string(), 224)].into_iter().collect());
        let processor = LlavaNextProcessor::new().with_preprocessor_config(&config);
        assert_eq!(processor.base.image_size, 336);
        assert_eq!(token_counts(&processor), [464, 1530, 2020, 942]);

        let image = DynamicImage::ImageRgb8(gradient(1366, 768, 3));
        let result = processor.preprocess(&[&image]).unwrap();
        assert_eq!(result.encoder_input.shape(), &[1, 10, 3, 224, 224]);
        assert_eq!(result.feature_token_counts[0], 1530);
    }

    #[test]
    fn the_byte_table_carries_the_reference_arithmetic() {
        let levels: [(u8, [u32; 3]); 4] = [
            (0, [0xbfe5_68dc, 0xbfe0_44b7, 0xbfbd_77d8]), // was bfe568db bfe044b8 bfbd77d7
            (1, [0xbfe3_8a80, 0xbfde_58f1, 0xbfbb_a5e2]), // was bfe38a7f bfde58f1 bfbba5e1
            (128, [0x3d9c_560e, 0x3e2c_f360, 0x3eae_0dc1]), // was 3d9c561f 3e2cf36b 3eae0dc4
            (255, [0x3ff7_1542, 0x4004_cae4, 0x4009_5661]), // was 3ff71541 4004cae5 40095660
        ];
        let processor = LlavaProcessor::new().with_preprocessor_config(&reference_config());
        let plane = 336 * 336;
        for (level, bits) in levels {
            let image = create_test_image(336, 336, Rgb([level, level, level]));
            let result = processor.preprocess(&[&image]).unwrap();
            let bytes = result.encoder_input.write_as(EncoderDtype::Float32);
            assert_eq!(bytes.len(), 3 * plane * 4);
            for (channel, expected) in bits.into_iter().enumerate() {
                let differing = (channel * plane..(channel + 1) * plane)
                    .filter(|&index| f32_at(&bytes, index).to_bits() != expected)
                    .count();
                assert_eq!(
                    differing,
                    0,
                    "level {level} channel {channel}: {} elements are not {:e}",
                    differing,
                    f32::from_bits(expected)
                );
            }
        }
    }

    #[test]
    fn square_pixels_match_the_reference_bit_for_bit() {
        let cases = [
            Pinned {
                width: 47,
                height: 22,
                seed: 17,
                digest: "689379d9448235ebb241c2469828e6ca07bb76fd2085e463a0cb03680b5e7734",
                witnesses: &[
                    (0, 1.3755962, 1.3609976),
                    (1, 1.3901947, 1.3755959),
                    (168_469, 0.108866245, 0.13888161),
                    (338_687, 1.5202143, 1.5059942),
                ],
            },
            Pinned {
                width: 22,
                height: 47,
                seed: 19,
                digest: "93820fb925930e91c5352aaae675674154c2cce424534a0ad3a53d82d42745b7",
                witnesses: &[
                    (0, 0.36830464, 0.38290295),
                    (1, 0.3537062, 0.36830452),
                    (168_207, 1.9998451, 1.9848369),
                    (338_687, -0.04399298, -0.029773047),
                ],
            },
        ];
        let processor = LlavaProcessor::new().with_preprocessor_config(&reference_config());
        for case in &cases {
            let image = lcg_rgb_image(case.width, case.height, case.seed);
            let result = processor.preprocess(&[&image]).unwrap();
            assert_eq!(result.encoder_input.shape(), &[1, 3, 336, 336]);
            assert_pinned(&result.encoder_input.write_as(EncoderDtype::Float32), case);
        }
    }

    #[test]
    fn a_side_of_zero_or_left_out_still_loads_and_cuts_a_square() {
        let rows = [
            (r#"{"crop_size": {"height": 336, "width": 0}}"#, 336),
            (r#"{"crop_size": {"height": 0, "width": 336}}"#, 0),
            (r#"{"size": {"shortest_edge": 0}}"#, 0),
            (r#"{"crop_size": {"height": 336}}"#, 336),
            (r#"{"crop_size": {"width": 336}}"#, 224),
        ];
        let read = |json: &str, width: u32, height: u32, seed| {
            let config = PreProcessorConfig::from_json(json).unwrap();
            let processor = LlavaProcessor::new().with_preprocessor_config(&config);
            processor.validate()?;
            let result = processor.preprocess(&[&lcg_rgb_image(width, height, seed)])?;
            Ok::<_, TransformError>((
                result.encoder_input.shape().to_vec(),
                result.feature_token_counts.clone(),
                processor.calculate_num_tokens(width, height)?,
                result.encoder_input.write_as(EncoderDtype::Float32),
            ))
        };
        let mut wrong = Vec::new();
        for (json, side) in rows {
            let tokens = (side / 14) * (side / 14);
            let square = format!(r#"{{"crop_size": {{"height": {side}, "width": {side}}}}}"#);
            for (width, height, seed) in [(1000, 700, 31), (700, 1000, 37)] {
                let made = read(json, width, height, seed);
                let holds = made.as_ref().is_ok_and(|(shape, counts, count, bytes)| {
                    shape == &[1, 3, side, side]
                        && counts == &[tokens]
                        && *count == tokens
                        && (side == 0
                            || read(&square, width, height, seed)
                                .is_ok_and(|written| written.3 == *bytes))
                });
                if !holds {
                    let made = made.map(|(shape, counts, count, _bytes)| (shape, counts, count));
                    wrong.push(format!("{json} {width}x{height}: {made:?}"));
                }
            }
        }
        assert_eq!(wrong, Vec::<String>::new());
    }

    #[test]
    fn a_crop_of_two_different_sides_gives_a_tensor_of_those_sides() {
        use sha2::{Digest, Sha256};

        let images = [
            (47, 22, 17),
            (22, 47, 19),
            (45, 22, 23),
            (22, 45, 29),
            (1000, 700, 31),
            (700, 1000, 37),
            (100, 60, 41),
            (60, 60, 43),
        ];
        let mut bilinear = crop_config(336, 224);
        bilinear.resampling = Some(2);
        let mut unresized = crop_config(336, 224);
        unresized.do_resize = Some(false);

        let mut wrong = Vec::new();
        let mut read = |mode: &str, config: &PreProcessorConfig, images: &[_], digests: &[&str]| {
            let processor = LlavaProcessor::new().with_preprocessor_config(config);
            for (index, &(width, height, seed)) in images.iter().enumerate() {
                let image = lcg_rgb_image(width, height, seed);
                let result = processor.preprocess(&[&image]).unwrap();
                let made = (
                    result.encoder_input.shape().to_vec(),
                    result.feature_token_counts.clone(),
                    processor.calculate_num_tokens(width, height).unwrap(),
                );
                let bytes = result.encoder_input.write_as(EncoderDtype::Float32);
                let digest = hex(&Sha256::digest(&bytes));
                let pinned = digests.get(index).copied().unwrap_or(digest.as_str());
                if made != (vec![1, 3, 336, 224], vec![384], 384) || pinned != digest {
                    wrong.push(format!("{mode} {width}x{height}: {made:?} {digest}"));
                }
            }
        };
        read(
            "bicubic",
            &crop_config(336, 224),
            &images,
            &[
                "90c674556a07a6849998e66effc80b13ac0a624f402c6394799a121f5b89a46a",
                "6e35e53d42ecabc5988f68dd24e9c5e9b27cdf12d9a8441aae4d43c19c2a0370",
                "8550ce6f265285fd7a999d1c4efd771ff93e814f81c1e0a65ad80373b0a653a8",
                "d581e7f593aa6166ab794948ff64b1b257fb80a711bdcd9b377c0e64a42e901c",
                "47bc98720135025dfa1af973fb052a5716b26d961a11a2989e93341933fd325a",
                "e4e864164a3ec0140a260cc8e667950974ccdcb6c3f592d3cb8a5d30384822d9",
                "429780e671e6262a92161bfe95ce6352531c6ae4c407361837528d7c2df95c56",
                "56bd71e2459bfb21f2332dc54026226c5c736a8899eb3c8aebe15c60b0bcf3ef",
            ],
        );
        read("bilinear", &bilinear, &images, &[]);
        read(
            "no resize",
            &unresized,
            &images[4..6],
            &[
                "5dad50de1d30f02ce74208c658824d970941a5349b5e144a1f5990c0cde6201f",
                "af2233f7b7c43aab32fd19cb4917985996529099e4762d76ca2021697f403a25",
            ],
        );
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    #[test]
    fn a_side_under_the_crop_is_filled_up_to_the_crop() {
        use sha2::{Digest, Sha256};

        let mut small = reference_config();
        small.size = Some([("shortest_edge".to_string(), 224)].into_iter().collect());
        let mut unresized = reference_config();
        unresized.do_resize = Some(false);

        let rows = [
            (
                &small,
                1000,
                700,
                31,
                "f3961f8635bab486b685c1ad367d6f766ce8e8ee29bf187d476bcee36be3dfc1",
            ),
            (
                &small,
                1000,
                300,
                59,
                "0395cb280e2a632667d32d8b85995504870bd2870ba77f2eda5712acfb1eda26",
            ),
            (
                &unresized,
                100,
                60,
                41,
                "795671cb711289509fc8b96bf9ad6f1ff479a99fb1c4f9598bfda901a557a280",
            ),
            (
                &unresized,
                101,
                61,
                53,
                "68db2ddf381690e3b298563a3c3cbad8259ff2f3cd5ddda33ee89d530df450d3",
            ),
        ];
        let mut wrong = Vec::new();
        for (config, width, height, seed, pinned) in rows {
            let processor = LlavaProcessor::new().with_preprocessor_config(config);
            let image = lcg_rgb_image(width, height, seed);
            let result = processor.preprocess(&[&image]).unwrap();
            let made = (
                result.encoder_input.shape().to_vec(),
                result.feature_token_counts.clone(),
                processor.calculate_num_tokens(width, height).unwrap(),
            );
            let bytes = result.encoder_input.write_as(EncoderDtype::Float32);
            let digest = hex(&Sha256::digest(&bytes));
            if made != (vec![1, 3, 336, 336], vec![576], 576) || digest != pinned {
                wrong.push(format!("{width}x{height}: {made:?} {digest}"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    #[test]
    fn a_crop_of_two_different_sides_fills_each_side_up_to_its_own_length() {
        use sha2::{Digest, Sha256};

        let mut tall = crop_config(336, 224);
        tall.do_resize = Some(false);
        let mut wide = crop_config(224, 336);
        wide.do_resize = Some(false);
        let mut small = crop_config(336, 224);
        small.size = Some([("shortest_edge".to_string(), 224)].into_iter().collect());

        let rows = [
            (
                &tall,
                224,
                336,
                61,
                (336, 224),
                "2c8850c7ebffb5bde7c474ab9b5ea023897f8dc2d7be00fc4b3ba65dbcb3df89",
            ),
            (
                &tall,
                100,
                336,
                67,
                (336, 224),
                "1a659ee180880fac9396ad202b75327995f1ede88213bbbfd7ce066cb0546803",
            ),
            (
                &tall,
                224,
                100,
                71,
                (336, 224),
                "dd6e0121ebe069edea24f3884076aa8007c1999b169a5d05c9fdacd3ac9b2540",
            ),
            (
                &tall,
                100,
                60,
                73,
                (336, 224),
                "7d1430d55baf257d00cabc5cf9b9fdc49d0a373c983182c2789eb296f0a9d307",
            ),
            (
                &tall,
                100,
                500,
                101,
                (336, 224),
                "a70e173ca428e9e4b6735489efe23296ce5722a4d2a5ec50e4ea14b464b0a65a",
            ),
            (
                &wide,
                100,
                224,
                83,
                (224, 336),
                "7729985bcab6f623c7457778cf7cdb917b5b5961f6f48fa7e96532e253a1a467",
            ),
            (
                &wide,
                224,
                100,
                89,
                (224, 336),
                "7003115c997bdc75a833105f79668733fddd24619e94bdb2108a666e02ea3b6c",
            ),
            (
                &small,
                700,
                1000,
                37,
                (336, 224),
                "7c6fe532746297daccb37e30619ed182b86f6543805bae0cd8fdc7a5c69eafe0",
            ),
            (
                &tall,
                300,
                100,
                79,
                (336, 224),
                "4b1e34deaa8ab7a472deee04dc7981bf6bf7d75020ef2ded05c9b810d7357d98",
            ),
            (
                &wide,
                336,
                224,
                97,
                (224, 336),
                "78841297fc8d7b170ff9ef25f0fc0f135f6abe1ed2b65c994385b62d7f874c3a",
            ),
            (
                &wide,
                300,
                100,
                79,
                (224, 336),
                "c7c1c7a4c3e5e5b45ca7a94fd7d1924c04416c98f147243553323720b4b023f1",
            ),
            (
                &small,
                1000,
                700,
                31,
                (336, 224),
                "190eb8fcc1b3ff4b4e4219a9b751639b37b297ee38f13bb53c9d6707b46c2d96",
            ),
        ];
        let mut wrong = Vec::new();
        for (config, width, height, seed, (tensor_h, tensor_w), pinned) in rows {
            let processor = LlavaProcessor::new().with_preprocessor_config(config);
            let image = lcg_rgb_image(width, height, seed);
            let result = processor.preprocess(&[&image]).unwrap();
            let tokens = (tensor_h / 14) * (tensor_w / 14);
            let made = (
                result.encoder_input.shape().to_vec(),
                result.feature_token_counts.clone(),
                processor.calculate_num_tokens(width, height).unwrap(),
            );
            let bytes = result.encoder_input.write_as(EncoderDtype::Float32);
            let digest = hex(&Sha256::digest(&bytes));
            if made != (vec![1, 3, tensor_h, tensor_w], vec![tokens], tokens) || digest != pinned {
                wrong.push(format!("{width}x{height}: {made:?} {digest}"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    #[test]
    fn images_of_three_shapes_in_one_call_are_each_the_crop() {
        use sha2::{Digest, Sha256};

        let mut config = crop_config(224, 336);
        config.size = Some([("shortest_edge".to_string(), 224)].into_iter().collect());
        let processor = LlavaProcessor::new().with_preprocessor_config(&config);
        let images = [
            lcg_rgb_image(224, 224, 41),
            lcg_rgb_image(336, 224, 43),
            lcg_rgb_image(1000, 500, 59),
        ];
        let result = processor
            .preprocess(&[&images[0], &images[1], &images[2]])
            .unwrap();
        assert_eq!(result.encoder_input.shape().to_vec(), vec![3, 3, 224, 336]);
        assert_eq!(result.feature_token_counts, vec![384, 384, 384]);
        let bytes = result.encoder_input.write_as(EncoderDtype::Float32);
        assert_eq!(
            hex(&Sha256::digest(&bytes)),
            "2e4d59d959890c10b18e904742bbbfc4ffb079a4b43d944ea422df1b960e5207"
        );
    }

    #[test]
    fn anyres_patches_match_the_reference_bit_for_bit() {
        let cases = [
            Pinned {
                width: 50,
                height: 80,
                seed: 23,
                digest: "0a3e2fce52f497bbb9924bf4c53c3f86de8a802dde9b92fb571e9247e36eec18",
                witnesses: &[
                    (0, 1.3901947, 1.3609976),
                    (1, 1.404793, 1.3755959),
                    (515_366, -0.041211426, 0.003811711),
                    (1_016_063, -1.4802197, -1.4802198),
                ],
            },
            Pinned {
                width: 90,
                height: 40,
                seed: 29,
                digest: "5d3e3201a87eff97701f05e6776916b659837e5b4bdbc10f51401bb25d3007ba",
                witnesses: &[
                    (0, 0.10553299, 0.120131284),
                    (1, 0.0033440161, 0.0033438762),
                    (504_902, 0.67916137, 0.67916125),
                    (1_016_063, -1.4802197, -1.4802198),
                ],
            },
        ];
        let processor = LlavaNextProcessor::new().with_preprocessor_config(&reference_config());
        for case in &cases {
            let image = lcg_rgb_image(case.width, case.height, case.seed);
            let result = processor.preprocess(&[&image]).unwrap();
            assert_eq!(result.encoder_input.shape(), &[1, 3, 3, 336, 336]);
            assert_pinned(&result.encoder_input.write_as(EncoderDtype::Float32), case);
        }

        let narrow = Pinned {
            width: 70,
            height: 100,
            seed: 31,
            digest: "74409fd7d651d3fa92e934aea2555e6b7450880157db3013701913880b34c2c4",
            witnesses: &[
                (0, -0.9309554, -0.9309554),
                (1, -1.2667192, -1.2667192),
                (351_208, 0.5891146, 0.5891146),
                (677_182, 0.7096704, 0.7096704),
            ],
        };
        let mut config = reference_config();
        config.crop_size = Some(
            [("height".to_string(), 336), ("width".to_string(), 224)]
                .into_iter()
                .collect(),
        );
        let processor = LlavaNextProcessor::new().with_preprocessor_config(&config);
        let image = lcg_rgb_image(narrow.width, narrow.height, narrow.seed);
        let result = processor.preprocess(&[&image]).unwrap();
        assert_eq!(result.encoder_input.shape(), &[1, 3, 3, 336, 224]);
        assert_pinned(
            &result.encoder_input.write_as(EncoderDtype::Float32),
            &narrow,
        );
    }

    #[test]
    fn a_crop_wider_than_a_sample_is_filled_as_the_reference() {
        let filled = Pinned {
            width: 70,
            height: 100,
            seed: 31,
            digest: "04aa1320be4f31082ac6692517ce19a9faf418d231c01049f810d8df87c7659a",
            witnesses: &[],
        };
        let processor = anyres_with_crop(336, 449);
        let image = lcg_rgb_image(filled.width, filled.height, filled.seed);
        let result = processor.preprocess(&[&image]).unwrap();
        assert_eq!(result.encoder_input.shape(), &[1, 3, 3, 336, 449]);
        let bytes = result.encoder_input.write_as(EncoderDtype::Float32);
        for (index, reference) in [
            (0, -1.7922626_f32),
            (648_804, -1.752097),
            (703_895, 0.5891146),
            (1_357_469, 0.7096704),
        ] {
            let value = f32_at(&bytes, index);
            assert!(
                value.to_bits() == reference.to_bits(),
                "element {index}: {value} (the reference {reference})"
            );
        }
        assert_pinned(&bytes, &filled);
    }

    #[test]
    fn a_sample_is_cut_on_one_side_and_filled_on_the_other_as_the_reference() {
        let image = DynamicImage::ImageRgb8(RgbImage::from_raw(3, 2, (1..=18).collect()).unwrap());

        let tall = crop_or_fill(Cow::Borrowed(&image), 1, 5);
        assert_eq!(tall.dimensions(), (1, 5));
        assert_eq!(
            tall.to_rgb8().into_raw(),
            [0, 0, 0, 4, 5, 6, 13, 14, 15, 0, 0, 0, 0, 0, 0]
        );

        let wide = crop_or_fill(Cow::Borrowed(&image), 6, 1);
        assert_eq!(wide.dimensions(), (6, 1));
        assert_eq!(
            wide.to_rgb8().into_raw(),
            [0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 0, 0, 0, 0, 0]
        );
    }

    /// Compares `processor.preprocess_wire(batch, dtype)` against
    /// `processor.preprocess(batch)` written in `dtype`: both paths must
    /// succeed and match in shape, token counts, item sizes, and every byte.
    fn assert_llava_wire_matches_float_tensor(
        processor: &LlavaProcessor,
        batch: &[&DynamicImage],
        case: &str,
    ) {
        let two_pass = processor
            .preprocess(batch)
            .unwrap_or_else(|err| panic!("{case}: float path must succeed, got {err}"));
        assert!(
            matches!(two_pass.encoder_input, EncoderInput::F32(_)),
            "{case}: float path returns F32"
        );
        for dtype in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float16,
            EncoderDtype::Float32,
        ] {
            let one_pass = processor
                .preprocess_wire(batch, dtype)
                .expect("float wire dtype is written in one pass")
                .unwrap_or_else(|err| panic!("{case} {dtype}: wire path must succeed, got {err}"));
            assert!(
                matches!(
                    &one_pass.encoder_input,
                    EncoderInput::Wire { dtype: own, .. } if *own == dtype
                ),
                "{case} {dtype}: wire dtype"
            );
            assert_eq!(
                one_pass.encoder_input.shape(),
                two_pass.encoder_input.shape(),
                "{case} {dtype}: shape"
            );
            assert_eq!(
                one_pass.feature_token_counts, two_pass.feature_token_counts,
                "{case} {dtype}: tokens"
            );
            assert_eq!(
                one_pass.item_sizes, two_pass.item_sizes,
                "{case} {dtype}: sizes"
            );
            let expected = two_pass.encoder_input.write_as(dtype);
            let actual = one_pass.encoder_input.into_bytes_as(dtype).unwrap();
            assert!(actual == expected, "{case} {dtype}: bytes differ");
        }
        assert!(
            processor
                .preprocess_wire(batch, EncoderDtype::Uint8)
                .is_none(),
            "{case}: uint8 returns None"
        );
    }

    fn assert_llava_wire_refusal_matches_float_tensor(
        processor: &LlavaProcessor,
        batch: &[&DynamicImage],
        case: &str,
    ) {
        let expected = processor
            .preprocess(batch)
            .expect_err(&format!("{case}: float path must refuse batch"));
        for dtype in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float16,
            EncoderDtype::Float32,
        ] {
            let actual = processor
                .preprocess_wire(batch, dtype)
                .expect("float wire dtype is written in one pass")
                .expect_err(&format!("{case} {dtype}: wire path must refuse batch"));
            assert_eq!(
                std::mem::discriminant(&actual),
                std::mem::discriminant(&expected),
                "{case} {dtype}: error variant {actual:?} vs {expected:?}"
            );
            assert_eq!(actual.to_string(), expected.to_string(), "{case} {dtype}");
        }
        assert!(
            processor
                .preprocess_wire(batch, EncoderDtype::Uint8)
                .is_none(),
            "{case}: uint8 returns None"
        );
    }

    #[test]
    fn llava_one_pass_wire_matches_float_tensor_across_dtypes_modes_and_sizes() {
        let square = LlavaProcessor::new();
        let pad = LlavaProcessor::new_with_pad();

        let big_cfg = PreProcessorConfig {
            do_resize: Some(false),
            do_center_crop: Some(false),
            ..Default::default()
        };
        let passthrough = LlavaProcessor::new().with_preprocessor_config(&big_cfg);

        let big = lcg_rgb_image(512, 512, 1);
        let smaller = lcg_rgb_image(448, 448, 2);
        let bf16_wire = |image: &DynamicImage| {
            passthrough
                .preprocess_wire(&[image], EncoderDtype::BFloat16)
                .unwrap()
                .unwrap()
                .encoder_input
                .into_bytes_as(EncoderDtype::BFloat16)
                .unwrap()
        };
        static REUSE_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        buffer_pool::with_pool(&REUSE_POOL, || {
            let larger = bf16_wire(&big);
            let recycled_ptr = larger.as_ptr();
            let recycled_cap = larger.capacity();
            buffer_pool::recycle(larger);
            assert_eq!(
                REUSE_POOL.held(),
                recycled_cap,
                "pool holds the recycled 512x512 wire"
            );
            let reused = bf16_wire(&smaller);
            assert_eq!(
                REUSE_POOL.held(),
                0,
                "smaller 448x448 wire took the pooled buffer"
            );
            assert_eq!(
                reused.as_ptr(),
                recycled_ptr,
                "smaller 448x448 wire reused the recycled allocation"
            );
            let expected = passthrough
                .preprocess(&[&smaller])
                .unwrap()
                .encoder_input
                .into_bytes_as(EncoderDtype::BFloat16)
                .unwrap();
            assert!(reused == expected, "reused 448x448 wire bytes");
        });

        let valid_sizes = [
            (1, 1),
            (7, 5),
            (16, 16),
            (255, 257),
            (335, 336),
            (336, 335),
            (336, 336),
            (337, 336),
            (336, 337),
            (640, 480),
            (480, 640),
            (4000, 15),
        ];
        for (i, &(w, h)) in valid_sizes.iter().enumerate() {
            let img = lcg_rgb_image(w, h, 10 + i as u32);
            assert_llava_wire_matches_float_tensor(&square, &[&img], &format!("square {w}x{h}"));
            assert_llava_wire_matches_float_tensor(&pad, &[&img], &format!("pad {w}x{h}"));
        }
        for (i, &(w, h)) in [(4000, 1), (1, 4000)].iter().enumerate() {
            let img = lcg_rgb_image(w, h, 30 + i as u32);
            assert_llava_wire_refusal_matches_float_tensor(
                &square,
                &[&img],
                &format!("square {w}x{h}"),
            );
            assert_llava_wire_matches_float_tensor(&pad, &[&img], &format!("pad {w}x{h}"));
        }

        let a = lcg_rgb_image(336, 336, 50);
        let b = lcg_rgb_image(640, 480, 51);
        let c = lcg_rgb_image(15, 29, 52);
        assert_llava_wire_matches_float_tensor(&square, &[&a, &b, &c], "square batch 3");
        assert_llava_wire_matches_float_tensor(&pad, &[&a, &b, &c], "pad batch 3");

        let has_formula = square.transforms.patch_formula.is_some();
        assert_eq!(
            square.uses_patch_formula(336, 336, EncoderDtype::BFloat16),
            has_formula
        );
        assert!(!square.uses_patch_formula(336, 336, EncoderDtype::Float16));
        assert!(!square.uses_patch_formula(336, 336, EncoderDtype::Float32));
        assert_eq!(
            passthrough.uses_patch_formula(16, 16, EncoderDtype::BFloat16),
            has_formula
        );
        let one_step = lcg_rgb_image(16, 16, 53);
        assert_llava_wire_matches_float_tensor(&passthrough, &[&one_step], "passthrough 16x16");
        for (w, h) in [(1, 1), (8, 8), (15, 15), (17, 17), (330, 330), (336, 448)] {
            assert!(!passthrough.uses_patch_formula(w, h, EncoderDtype::BFloat16));
            let img = lcg_rgb_image(w, h, w + h);
            assert_llava_wire_matches_float_tensor(
                &passthrough,
                &[&img],
                &format!("passthrough {w}x{h}"),
            );
        }
        let px8_a = lcg_rgb_image(8, 8, 54);
        let px8_b = lcg_rgb_image(8, 8, 55);
        assert_llava_wire_matches_float_tensor(
            &passthrough,
            &[&px8_a, &px8_b],
            "passthrough 8x8 batch 2 (128 px)",
        );
        let one_step_b = lcg_rgb_image(16, 16, 56);
        assert_llava_wire_matches_float_tensor(
            &passthrough,
            &[&one_step, &one_step_b],
            "passthrough 16x16 batch 2 (512 px)",
        );
        let zero = DynamicImage::ImageRgb8(RgbImage::new(0, 16));
        assert_llava_wire_matches_float_tensor(&passthrough, &[&zero], "zero width");
    }

    #[test]
    fn llava_one_pass_wire_writes_every_byte_value_in_every_channel_and_custom_norm() {
        let ramp_image = |w: u32, h: u32| {
            let mut raw = vec![0_u8; (w * h * 3) as usize];
            for (i, px) in raw.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let v = (i % 256) as u8;
                *px = [v, v.wrapping_add(85), v.wrapping_add(170)];
            }
            DynamicImage::ImageRgb8(RgbImage::from_raw(w, h, raw).unwrap())
        };
        let square_ramp = ramp_image(336, 336);
        let direct_ramp = ramp_image(15, 18);
        let table_ramp = ramp_image(17, 18);

        let configs = [
            (
                "clip_passthrough",
                PreProcessorConfig {
                    do_resize: Some(false),
                    do_center_crop: Some(false),
                    ..Default::default()
                },
            ),
            (
                "half_norm",
                PreProcessorConfig {
                    do_resize: Some(false),
                    do_center_crop: Some(false),
                    image_mean: Some(vec![0.5, 0.5, 0.5]),
                    image_std: Some(vec![0.5, 0.5, 0.5]),
                    ..Default::default()
                },
            ),
            (
                "distinct_norm",
                PreProcessorConfig {
                    do_resize: Some(false),
                    do_center_crop: Some(false),
                    image_mean: Some(vec![0.1, 0.2, 0.3]),
                    image_std: Some(vec![0.4, 0.5, 0.6]),
                    ..Default::default()
                },
            ),
            (
                "no_normalize",
                PreProcessorConfig {
                    do_resize: Some(false),
                    do_center_crop: Some(false),
                    do_normalize: Some(false),
                    ..Default::default()
                },
            ),
            (
                "no_rescale",
                PreProcessorConfig {
                    do_resize: Some(false),
                    do_center_crop: Some(false),
                    do_rescale: Some(false),
                    ..Default::default()
                },
            ),
        ];

        let clip_proc = LlavaProcessor::new().with_preprocessor_config(&configs[0].1);
        let clip_bf16 = clip_proc
            .preprocess_wire(&[&square_ramp], EncoderDtype::BFloat16)
            .unwrap()
            .unwrap()
            .encoder_input
            .into_bytes_as(EncoderDtype::BFloat16)
            .unwrap();

        for (label, cfg) in &configs {
            let proc = LlavaProcessor::new().with_preprocessor_config(cfg);
            assert_llava_wire_matches_float_tensor(&proc, &[&square_ramp], &format!("{label} 336"));
            assert_llava_wire_matches_float_tensor(
                &proc,
                &[&direct_ramp],
                &format!("{label} 15x18"),
            );
            assert_llava_wire_matches_float_tensor(
                &proc,
                &[&table_ramp],
                &format!("{label} 17x18"),
            );
            if *label != "clip_passthrough" {
                let other_bf16 = proc
                    .preprocess_wire(&[&square_ramp], EncoderDtype::BFloat16)
                    .unwrap()
                    .unwrap()
                    .encoder_input
                    .into_bytes_as(EncoderDtype::BFloat16)
                    .unwrap();
                assert_ne!(other_bf16, clip_bf16, "{label}: distinct from CLIP");
            }
        }

        let mut no_formula = clip_proc;
        no_formula.transforms.patch_formula = None;
        assert!(!no_formula.uses_patch_formula(336, 336, EncoderDtype::BFloat16));
        assert_llava_wire_matches_float_tensor(&no_formula, &[&square_ramp], "no_formula 336");
    }

    #[test]
    fn llava_one_pass_wire_matches_float_path_across_formats_and_alpha() {
        let (w, h) = (64_u32, 48_u32);
        let n = (w * h) as usize;
        let b8 = lcg_bytes(n * 4, 71);
        let b16: Vec<u16> = lcg_bytes(n * 8, 72)
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&pair| u16::from_le_bytes(pair))
            .collect();
        let bf32: Vec<f32> = lcg_bytes(n * 4, 73)
            .iter()
            .map(|&v| f32::from(v) / 255.0)
            .collect();
        let mut rgba = b8[..n * 4].to_vec();
        for (i, px) in rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            px[3] = match i % 5 {
                0 => 0,
                1 => 1,
                2 => 128,
                3 => 254,
                _ => 255,
            };
        }
        let images: Vec<(&str, DynamicImage)> = vec![
            (
                "rgb8",
                DynamicImage::ImageRgb8(RgbImage::from_raw(w, h, b8[..n * 3].to_vec()).unwrap()),
            ),
            (
                "rgba8",
                DynamicImage::ImageRgba8(image::RgbaImage::from_raw(w, h, rgba).unwrap()),
            ),
            (
                "luma8",
                DynamicImage::ImageLuma8(GrayImage::from_raw(w, h, b8[..n].to_vec()).unwrap()),
            ),
            (
                "luma_a8",
                DynamicImage::ImageLumaA8(
                    image::GrayAlphaImage::from_raw(w, h, b8[..n * 2].to_vec()).unwrap(),
                ),
            ),
            (
                "rgb16",
                DynamicImage::ImageRgb16(
                    image::ImageBuffer::from_raw(w, h, b16[..n * 3].to_vec()).unwrap(),
                ),
            ),
            (
                "rgba16",
                DynamicImage::ImageRgba16(
                    image::ImageBuffer::from_raw(w, h, b16[..n * 4].to_vec()).unwrap(),
                ),
            ),
            (
                "luma16",
                DynamicImage::ImageLuma16(
                    image::ImageBuffer::from_raw(w, h, b16[..n].to_vec()).unwrap(),
                ),
            ),
            (
                "luma_a16",
                DynamicImage::ImageLumaA16(
                    image::ImageBuffer::from_raw(w, h, b16[..n * 2].to_vec()).unwrap(),
                ),
            ),
            (
                "rgb32f",
                DynamicImage::ImageRgb32F(
                    image::ImageBuffer::from_raw(w, h, bf32[..n * 3].to_vec()).unwrap(),
                ),
            ),
            (
                "rgba32f",
                DynamicImage::ImageRgba32F(
                    image::ImageBuffer::from_raw(w, h, bf32[..n * 4].to_vec()).unwrap(),
                ),
            ),
        ];
        let square = LlavaProcessor::new();
        let pad = LlavaProcessor::new_with_pad();
        for (label, img) in &images {
            assert_llava_wire_matches_float_tensor(&square, &[img], &format!("square {label}"));
            assert_llava_wire_matches_float_tensor(&pad, &[img], &format!("pad {label}"));
        }
    }

    #[test]
    fn llava_one_pass_wire_refuses_empty_mismatched_overflow_and_decoder_limit() {
        let processor = LlavaProcessor::new();
        for dtype in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float16,
            EncoderDtype::Float32,
        ] {
            assert!(matches!(
                processor.preprocess_wire(&[], dtype),
                Some(Err(TransformError::EmptyBatch))
            ));
        }
        assert!(processor
            .preprocess_wire(&[], EncoderDtype::Uint8)
            .is_none());

        let cfg = PreProcessorConfig {
            do_resize: Some(false),
            do_center_crop: Some(false),
            ..Default::default()
        };
        let passthrough = LlavaProcessor::new().with_preprocessor_config(&cfg);
        for (first, second) in [
            (lcg_rgb_image(336, 336, 80), lcg_rgb_image(320, 320, 81)),
            (lcg_rgb_image(15, 15, 82), lcg_rgb_image(17, 17, 83)),
        ] {
            let expected = passthrough.preprocess(&[&first, &second]).unwrap_err();
            for dtype in [
                EncoderDtype::BFloat16,
                EncoderDtype::Float16,
                EncoderDtype::Float32,
            ] {
                let actual = passthrough
                    .preprocess_wire(&[&first, &second], dtype)
                    .unwrap()
                    .unwrap_err();
                assert_eq!(
                    std::mem::discriminant(&actual),
                    std::mem::discriminant(&expected),
                    "{dtype}: error variant {actual:?} vs {expected:?}"
                );
                assert_eq!(actual.to_string(), expected.to_string(), "{dtype}");
            }
        }

        static MISMATCH_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        let big = lcg_rgb_image(512, 512, 85);
        let smaller = lcg_rgb_image(448, 448, 86);
        let huge_a = DynamicImage::ImageRgb8(RgbImage::new(2048, 2048));
        let small_b = lcg_rgb_image(336, 336, 87);
        let same_width = lcg_rgb_image(512, 448, 88);
        let same_height = lcg_rgb_image(448, 512, 89);
        buffer_pool::with_pool(&MISMATCH_POOL, || {
            let primed_2m = buffer_pool::take(2 * 3 * 336 * 336 * 2);
            let primed_4m = buffer_pool::take(2 * 3 * 512 * 512 * 2);
            let primed_cap = primed_2m.capacity() + primed_4m.capacity();
            buffer_pool::recycle(primed_2m);
            buffer_pool::recycle(primed_4m);
            assert_eq!(MISMATCH_POOL.held(), primed_cap);
            let check_refused_matches_expected =
                |proc: &LlavaProcessor,
                 batch: &[&DynamicImage],
                 expected: &TransformError,
                 case: &str| {
                    for dtype in [
                        EncoderDtype::BFloat16,
                        EncoderDtype::Float16,
                        EncoderDtype::Float32,
                    ] {
                        let actual = proc
                            .preprocess_wire(batch, dtype)
                            .expect("float wire dtype is handled")
                            .expect_err("wire path refuses batch");
                        assert_eq!(
                            std::mem::discriminant(&actual),
                            std::mem::discriminant(expected),
                            "{case} ({dtype}): error variant {actual:?} vs {expected:?}"
                        );
                        assert_eq!(actual.to_string(), expected.to_string(), "{case} ({dtype})");
                        assert_eq!(
                            MISMATCH_POOL.held(),
                            primed_cap,
                            "{case} ({dtype}) took nothing from the pool"
                        );
                    }
                };
            let check_refused_untouched =
                |proc: &LlavaProcessor, batch: &[&DynamicImage], case: &str| {
                    let expected = proc
                        .preprocess(batch)
                        .expect_err("float path refuses mismatched or over-limit batch");
                    check_refused_matches_expected(proc, batch, &expected, case);
                };
            check_refused_untouched(
                &passthrough,
                &[&big, &smaller],
                "mismatched 512x512 + 448x448",
            );
            check_refused_untouched(
                &passthrough,
                &[&huge_a, &small_b],
                "mismatched 2048x2048 + 336x336",
            );
            for (second, case) in [
                (&same_width, "mismatched 512x512 + 512x448"),
                (&same_height, "mismatched 512x512 + 448x512"),
            ] {
                check_refused_untouched(&passthrough, &[&big, second], case);
            }
            let over_passthrough = DynamicImage::ImageLuma8(GrayImage::new(6700, 6700));
            check_refused_untouched(
                &passthrough,
                &[&small_b, &over_passthrough],
                "passthrough [336x336, 6700x6700] limit before mismatch",
            );

            let pad_no_resize = LlavaProcessor::new_with_pad().with_preprocessor_config(&cfg);
            let under_limit_strip = DynamicImage::ImageRgb8(RgbImage::new(1, 6688));
            let expected_6688 = TransformError::InvalidShape {
                expected: "[3, 336, 336]".to_string(),
                actual: vec![3, 6688, 6688],
            };
            check_refused_matches_expected(
                &pad_no_resize,
                &[&small_b, &under_limit_strip],
                &expected_6688,
                "pad mismatched 1x6688 strip under limit returns InvalidShape",
            );
            let small_strip = DynamicImage::ImageRgb8(RgbImage::new(1, 1000));
            let over_a = DynamicImage::ImageRgb8(RgbImage::new(1, 6700));
            let over_b = DynamicImage::ImageRgb8(RgbImage::new(1, 6800));
            for (batch, case) in [
                (
                    vec![&small_b, &small_strip],
                    "pad mismatched 1x1000 strip matches float InvalidShape",
                ),
                (
                    vec![&over_a, &smaller],
                    "first image refused before mismatch",
                ),
                (vec![&small_b, &over_a], "mismatched image itself refused"),
                (
                    vec![&small_b, &smaller, &over_a],
                    "later image refused after mismatch",
                ),
                (
                    vec![&small_b, &over_a, &over_b],
                    "two later images refused: first wins",
                ),
            ] {
                check_refused_untouched(&pad_no_resize, &batch, case);
            }
        });

        let thin = DynamicImage::new_rgb8(1, 1_586);
        assert_llava_wire_refusal_matches_float_tensor(
            &processor,
            &[&small_b, &thin],
            "later image refused after wire reserved (default square: formula bf16, table f16, direct f32)",
        );
        let rect_crop_cfg = PreProcessorConfig {
            crop_size: Some(std::collections::HashMap::from([
                ("height".to_string(), 320),
                ("width".to_string(), 336),
            ])),
            ..Default::default()
        };
        let rect_crop = LlavaProcessor::new().with_preprocessor_config(&rect_crop_cfg);
        assert_llava_wire_refusal_matches_float_tensor(
            &rect_crop,
            &[&small_b, &thin],
            "later image refused after wire reserved (rectangular crop: plane-formula/table bf16, table f16, direct f32)",
        );
        static MATCH_REFUSAL_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        buffer_pool::with_pool(&MATCH_REFUSAL_POOL, || {
            let b_bf16 = buffer_pool::take(2 * 3 * 336 * 336 * 2);
            let b_f16 = buffer_pool::take(2 * 3 * 336 * 336 * 2);
            let b_f32 = buffer_pool::take(2 * 3 * 336 * 336 * 4);
            let (cap_bf16, cap_f16, cap_f32) =
                (b_bf16.capacity(), b_f16.capacity(), b_f32.capacity());
            buffer_pool::recycle(b_bf16);
            buffer_pool::recycle(b_f16);
            buffer_pool::recycle(b_f32);
            let mut remaining = cap_bf16 + cap_f16 + cap_f32;
            assert_eq!(MATCH_REFUSAL_POOL.held(), remaining);
            for (dtype, cap) in [
                (EncoderDtype::BFloat16, cap_bf16),
                (EncoderDtype::Float16, cap_f16),
                (EncoderDtype::Float32, cap_f32),
            ] {
                assert!(processor
                    .preprocess_wire(&[&small_b, &thin], dtype)
                    .unwrap()
                    .is_err());
                remaining -= cap;
                assert_eq!(
                    MATCH_REFUSAL_POOL.held(),
                    remaining,
                    "{dtype}: wire taken on matching sizes is not recycled on trailing refusal"
                );
            }
        });

        assert!(matches!(
            batch_len(&[usize::MAX, 3, 336, 336], 2, "LLaVA image output"),
            Err(TransformError::ReserveRefused(_))
        ));

        let mut huge_target = LlavaProcessor::new();
        huge_target.image_size = 50_000;
        let tiny = lcg_rgb_image(16, 16, 84);
        let float_err = huge_target.preprocess(&[&tiny]).unwrap_err();
        for dtype in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float16,
            EncoderDtype::Float32,
        ] {
            let wire_err = huge_target
                .preprocess_wire(&[&tiny], dtype)
                .unwrap()
                .unwrap_err();
            assert_eq!(
                std::mem::discriminant(&wire_err),
                std::mem::discriminant(&float_err),
                "{dtype}: error variant {wire_err:?} vs {float_err:?}"
            );
            assert_eq!(wire_err.to_string(), float_err.to_string(), "{dtype}");
        }
    }

    #[test]
    fn write_wire_images_roads_agree_with_stack_batch_invalid_shape_text() {
        let cfg = PreProcessorConfig {
            do_resize: Some(false),
            do_center_crop: Some(false),
            ..Default::default()
        };
        let passthrough = LlavaProcessor::new().with_preprocessor_config(&cfg);

        if let Some(formula) = &passthrough.transforms.patch_formula {
            let a = lcg_rgb_image(16, 16, 91);
            let b = lcg_rgb_image(15, 14, 92);
            let expected = passthrough.preprocess(&[&a, &b]).unwrap_err();
            let first = passthrough.prepared_image(&a).unwrap();
            let image_bytes = 3 * 16 * 16 * 2;
            let mut wire = vec![0u8; 2 * image_bytes];
            let actual = passthrough
                .write_wire_images_by_formula(&[&a, &b], first, 16, &mut wire, image_bytes, formula)
                .unwrap_err();
            assert_eq!(
                std::mem::discriminant(&actual),
                std::mem::discriminant(&expected)
            );
            assert_eq!(actual.to_string(), expected.to_string(), "formula road");
        }

        let a8 = lcg_rgb_image(8, 6, 93);
        let b7 = lcg_rgb_image(7, 5, 94);
        let expected_direct = passthrough.preprocess(&[&a8, &b7]).unwrap_err();
        for dtype in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float16,
            EncoderDtype::Float32,
        ] {
            let first = passthrough.prepared_image(&a8).unwrap();
            let image_bytes = 3 * 8 * 6 * dtype.element_size();
            let mut wire = vec![0u8; 2 * image_bytes];
            let actual = passthrough
                .write_wire_images_direct(&[&a8, &b7], first, (8, 6), &mut wire, image_bytes, dtype)
                .unwrap_err();
            assert_eq!(
                std::mem::discriminant(&actual),
                std::mem::discriminant(&expected_direct),
                "direct road ({dtype})"
            );
            assert_eq!(
                actual.to_string(),
                expected_direct.to_string(),
                "direct road ({dtype})"
            );
        }

        let a17 = lcg_rgb_image(17, 19, 95);
        let b15 = lcg_rgb_image(15, 13, 96);
        let expected_table = passthrough.preprocess(&[&a17, &b15]).unwrap_err();
        for dtype in [EncoderDtype::BFloat16, EncoderDtype::Float16] {
            let first = passthrough.prepared_image(&a17).unwrap();
            let image_bytes = 3 * 17 * 19 * dtype.element_size();
            let mut wire = vec![0u8; 2 * image_bytes];
            let actual = passthrough
                .write_wire_images_by_table(
                    &[&a17, &b15],
                    first,
                    (17, 19),
                    &mut wire,
                    image_bytes,
                    dtype,
                )
                .unwrap_err();
            assert_eq!(
                std::mem::discriminant(&actual),
                std::mem::discriminant(&expected_table),
                "table/plane-formula road ({dtype})"
            );
            assert_eq!(
                actual.to_string(),
                expected_table.to_string(),
                "table/plane-formula road ({dtype})"
            );
        }
    }

    #[test]
    fn one_shared_llava_processor_writes_wires_across_eight_threads() {
        use std::sync::Arc;

        let processor = Arc::new(LlavaProcessor::new());
        let specs: [(u32, u32, EncoderDtype); 8] = [
            (336, 336, EncoderDtype::BFloat16),
            (640, 480, EncoderDtype::BFloat16),
            (256, 256, EncoderDtype::BFloat16),
            (480, 640, EncoderDtype::Float16),
            (336, 336, EncoderDtype::Float16),
            (1024, 768, EncoderDtype::Float32),
            (16, 16, EncoderDtype::Float32),
            (255, 257, EncoderDtype::BFloat16),
        ];
        let images: Vec<_> = specs
            .iter()
            .enumerate()
            .map(|(i, &(w, h, _))| lcg_rgb_image(w, h, 200 + i as u32))
            .collect();
        let expected: Vec<Vec<u8>> = images
            .iter()
            .zip(&specs)
            .map(|(img, &(_, _, dtype))| {
                processor
                    .preprocess(&[img])
                    .unwrap()
                    .encoder_input
                    .write_as(dtype)
            })
            .collect();

        std::thread::scope(|scope| {
            let handles: Vec<_> = images
                .iter()
                .zip(&specs)
                .zip(&expected)
                .enumerate()
                .map(|(i, ((img, &(_, _, dtype)), expected))| {
                    let shared = Arc::clone(&processor);
                    let cloned = (*processor).clone();
                    scope.spawn(move || {
                        let proc_ref: &LlavaProcessor = if i % 2 == 0 { &shared } else { &cloned };
                        for _ in 0..3 {
                            let actual = proc_ref
                                .preprocess_wire(&[img], dtype)
                                .unwrap()
                                .unwrap()
                                .encoder_input
                                .into_bytes_as(dtype)
                                .unwrap();
                            assert!(actual == *expected, "thread {i} {dtype}");
                        }
                    })
                })
                .collect();
            for h in handles {
                h.join().expect("worker thread");
            }
        });
    }

    #[test]
    fn llava_wire_roads_pin_formula_planes_direct_and_u16_table() {
        let cfg = PreProcessorConfig {
            do_resize: Some(false),
            do_center_crop: Some(false),
            ..Default::default()
        };
        let passthrough = LlavaProcessor::new().with_preprocessor_config(&cfg);
        let has_formula = passthrough.transforms.patch_formula.is_some();

        let run = |proc: &LlavaProcessor, imgs: &[&DynamicImage], dtype: EncoderDtype| {
            let _ = take_wire_road_counts();
            let actual = proc
                .preprocess_wire(imgs, dtype)
                .expect("float wire")
                .expect("wire ok")
                .encoder_input
                .into_bytes_as(dtype)
                .unwrap();
            let counts = take_wire_road_counts();
            let expected = proc
                .preprocess(imgs)
                .unwrap()
                .encoder_input
                .into_bytes_as(dtype)
                .unwrap();
            assert!(actual == expected, "bytes differ for {dtype}");
            counts
        };

        if has_formula {
            for side in [16u32, 336] {
                let img = lcg_rgb_image(side, side, side);
                let c = run(&passthrough, &[&img], EncoderDtype::BFloat16);
                assert_eq!(c.formula_patches, 1, "{side}x{side} bf16: {c:?}");
                assert_eq!(c.formula_planes, 0, "{side}x{side} bf16: {c:?}");
                assert_eq!(c.u16_table, 0, "{side}x{side} bf16: {c:?}");
            }
            for (w, h) in [
                (8u32, 8u32),
                (64, 1),
                (65, 1),
                (256, 1),
                (17, 17),
                (33, 33),
                (337, 337),
                (320, 336),
                (1000, 10),
                (10, 1000),
            ] {
                let img = lcg_rgb_image(w, h, w * 31 + h);
                let c = run(&passthrough, &[&img], EncoderDtype::BFloat16);
                assert_eq!(c.formula_planes, 1, "{w}x{h} bf16: {c:?}");
                assert_eq!(c.formula_patches, 0, "{w}x{h} bf16: {c:?}");
                assert_eq!(c.direct, 0, "{w}x{h} bf16: {c:?}");
                assert_eq!(c.u16_table, 0, "{w}x{h} bf16: {c:?}");
            }
            let img17_a = lcg_rgb_image(17, 17, 77);
            let img17_b = lcg_rgb_image(17, 17, 78);
            let img17_c = lcg_rgb_image(17, 17, 79);
            let batch2 = run(&passthrough, &[&img17_a, &img17_b], EncoderDtype::BFloat16);
            assert_eq!(batch2.formula_planes, 2, "17x17 b2 bf16: {batch2:?}");
            assert_eq!(batch2.u16_table, 0, "17x17 b2 bf16: {batch2:?}");
            let batch3 = run(
                &passthrough,
                &[&img17_a, &img17_b, &img17_c],
                EncoderDtype::BFloat16,
            );
            assert_eq!(batch3.formula_planes, 3, "17x17 b3 bf16: {batch3:?}");
            assert_eq!(batch3.u16_table, 0, "17x17 b3 bf16: {batch3:?}");
        }

        let has_f16 = host_f16_formula_runs();
        let has_f32 = host_f32_formula_runs();
        assert_eq!(
            passthrough.transforms.f16_formula().is_some(),
            has_f16,
            "default CLIP norm must match host f16 capability"
        );
        assert_eq!(
            passthrough.transforms.f32_writer().is_some(),
            has_f32,
            "default CLIP norm must match host f32 capability"
        );

        for (w, h) in [(1u32, 1u32), (3, 5)] {
            let img = lcg_rgb_image(w, h, w * 13 + h);
            for dtype in [
                EncoderDtype::BFloat16,
                EncoderDtype::Float16,
                EncoderDtype::Float32,
            ] {
                let c = run(&passthrough, &[&img], dtype);
                assert_eq!(c.direct, 1, "{w}x{h} {dtype}: {c:?}");
                assert_eq!(c.u16_table, 0, "{w}x{h} {dtype}: {c:?}");
                assert_eq!(c.f16_planes, 0, "{w}x{h} {dtype}: {c:?}");
                assert_eq!(c.f32_planes, 0, "{w}x{h} {dtype}: {c:?}");
            }
        }

        for (w, h) in [
            (16u32, 1u32),
            (65, 1),
            (256, 1),
            (257, 1),
            (17, 17),
            (296, 1),
        ] {
            let img = lcg_rgb_image(w, h, w * 17 + h);
            let c = run(&passthrough, &[&img], EncoderDtype::Float16);
            if has_f16 {
                assert_eq!(c.f16_planes, 1, "{w}x{h} f16: {c:?}");
                assert_eq!(c.direct, 0, "{w}x{h} f16: {c:?}");
            } else {
                assert_eq!(c.direct, 1, "{w}x{h} f16: {c:?}");
                assert_eq!(c.f16_planes, 0, "{w}x{h} f16: {c:?}");
            }
            assert_eq!(c.u16_table, 0, "{w}x{h} f16: {c:?}");
        }
        for (w, h) in [
            (297u32, 1u32),
            (298, 1),
            (299, 1),
            (320, 1),
            (512, 1),
            (513, 1),
            (336, 336),
            (337, 337),
        ] {
            let img = lcg_rgb_image(w, h, w * 19 + h);
            let c = run(&passthrough, &[&img], EncoderDtype::Float16);
            if has_f16 {
                assert_eq!(c.f16_planes, 1, "{w}x{h} f16: {c:?}");
                assert_eq!(c.u16_table, 0, "{w}x{h} f16: {c:?}");
            } else {
                assert_eq!(c.u16_table, 1, "{w}x{h} f16: {c:?}");
                assert_eq!(c.f16_planes, 0, "{w}x{h} f16: {c:?}");
            }
            assert_eq!(c.direct, 0, "{w}x{h} f16: {c:?}");
        }
        for (w, h) in [(16u32, 1u32), (64, 1), (8, 8), (127, 1)] {
            let img = lcg_rgb_image(w, h, w * 23 + h);
            let c = run(&passthrough, &[&img], EncoderDtype::Float32);
            assert_eq!(c.direct, 1, "{w}x{h} f32 below floor: {c:?}");
            assert_eq!(c.f32_planes, 0, "{w}x{h} f32 below floor: {c:?}");
            assert_eq!(c.u16_table, 0, "{w}x{h} f32 below floor: {c:?}");
        }
        for (w, h) in [(128u32, 1u32), (17, 17), (513, 1), (336, 336), (337, 337)] {
            let img = lcg_rgb_image(w, h, w * 23 + h);
            let c = run(&passthrough, &[&img], EncoderDtype::Float32);
            if has_f32 {
                assert_eq!(c.f32_planes, 1, "{w}x{h} f32: {c:?}");
                assert_eq!(c.direct, 0, "{w}x{h} f32: {c:?}");
            } else {
                assert_eq!(c.direct, 1, "{w}x{h} f32: {c:?}");
                assert_eq!(c.f32_planes, 0, "{w}x{h} f32: {c:?}");
            }
            assert_eq!(c.u16_table, 0, "{w}x{h} f32: {c:?}");
        }

        let mut no_formula = passthrough.clone();
        no_formula.transforms.patch_formula = None;
        let _ = no_formula.transforms.float_wires.f32.set(None);
        let img337 = lcg_rgb_image(337, 337, 99);
        let c = run(&no_formula, &[&img337], EncoderDtype::BFloat16);
        assert_eq!(c.u16_table, 1, "no-formula 337x337 bf16: {c:?}");
        assert_eq!(c.formula_planes, 0, "no-formula 337x337 bf16: {c:?}");
        let c32 = run(&no_formula, &[&img337], EncoderDtype::Float32);
        assert_eq!(c32.direct, 1, "no-formula 337x337 f32: {c32:?}");
        assert_eq!(c32.f32_planes, 0, "no-formula 337x337 f32: {c32:?}");
    }

    /// Pins lazy once-per-processor `F16Formula`/`f32` settlement, non-reproducing
    /// table fallback, and striped roads on LLaVA and LLaVA-NeXT.
    #[test]
    fn f16_and_f32_striped_planes_pin_verdict_fallback_and_anyres_crops() {
        let _ = take_wire_road_counts();
        let next = LlavaNextProcessor::new();
        let init = take_wire_road_counts();
        assert_eq!(init.f16_verdicts, 0, "no eager f16 verdict at construction");
        assert_eq!(init.f32_inits, 0, "no eager f32 writer at construction");

        let img_wide = lcg_rgb_image(1080, 720, 41);
        let img_tall = lcg_rgb_image(336, 1008, 42);
        let batch = [&img_wide, &img_tall];
        for dtype in [EncoderDtype::Float16, EncoderDtype::Float32] {
            let expected = next
                .preprocess(&batch)
                .unwrap()
                .encoder_input
                .into_bytes_as(dtype)
                .unwrap();
            let _ = take_wire_road_counts();
            let actual = next
                .preprocess_wire(&batch, dtype)
                .unwrap()
                .unwrap()
                .encoder_input
                .into_bytes_as(dtype)
                .unwrap();
            let c = take_wire_road_counts();
            assert!(actual == expected, "llava_next {dtype} mismatch");
            if dtype == EncoderDtype::Float16 {
                assert_eq!(c.f16_verdicts, 1, "settled once on first f16: {c:?}");
                assert_eq!(c.f32_inits, 0, "f16 never initializes f32: {c:?}");
                if host_f16_formula_runs() {
                    assert!(
                        next.base.transforms.f16_formula().is_some(),
                        "host supports f16 formula"
                    );
                    assert_eq!(c.f16_planes, 9, "5+4 crops via f16_planes: {c:?}");
                    assert_eq!(c.next_table, 0, "{c:?}");
                } else {
                    assert!(next.base.transforms.f16_formula().is_none());
                    assert_eq!(c.next_table, 9, "{c:?}");
                    assert_eq!(c.f16_planes, 0, "{c:?}");
                }
            } else {
                assert_eq!(c.f32_inits, 1, "settled once on first f32: {c:?}");
                assert_eq!(c.f16_verdicts, 0, "f32 never re-checks f16: {c:?}");
                if host_f32_formula_runs() {
                    assert!(
                        next.base.transforms.f32_writer().is_some(),
                        "host supports f32 formula"
                    );
                    assert_eq!(c.f32_planes, 9, "5+4 crops via f32_planes: {c:?}");
                    assert_eq!(c.next_table, 0, "{c:?}");
                } else {
                    assert!(next.base.transforms.f32_writer().is_none());
                    assert_eq!(c.next_table, 9, "{c:?}");
                    assert_eq!(c.f32_planes, 0, "{c:?}");
                }
            }
            // Second request on the same processor triggers 0 new initializations.
            let _ = take_wire_road_counts();
            let again = next
                .preprocess_wire(&batch, dtype)
                .unwrap()
                .unwrap()
                .encoder_input
                .into_bytes_as(dtype)
                .unwrap();
            let c2 = take_wire_road_counts();
            assert!(again == expected, "llava_next {dtype} repeat mismatch");
            assert_eq!(c2.f16_verdicts, 0, "repeat {dtype} re-checked f16: {c2:?}");
            assert_eq!(c2.f32_inits, 0, "repeat {dtype} re-built f32: {c2:?}");
        }

        // Non-reproducing finite config: affine rounding disagrees with table on
        // float16 under both fused (FMA) and unfused (AVX2+F16C) kernels at byte 51.
        let bad_f16_cfg = PreProcessorConfig {
            do_resize: Some(false),
            do_center_crop: Some(false),
            do_rescale: Some(true),
            rescale_factor: Some(1.0 / 255.0),
            do_normalize: Some(true),
            image_mean: Some(vec![0.20001, 0.20001, 0.20001]),
            image_std: Some(vec![0.003, 0.003, 0.003]),
            ..Default::default()
        };
        let llava_bad = LlavaProcessor::new().with_preprocessor_config(&bad_f16_cfg);
        assert!(
            llava_bad.transforms.f16_formula().is_none(),
            "non-reproducing config must decline F16Formula"
        );
        let all_bytes = DynamicImage::ImageRgb8(RgbImage::from_fn(256, 2, |x, y| {
            let b = ((x + y * 13) & 0xff) as u8;
            Rgb([b, b.wrapping_add(85), b.wrapping_add(170)])
        }));
        let want_llava = llava_bad
            .preprocess(&[&all_bytes])
            .unwrap()
            .encoder_input
            .into_bytes_as(EncoderDtype::Float16)
            .unwrap();
        let _ = take_wire_road_counts();
        let got_llava = llava_bad
            .preprocess_wire(&[&all_bytes], EncoderDtype::Float16)
            .unwrap()
            .unwrap()
            .encoder_input
            .into_bytes_as(EncoderDtype::Float16)
            .unwrap();
        let c = take_wire_road_counts();
        assert!(got_llava == want_llava, "non-reproducing llava f16");
        assert_eq!(c.f16_planes, 0, "{c:?}");
        assert_eq!(c.u16_table, 1, "{c:?}");

        let next_bad = LlavaNextProcessor::new().with_preprocessor_config(&PreProcessorConfig {
            do_rescale: Some(true),
            rescale_factor: Some(1.0 / 255.0),
            do_normalize: Some(true),
            image_mean: Some(vec![0.20001, 0.20001, 0.20001]),
            image_std: Some(vec![0.003, 0.003, 0.003]),
            ..Default::default()
        });
        assert!(next_bad.base.transforms.f16_formula().is_none());
        let want_next = next_bad
            .preprocess(&[&img_wide])
            .unwrap()
            .encoder_input
            .into_bytes_as(EncoderDtype::Float16)
            .unwrap();
        let _ = take_wire_road_counts();
        let got_next = next_bad
            .preprocess_wire(&[&img_wide], EncoderDtype::Float16)
            .unwrap()
            .unwrap()
            .encoder_input
            .into_bytes_as(EncoderDtype::Float16)
            .unwrap();
        let cn = take_wire_road_counts();
        assert!(got_next == want_next, "non-reproducing llava_next f16");
        assert_eq!(cn.f16_planes, 0, "{cn:?}");
        assert_eq!(cn.next_table, 5, "{cn:?}");

        // Pin LLaVA-NeXT float32 table fallback road on every host (including AVX2 CI).
        let next_f32_tbl = LlavaNextProcessor::new();
        assert!(next_f32_tbl
            .base
            .transforms
            .float_wires
            .f32
            .set(None)
            .is_ok());
        let want_next_f32 = next_f32_tbl
            .preprocess(&[&img_wide])
            .unwrap()
            .encoder_input
            .into_bytes_as(EncoderDtype::Float32)
            .unwrap();
        let _ = take_wire_road_counts();
        let got_next_f32 = next_f32_tbl
            .preprocess_wire(&[&img_wide], EncoderDtype::Float32)
            .unwrap()
            .unwrap()
            .encoder_input
            .into_bytes_as(EncoderDtype::Float32)
            .unwrap();
        let cn32 = take_wire_road_counts();
        assert!(
            got_next_f32 == want_next_f32,
            "llava_next f32 table fallback"
        );
        assert_eq!(cn32.f32_planes, 0, "{cn32:?}");
        assert_eq!(cn32.next_table, 5, "{cn32:?}");

        // LLaVA-NeXT samples pin both sides of each pixel floor (15/16 for f16, 127/128 for f32).
        for (h, w, dtype, at_floor, want_patches) in [
            (3u32, 5u32, EncoderDtype::Float16, false, 3usize),
            (4, 4, EncoderDtype::Float16, true, 2),
            (1, 127, EncoderDtype::Float32, false, 128),
            (8, 16, EncoderDtype::Float32, true, 3),
        ] {
            let edge_cfg = PreProcessorConfig {
                size: Some(std::collections::HashMap::from([(
                    "shortest_edge".to_string(),
                    h.min(w),
                )])),
                crop_size: Some(std::collections::HashMap::from([
                    ("height".to_string(), h),
                    ("width".to_string(), w),
                ])),
                ..Default::default()
            };
            let mut edge_next = LlavaNextProcessor::new().with_preprocessor_config(&edge_cfg);
            edge_next.base.patch_size = 1;
            edge_next.image_grid_pinpoints = vec![(w, h)];
            assert_eq!(edge_next.sample_size(), (h, w));
            let edge_img = lcg_rgb_image(w, h, 88 + w + h);
            let want_edge = edge_next
                .preprocess(&[&edge_img])
                .unwrap()
                .encoder_input
                .into_bytes_as(dtype)
                .unwrap();
            let _ = take_wire_road_counts();
            let got_edge = edge_next
                .preprocess_wire(&[&edge_img], dtype)
                .unwrap()
                .unwrap()
                .encoder_input
                .into_bytes_as(dtype)
                .unwrap();
            let ct = take_wire_road_counts();
            assert!(got_edge == want_edge, "llava_next {h}x{w} {dtype}");
            if !at_floor {
                assert_eq!((ct.f16_verdicts, ct.f32_inits), (0, 0), "{h}x{w} {ct:?}");
                assert_eq!((ct.f16_planes, ct.f32_planes), (0, 0), "{h}x{w} {ct:?}");
                assert_eq!(ct.next_table, want_patches, "{h}x{w} {ct:?}");
                assert!(edge_next.base.transforms.float_wires.f16.get().is_none());
                assert!(edge_next.base.transforms.float_wires.f32.get().is_none());
            } else if dtype == EncoderDtype::Float16 {
                assert_eq!((ct.f16_verdicts, ct.f32_inits), (1, 0), "{h}x{w} {ct:?}");
                assert!(edge_next.base.transforms.float_wires.f16.get().is_some());
                assert!(edge_next.base.transforms.float_wires.f32.get().is_none());
                if host_f16_formula_runs() {
                    assert_eq!(
                        (ct.f16_planes, ct.next_table),
                        (want_patches, 0),
                        "{h}x{w} {ct:?}"
                    );
                } else {
                    assert_eq!(
                        (ct.f16_planes, ct.next_table),
                        (0, want_patches),
                        "{h}x{w} {ct:?}"
                    );
                }
            } else {
                assert_eq!((ct.f16_verdicts, ct.f32_inits), (0, 1), "{h}x{w} {ct:?}");
                assert!(edge_next.base.transforms.float_wires.f16.get().is_none());
                assert!(edge_next.base.transforms.float_wires.f32.get().is_some());
                if host_f32_formula_runs() {
                    assert_eq!(
                        (ct.f32_planes, ct.next_table),
                        (want_patches, 0),
                        "{h}x{w} {ct:?}"
                    );
                } else {
                    assert_eq!(
                        (ct.f32_planes, ct.next_table),
                        (0, want_patches),
                        "{h}x{w} {ct:?}"
                    );
                }
            }
        }

        // Zero-divisor config keeps the base float32 direct/table road.
        let zero_std_cfg = PreProcessorConfig {
            do_resize: Some(false),
            do_center_crop: Some(false),
            do_normalize: Some(true),
            image_std: Some(vec![0.0, 1.0, 1.0]),
            ..Default::default()
        };
        let llava_z = LlavaProcessor::new().with_preprocessor_config(&zero_std_cfg);
        assert!(llava_z.transforms.f32_writer().is_none());
        let want_z = llava_z
            .preprocess(&[&all_bytes])
            .unwrap()
            .encoder_input
            .into_bytes_as(EncoderDtype::Float32)
            .unwrap();
        let _ = take_wire_road_counts();
        let got_z = llava_z
            .preprocess_wire(&[&all_bytes], EncoderDtype::Float32)
            .unwrap()
            .unwrap()
            .encoder_input
            .into_bytes_as(EncoderDtype::Float32)
            .unwrap();
        let cz = take_wire_road_counts();
        assert!(got_z == want_z, "zero-divisor llava f32");
        assert_eq!(cz.f32_planes, 0, "{cz:?}");
        assert_eq!(cz.direct, 1, "{cz:?}");
    }

    /// Pins `write_rgb_planes_striped` on zero-length, strip-boundary, and
    /// `0xA5`-poisoned buffers and dirty-pool LLaVA/LLaVA-NeXT wires.
    #[test]
    fn striped_planes_boundary_lengths_and_dirty_buffers() {
        let proc = LlavaProcessor::new();
        let splitter = RgbSplitter::detect();
        let mut scratch = [[0u8; PLANES_STRIP_PIXELS]; 3];
        let mut f16_tables = [[0u16; 256]; 3];
        WireWriter::fill_u16_table(
            &mut f16_tables,
            &proc.transforms.table,
            EncoderDtype::Float16,
        );
        assert_eq!(
            proc.transforms.f16_formula().is_some(),
            host_f16_formula_runs(),
            "CLIP norm f16 formula must match host capability"
        );
        assert_eq!(
            proc.transforms.f32_writer().is_some(),
            host_f32_formula_runs(),
            "CLIP norm f32 formula must match host capability"
        );
        for pixels in [0usize, 1, 15, 16, 17, 296, 297, 511, 512, 513, 1024, 1025] {
            let raw: Vec<u8> = (0..pixels * 3)
                .map(|i| ((i * 73 + 19) & 0xff) as u8)
                .collect();
            let (rgb, _) = raw.as_chunks::<3>();
            if let Some(f16) = proc.transforms.f16_formula() {
                let mut got = vec![0xA5u8; pixels * 3 * 2];
                let mut want = vec![0x5Au8; pixels * 3 * 2];
                let _ = take_wire_road_counts();
                striped_planes::write_rgb_planes_striped(
                    &mut got,
                    &raw,
                    splitter,
                    &mut scratch,
                    &f16,
                    &proc.transforms.table,
                );
                let c = take_wire_road_counts();
                assert_eq!(c.striped_tail_pixels, pixels & 15, "f16 tail at {pixels}");
                WireWriter::write_u16_planes(&mut want, rgb, &f16_tables);
                assert_eq!(got, want, "f16 striped mismatch at {pixels} pixels");
            }
            if let Some(f32w) = proc.transforms.f32_writer() {
                let mut got = vec![0xA5u8; pixels * 3 * 4];
                let mut want = vec![0x5Au8; pixels * 3 * 4];
                let _ = take_wire_road_counts();
                striped_planes::write_rgb_planes_striped(
                    &mut got,
                    &raw,
                    splitter,
                    &mut scratch,
                    &f32w,
                    &proc.transforms.table,
                );
                let c = take_wire_road_counts();
                assert_eq!(c.striped_tail_pixels, pixels & 15, "f32 tail at {pixels}");
                assert!(WireWriter::write_planes_from_table(
                    &mut want,
                    rgb,
                    &proc.transforms.table,
                    EncoderDtype::Float32
                ));
                assert_eq!(got, want, "f32 striped mismatch at {pixels} pixels");
            }
        }

        // Pin tail-road counts through public `preprocess_wire` on 128/129/135 f32 and 16/17/23 f16.
        let pass = LlavaProcessor::new().with_preprocessor_config(&PreProcessorConfig {
            do_resize: Some(false),
            do_center_crop: Some(false),
            ..Default::default()
        });
        for (w, expect_tail) in [(128u32, 0usize), (129, 1), (135, 7)] {
            let img = lcg_rgb_image(w, 1, w + 7);
            let _ = take_wire_road_counts();
            let got = pass
                .preprocess_wire(&[&img], EncoderDtype::Float32)
                .unwrap()
                .unwrap()
                .encoder_input
                .into_bytes_as(EncoderDtype::Float32)
                .unwrap();
            let c = take_wire_road_counts();
            if host_f32_formula_runs() {
                assert_eq!(c.f32_planes, 1, "{w}x1 f32: {c:?}");
                assert_eq!(c.striped_tail_pixels, expect_tail, "{w}x1 f32 tail: {c:?}");
            } else {
                assert_eq!(c.f32_planes, 0, "{w}x1 f32: {c:?}");
                assert_eq!(c.direct, 1, "{w}x1 f32: {c:?}");
            }
            let want = pass
                .preprocess(&[&img])
                .unwrap()
                .encoder_input
                .into_bytes_as(EncoderDtype::Float32)
                .unwrap();
            assert!(got == want, "{w}x1 f32 bytes");
        }
        for (w, expect_tail) in [(16u32, 0usize), (17, 1), (23, 7)] {
            let img = lcg_rgb_image(w, 1, w + 11);
            let _ = take_wire_road_counts();
            let got = pass
                .preprocess_wire(&[&img], EncoderDtype::Float16)
                .unwrap()
                .unwrap()
                .encoder_input
                .into_bytes_as(EncoderDtype::Float16)
                .unwrap();
            let c = take_wire_road_counts();
            if host_f16_formula_runs() {
                assert_eq!(c.f16_planes, 1, "{w}x1 f16: {c:?}");
                assert_eq!(c.striped_tail_pixels, expect_tail, "{w}x1 f16 tail: {c:?}");
            } else {
                assert_eq!(c.f16_planes, 0, "{w}x1 f16: {c:?}");
                assert_eq!(c.direct, 1, "{w}x1 f16: {c:?}");
            }
            let want = pass
                .preprocess(&[&img])
                .unwrap()
                .encoder_input
                .into_bytes_as(EncoderDtype::Float16)
                .unwrap();
            assert!(got == want, "{w}x1 f16 bytes");
        }

        // Dirty-pool check on LLaVA-NeXT mixed-size batch (padding patches zeroed)
        // using a dedicated pool and pointer equality so reuse is guaranteed.
        let next = LlavaNextProcessor::new();
        let small = lcg_rgb_image(336, 336, 61);
        let wide = lcg_rgb_image(1080, 720, 62);
        let batch = [&small, &wide];
        static DIRTY_NEXT_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        buffer_pool::with_pool(&DIRTY_NEXT_POOL, || {
            for dtype in [EncoderDtype::Float16, EncoderDtype::Float32] {
                let want = next
                    .preprocess(&batch)
                    .unwrap()
                    .encoder_input
                    .into_bytes_as(dtype)
                    .unwrap();
                let mut dirty = buffer_pool::try_take(want.len()).unwrap();
                dirty.fill(0xA5);
                let dirty_ptr = dirty.as_ptr();
                let dirty_cap = dirty.capacity();
                buffer_pool::recycle(dirty);
                assert_eq!(
                    DIRTY_NEXT_POOL.held(),
                    dirty_cap,
                    "pool holds poisoned {dtype} wire"
                );
                let got = next
                    .preprocess_wire(&batch, dtype)
                    .unwrap()
                    .unwrap()
                    .encoder_input
                    .into_bytes_as(dtype)
                    .unwrap();
                assert!(
                    DIRTY_NEXT_POOL.held() < dirty_cap,
                    "wire took poisoned {dtype} buffer (held={}, cap={dirty_cap})",
                    DIRTY_NEXT_POOL.held()
                );
                assert_eq!(
                    got.as_ptr(),
                    dirty_ptr,
                    "llava_next {dtype} reused poisoned allocation"
                );
                assert!(got == want, "dirty-pool llava_next {dtype} mismatch");
                let _ = DIRTY_NEXT_POOL.trim_if_quiet() + DIRTY_NEXT_POOL.trim_if_quiet();
            }
        });
    }

    fn host_f16_formula_runs() -> bool {
        crate::encoder_inputs::f16c_kernel_runs()
    }

    fn host_f32_formula_runs() -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx2")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    /// Pins lazy initialization, per-path reconfiguration, clone reset, and per-field
    /// `F32Formula::for_table` rejection on `LazyFloatWires`.
    #[test]
    fn float_wire_cache_is_lazy_and_reset_on_reconfig_or_clone() {
        let img = lcg_rgb_image(160, 2, 73);
        let small_f16 = lcg_rgb_image(15, 1, 74);
        let small_f32 = lcg_rgb_image(127, 1, 75);
        let cfg_a = PreProcessorConfig {
            do_resize: Some(false),
            do_center_crop: Some(false),
            image_mean: Some(vec![0.48145466, 0.4578275, 0.40821073]),
            image_std: Some(vec![0.26862954, 0.26130258, 0.27577711]),
            ..Default::default()
        };
        let cfg_b = PreProcessorConfig {
            do_resize: Some(false),
            do_center_crop: Some(false),
            image_mean: Some(vec![0.5, 0.5, 0.5]),
            image_std: Some(vec![0.5, 0.5, 0.5]),
            ..Default::default()
        };

        // Construction, bf16/u8, and below-floor f16/f32 never initialize float_wires.
        let _ = take_wire_road_counts();
        let proc_a = LlavaProcessor::new().with_preprocessor_config(&cfg_a);
        let proc_b = LlavaProcessor::new().with_preprocessor_config(&cfg_b);
        let _ = proc_a
            .preprocess_wire(&[&img], EncoderDtype::BFloat16)
            .unwrap()
            .unwrap();
        assert!(proc_a
            .preprocess_wire(&[&img], EncoderDtype::Uint8)
            .is_none());
        let _ = proc_a
            .preprocess_wire(&[&small_f16], EncoderDtype::Float16)
            .unwrap()
            .unwrap();
        let _ = proc_a
            .preprocess_wire(&[&small_f32], EncoderDtype::Float32)
            .unwrap()
            .unwrap();
        let c0 = take_wire_road_counts();
        assert_eq!((c0.f16_verdicts, c0.f32_inits), (0, 0), "{c0:?}");

        // Interleaved processors with distinct norms match preprocess() on both wires.
        for dtype in [EncoderDtype::Float16, EncoderDtype::Float32] {
            let want_a = proc_a
                .preprocess(&[&img])
                .unwrap()
                .encoder_input
                .into_bytes_as(dtype)
                .unwrap();
            let want_b = proc_b
                .preprocess(&[&img])
                .unwrap()
                .encoder_input
                .into_bytes_as(dtype)
                .unwrap();
            assert_ne!(want_a, want_b, "distinct norms must differ on {dtype}");
            for _ in 0..2 {
                let got_a = proc_a
                    .preprocess_wire(&[&img], dtype)
                    .unwrap()
                    .unwrap()
                    .encoder_input
                    .into_bytes_as(dtype)
                    .unwrap();
                let got_b = proc_b
                    .preprocess_wire(&[&img], dtype)
                    .unwrap()
                    .unwrap()
                    .encoder_input
                    .into_bytes_as(dtype)
                    .unwrap();
                assert_eq!(got_a, want_a, "proc_a {dtype}");
                assert_eq!(got_b, want_b, "proc_b {dtype}");
            }
        }

        // Cloning resets the cache and writes identical bytes.
        let _ = take_wire_road_counts();
        let cloned = proc_a.clone();
        let c_clone = take_wire_road_counts();
        assert_eq!(
            (c_clone.f16_verdicts, c_clone.f32_inits),
            (0, 0),
            "{c_clone:?}"
        );
        for dtype in [EncoderDtype::Float16, EncoderDtype::Float32] {
            let want = proc_a
                .preprocess(&[&img])
                .unwrap()
                .encoder_input
                .into_bytes_as(dtype)
                .unwrap();
            let _ = take_wire_road_counts();
            let got = cloned
                .preprocess_wire(&[&img], dtype)
                .unwrap()
                .unwrap()
                .encoder_input
                .into_bytes_as(dtype)
                .unwrap();
            let cc = take_wire_road_counts();
            assert_eq!(got, want, "clone {dtype}");
            if dtype == EncoderDtype::Float16 {
                assert_eq!((cc.f16_verdicts, cc.f32_inits), (1, 0), "{cc:?}");
            } else {
                assert_eq!((cc.f16_verdicts, cc.f32_inits), (0, 1), "{cc:?}");
            }
        }

        // Every reconfiguration path replaces LlavaTransforms and its cell together.
        let reconf = proc_a.with_preprocessor_config(&cfg_b);
        for dtype in [EncoderDtype::Float16, EncoderDtype::Float32] {
            let want = proc_b
                .preprocess(&[&img])
                .unwrap()
                .encoder_input
                .into_bytes_as(dtype)
                .unwrap();
            let _ = take_wire_road_counts();
            let got = reconf
                .preprocess_wire(&[&img], dtype)
                .unwrap()
                .unwrap()
                .encoder_input
                .into_bytes_as(dtype)
                .unwrap();
            let cr = take_wire_road_counts();
            assert_eq!(got, want, "llava with_preprocessor_config {dtype}");
            if dtype == EncoderDtype::Float16 {
                assert_eq!((cr.f16_verdicts, cr.f32_inits), (1, 0), "{cr:?}");
            } else {
                assert_eq!((cr.f16_verdicts, cr.f32_inits), (0, 1), "{cr:?}");
            }
        }
        let next_cfg_b = PreProcessorConfig {
            image_mean: Some(vec![0.5, 0.5, 0.5]),
            image_std: Some(vec![0.5, 0.5, 0.5]),
            ..Default::default()
        };
        let next_img = lcg_rgb_image(336, 336, 79);
        let warm_next = || {
            let proc = LlavaNextProcessor::new();
            let _ = take_wire_road_counts();
            for dtype in [EncoderDtype::Float16, EncoderDtype::Float32] {
                let _ = proc.preprocess_wire(&[&next_img], dtype).unwrap().unwrap();
            }
            let cw = take_wire_road_counts();
            assert_eq!((cw.f16_verdicts, cw.f32_inits), (1, 1), "{cw:?}");
            proc
        };
        let next_reconf = warm_next().with_preprocessor_config(&next_cfg_b);
        let mut next_base_swap = warm_next();
        next_base_swap.base = LlavaProcessor::new().with_preprocessor_config(&next_cfg_b);
        let next_cold_b = LlavaNextProcessor::new().with_preprocessor_config(&next_cfg_b);
        for dtype in [EncoderDtype::Float16, EncoderDtype::Float32] {
            let want = next_cold_b
                .preprocess(&[&next_img])
                .unwrap()
                .encoder_input
                .into_bytes_as(dtype)
                .unwrap();
            let want_cold_wire = next_cold_b
                .preprocess_wire(&[&next_img], dtype)
                .unwrap()
                .unwrap()
                .encoder_input
                .into_bytes_as(dtype)
                .unwrap();
            assert_eq!(want_cold_wire, want, "llava_next cold {dtype}");
            let _ = take_wire_road_counts();
            let got_reconf = next_reconf
                .preprocess_wire(&[&next_img], dtype)
                .unwrap()
                .unwrap()
                .encoder_input
                .into_bytes_as(dtype)
                .unwrap();
            let cr = take_wire_road_counts();
            let got_swap = next_base_swap
                .preprocess_wire(&[&next_img], dtype)
                .unwrap()
                .unwrap()
                .encoder_input
                .into_bytes_as(dtype)
                .unwrap();
            let cs = take_wire_road_counts();
            assert_eq!(
                got_reconf, want,
                "llava_next with_preprocessor_config {dtype}"
            );
            assert_eq!(got_swap, want, "llava_next base swap {dtype}");
            let expected_counts = if dtype == EncoderDtype::Float16 {
                (1, 0)
            } else {
                (0, 1)
            };
            assert_eq!(
                (cr.f16_verdicts, cr.f32_inits),
                expected_counts,
                "llava_next with_preprocessor_config counts {dtype}: {cr:?}"
            );
            assert_eq!(
                (cs.f16_verdicts, cs.f32_inits),
                expected_counts,
                "llava_next base swap counts {dtype}: {cs:?}"
            );
        }

        // F32Formula::for_table refuses any single-field mismatch (scale, offset[0..3], divisor[0..3]).
        let base_norm = proc_b.transforms.norm;
        let base_table = proc_b.transforms.table;
        let mut s_norm = base_norm;
        s_norm.scale *= 2.0;
        assert!(
            F32Formula::for_table(&s_norm, &base_table).is_none(),
            "scale mismatch must refuse F32Formula"
        );
        for channel in 0..3 {
            let mut o_norm = base_norm;
            o_norm.offset[channel] += 0.5;
            assert!(
                F32Formula::for_table(&o_norm, &base_table).is_none(),
                "offset[{channel}] mismatch must refuse F32Formula"
            );
            let mut d_norm = base_norm;
            d_norm.divisor[channel] *= 2.0;
            assert!(
                F32Formula::for_table(&d_norm, &base_table).is_none(),
                "divisor[{channel}] mismatch must refuse F32Formula"
            );
        }
    }

    fn poison_pool_bytes(sizes: &[usize]) {
        let mut held = Vec::with_capacity(sizes.len() * 2);
        for &len in sizes {
            for _ in 0..2 {
                let mut b = buffer_pool::try_take(len.max(64)).unwrap();
                b.fill(0xA5);
                held.push(b);
            }
        }
        for b in held {
            buffer_pool::recycle(b);
        }
    }

    #[test]
    fn llava_next_overview_reuse_matches_canvas_road_and_clears_poisoned_bands() {
        use image::{ImageBuffer, Luma, LumaA, Rgb, Rgba};

        static OVERVIEW_REUSE_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        let make_all_colors = |w: u32, h: u32, seed: u32| -> [(&'static str, DynamicImage); 10] {
            let px = |x: u32, y: u32, c: u32| -> u8 {
                ((x.wrapping_mul(31) ^ y.wrapping_mul(17) ^ seed.wrapping_mul(13) ^ (c * 53)) % 251
                    + 3) as u8
            };
            let px16 = |x: u32, y: u32, c: u32| -> u16 {
                (u16::from(px(x, y, c)) * 257) ^ ((x.wrapping_add(y).wrapping_add(c)) as u16)
            };
            [
                (
                    "L8",
                    DynamicImage::ImageLuma8(ImageBuffer::from_fn(w, h, |x, y| {
                        Luma([px(x, y, 0)])
                    })),
                ),
                (
                    "La8",
                    DynamicImage::ImageLumaA8(ImageBuffer::from_fn(w, h, |x, y| {
                        LumaA([px(x, y, 0), px(x, y, 1)])
                    })),
                ),
                (
                    "Rgb8",
                    DynamicImage::ImageRgb8(ImageBuffer::from_fn(w, h, |x, y| {
                        Rgb([px(x, y, 0), px(x, y, 1), px(x, y, 2)])
                    })),
                ),
                (
                    "Rgba8",
                    DynamicImage::ImageRgba8(ImageBuffer::from_fn(w, h, |x, y| {
                        Rgba([px(x, y, 0), px(x, y, 1), px(x, y, 2), px(x, y, 3)])
                    })),
                ),
                (
                    "L16",
                    DynamicImage::ImageLuma16(ImageBuffer::from_fn(w, h, |x, y| {
                        Luma([px16(x, y, 0)])
                    })),
                ),
                (
                    "La16",
                    DynamicImage::ImageLumaA16(ImageBuffer::from_fn(w, h, |x, y| {
                        LumaA([px16(x, y, 0), px16(x, y, 1)])
                    })),
                ),
                (
                    "Rgb16",
                    DynamicImage::ImageRgb16(ImageBuffer::from_fn(w, h, |x, y| {
                        Rgb([px16(x, y, 0), px16(x, y, 1), px16(x, y, 2)])
                    })),
                ),
                (
                    "Rgba16",
                    DynamicImage::ImageRgba16(ImageBuffer::from_fn(w, h, |x, y| {
                        Rgba([px16(x, y, 0), px16(x, y, 1), px16(x, y, 2), px16(x, y, 3)])
                    })),
                ),
                (
                    "Rgb32F",
                    DynamicImage::ImageRgb32F(ImageBuffer::from_fn(w, h, |x, y| {
                        Rgb([
                            f32::from(px(x, y, 0)) / 255.0,
                            f32::from(px(x, y, 1)) / 255.0,
                            f32::from(px(x, y, 2)) / 255.0,
                        ])
                    })),
                ),
                (
                    "Rgba32F",
                    DynamicImage::ImageRgba32F(ImageBuffer::from_fn(w, h, |x, y| {
                        Rgba([
                            f32::from(px(x, y, 0)) / 255.0,
                            f32::from(px(x, y, 1)) / 255.0,
                            f32::from(px(x, y, 2)) / 255.0,
                            f32::from(px(x, y, 3)) / 255.0,
                        ])
                    })),
                ),
            ]
        };
        let poison_pool = poison_pool_bytes;
        let plain_pad_rgb =
            |src: &[u8], (nw, nh): (u32, u32), (px, py): (u32, u32), (tw, th): (u32, u32)| {
                let mut out = vec![0_u8; tw as usize * th as usize * 3];
                let (nw, nh, px, py, tw) = (
                    nw as usize,
                    nh as usize,
                    px as usize,
                    py as usize,
                    tw as usize,
                );
                for y in 0..nh {
                    let s0 = y * nw * 3;
                    let d0 = ((py + y) * tw + px) * 3;
                    out[d0..d0 + nw * 3].copy_from_slice(&src[s0..s0 + nw * 3]);
                }
                out
            };
        let ref_wire_from_canvas_road =
            |proc: &LlavaNextProcessor, image: &DynamicImage, dtype: EncoderDtype| -> Vec<u8> {
                let side = proc.base.target_side();
                let filter = proc.base.transforms.filter;
                let best = proc.select_best_resolution(image.dimensions());
                let overview = resize_as_reference(image, side, side, filter).into_owned();
                let (scaled, paste) = padded_placement(image.dimensions(), best);
                let resized_rgb = resize_as_reference(image, scaled.0, scaled.1, filter).to_rgb8();
                let padded_bytes = plain_pad_rgb(resized_rgb.as_raw(), scaled, paste, best);
                let padded = DynamicImage::ImageRgb8(
                    RgbImage::from_raw(best.0, best.1, padded_bytes).unwrap(),
                );
                let mut samples = vec![overview];
                samples.extend(divide_to_samples(&padded, side));
                if dtype == EncoderDtype::Uint8 {
                    let encoder_input: EncoderInput =
                        batch_patches(&[samples], &proc.base.transforms.table, |s| {
                            proc.patch_pixels(s)
                        })
                        .unwrap()
                        .into();
                    return encoder_input.into_bytes_as(EncoderDtype::Uint8).unwrap();
                }
                let writer = WireWriter::of_table(&proc.base.transforms.table, dtype).unwrap();
                let (wire, shape) =
                    batch_patches_into_wire(&[samples], &writer, |s| proc.patch_pixels(s)).unwrap();
                let norm = PixelNorm {
                    channel_block: shape[3] * shape[4],
                    ..proc.base.transforms.norm
                };
                EncoderInput::wire(wire, dtype, shape.to_vec(), norm)
                    .unwrap()
                    .into_bytes_as(dtype)
                    .unwrap()
            };

        buffer_pool::with_pool(&OVERVIEW_REUSE_POOL, || {
            let odd_targets = [
                (211_u32, (422_u32, 211_u32), (105_u32, 0_u32)),
                (211, (211, 422), (0, 105)),
                (15, (30, 15), (7, 0)),
                (15, (15, 30), (0, 7)),
                (15, (45, 15), (15, 0)),
                (15, (15, 45), (0, 15)),
                (15, (15, 15), (0, 0)),
            ];
            for (color_name, img) in make_all_colors(17, 17, 7) {
                for filter in [FilterType::CatmullRom, FilterType::Triangle] {
                    for (side, target, paste) in odd_targets {
                        if side == 211 && color_name != "Rgb8" && filter != FilterType::CatmullRom {
                            continue;
                        }
                        assert_eq!(
                            padded_placement(img.dimensions(), target),
                            ((side, side), paste),
                            "{color_name} {target:?}"
                        );
                        poison_pool(&[512 << 10, 1 << 20]);
                        assert!(OVERVIEW_REUSE_POOL.held() >= (512 << 10) + (1 << 20));
                        let overview =
                            resize_to_rgb_pooled(&img, (side, side), filter, "LLaVA-NeXT overview")
                                .unwrap();
                        let got =
                            pad_rgb_into_canvas(overview.as_slice(), (side, side), paste, target)
                                .unwrap();
                        let want = plain_pad_rgb(overview.as_slice(), (side, side), paste, target);
                        crate::test_support::assert_same_bytes(
                            got.as_slice(),
                            &want,
                            &format!("direct pad mismatch {color_name} {filter:?} {target:?}"),
                        );
                    }
                }
            }

            let make_proc = |side: u32, pinpoints: Vec<(u32, u32)>| {
                let cfg = PreProcessorConfig {
                    size: Some(std::collections::HashMap::from([(
                        "shortest_edge".to_string(),
                        side,
                    )])),
                    crop_size: Some(std::collections::HashMap::from([
                        ("height".to_string(), side),
                        ("width".to_string(), side),
                    ])),
                    ..PreProcessorConfig::default()
                };
                let mut proc = LlavaNextProcessor::new().with_preprocessor_config(&cfg);
                proc.image_grid_pinpoints = pinpoints;
                proc
            };
            let mut direct_cases = [0_usize; 3];
            let mut run_wire_case = |proc: &LlavaNextProcessor,
                                     img: &DynamicImage,
                                     dtype: EncoderDtype,
                                     expect_reuse: bool,
                                     label: &str| {
                poison_pool(&[512 << 10, 1 << 20, 2 << 20]);
                assert!(OVERVIEW_REUSE_POOL.held() >= (512 << 10) + (1 << 20) + (2 << 20));
                let _ = take_wire_road_counts();
                let got = on_caller(|| {
                    let inputs = if dtype == EncoderDtype::Uint8 {
                        assert!(
                            proc.preprocess_wire(&[img], dtype).is_none(),
                            "{label}: uint8 wire must decline"
                        );
                        proc.preprocess(&[img]).unwrap()
                    } else {
                        proc.preprocess_wire(&[img], dtype)
                            .expect("float dtype must return Some from preprocess_wire")
                            .unwrap()
                    };
                    inputs.encoder_input.into_bytes_as(dtype).unwrap()
                });
                let counts = take_wire_road_counts();
                let want = ref_wire_from_canvas_road(proc, img, dtype);
                crate::test_support::assert_same_bytes(&got, &want, label);
                let expect_direct = match dtype {
                    EncoderDtype::BFloat16 => proc.takes_patch_formula(dtype),
                    EncoderDtype::Float16 => proc.base.transforms.f16_formula().is_some(),
                    EncoderDtype::Float32 => proc.base.transforms.f32_writer().is_some(),
                    EncoderDtype::Uint8 => false,
                };
                assert_eq!(
                    counts.next_direct_canvas,
                    usize::from(expect_direct),
                    "road {label}"
                );
                let want_hits = usize::from(expect_reuse);
                let (direct, samples) = if expect_direct {
                    (want_hits, 0)
                } else {
                    (0, want_hits)
                };
                assert_eq!(
                    counts.next_overview_reuse, direct,
                    "direct reuse count {label}"
                );
                assert_eq!(
                    counts.next_samples_overview_reuse, samples,
                    "samples reuse count {label}"
                );
                if expect_direct {
                    let idx = match dtype {
                        EncoderDtype::BFloat16 => 0,
                        EncoderDtype::Float16 => 1,
                        EncoderDtype::Float32 => 2,
                        EncoderDtype::Uint8 => return,
                    };
                    direct_cases[idx] += 1;
                }
            };

            let odd_cases = [
                (211_u32, (422_u32, 211_u32), (100_u32, 100_u32), true),
                (211, (211, 422), (100, 100), true),
                (211, (211, 211), (100, 100), true),
                (211, (422, 211), (99, 100), false),
                (211, (211, 422), (100, 99), false),
                (336, (672, 336), (256, 256), true),
                (336, (336, 336), (256, 256), true),
            ];
            for (side, pin, (w, h), expect_reuse) in odd_cases {
                let proc = make_proc(side, vec![pin]);
                let img = DynamicImage::ImageRgb8(gradient(w, h, (w * 13 + h) as usize));
                for dtype in [
                    EncoderDtype::BFloat16,
                    EncoderDtype::Float16,
                    EncoderDtype::Float32,
                    EncoderDtype::Uint8,
                ] {
                    run_wire_case(
                        &proc,
                        &img,
                        dtype,
                        expect_reuse,
                        &format!("odd wire {dtype} {w}x{h} pin={pin:?}"),
                    );
                }
            }

            let default_proc = LlavaNextProcessor::new();
            let boundary_cases: &[((u32, u32), bool)] = &[
                ((1, 1), true),
                ((256, 256), true),
                ((336, 336), true),
                ((300, 300), false),
                ((256, 255), false),
                ((255, 256), false),
                ((337, 337), false),
            ];
            for &((w, h), expect_reuse) in boundary_cases {
                let img = DynamicImage::ImageRgba8(ImageBuffer::from_fn(w, h, |x, y| {
                    Rgba([
                        ((x * 19 + y * 7) % 251 + 2) as u8,
                        ((x * 11 + y * 23) % 251 + 2) as u8,
                        ((x * 3 + y * 29) % 251 + 2) as u8,
                        ((x ^ y) % 251 + 2) as u8,
                    ])
                }));
                for dtype in [
                    EncoderDtype::BFloat16,
                    EncoderDtype::Float16,
                    EncoderDtype::Float32,
                    EncoderDtype::Uint8,
                ] {
                    run_wire_case(
                        &default_proc,
                        &img,
                        dtype,
                        expect_reuse,
                        &format!("default wire {dtype} {w}x{h}"),
                    );
                }
            }

            if host_f32_formula_runs() {
                assert_eq!(direct_cases[0], 9, "bf16 side=336 cases must go direct");
                assert_eq!(direct_cases[2], 14, "f32 cases must go direct");
            }
            if host_f16_formula_runs() {
                assert_eq!(direct_cases[1], 14, "f16 cases must go direct");
            }
        });
    }

    #[test]
    #[should_panic(expected = "canvas RGB slice length mismatch")]
    fn llava_next_pad_rgb_into_canvas_refuses_short_source() {
        let short = vec![7_u8; 16 * 15 * 3];
        let _ = pad_rgb_into_canvas(&short, (16, 16), (8, 0), (32, 16));
    }

    #[test]
    fn llava_next_overview_reuse_preserves_canvas_reservation_error() {
        let img = DynamicImage::ImageRgb8(gradient(16, 16, 3));
        let src = vec![7_u8; 16 * 16 * 3];
        for bad_target in [(13_378, 13_378), (u32::MAX, u32::MAX)] {
            let got = pad_rgb_into_canvas(&src, (16, 16), (0, 0), bad_target)
                .err()
                .expect("oversized canvas must fail");
            let want = resize_and_pad_canvas(&img, bad_target, FilterType::CatmullRom)
                .err()
                .expect("the canvas road must fail the same way");
            match (got, want) {
                (TransformError::ShapeError(got_msg), TransformError::ShapeError(want_msg)) => {
                    assert_eq!(got_msg, want_msg, "{bad_target:?}");
                    assert!(
                        got_msg.contains("LLaVA-NeXT canvas"),
                        "missing canvas context: {got_msg}"
                    );
                }
                (got, want) => {
                    panic!("{bad_target:?}: expected ShapeError, got {got:?} vs {want:?}")
                }
            }
        }
    }

    #[test]
    fn llava_next_placed_patch_grid_matches_canvas_road_across_placements_norms_and_dirty_pool() {
        static PLACED_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        let assert_bytes = crate::test_support::assert_same_bytes;
        let expect_placed = LlavaNextProcessor::new().takes_patch_formula(EncoderDtype::BFloat16);
        assert_eq!(
            expect_placed,
            host_f32_formula_runs(),
            "default LLaVA-NeXT bf16 patch formula must follow host AVX2 support"
        );

        let norm_configs: &[(&str, [f64; 3], [f64; 3])] = &[
            (
                "clip",
                [0.48145466, 0.4578275, 0.40821073],
                [0.26862954, 0.26130258, 0.27577711],
            ),
            ("half", [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ("distinct", [0.1, 0.5, 0.9], [0.2, 0.4, 0.8]),
        ];

        buffer_pool::with_pool(&PLACED_POOL, || {
            for &(norm_label, mean, std) in norm_configs {
                let proc = LlavaNextProcessor::from_configs(
                    &serde_json::json!({
                        "image_grid_pinpoints": [[336, 672], [672, 336], [672, 672], [1008, 336], [336, 1008]]
                    }),
                    &PreProcessorConfig::from_json(&format!(
                        r#"{{
                            "crop_size": {{"height": 336, "width": 336}},
                            "size": {{"shortest_edge": 336}},
                            "image_mean": [{},{},{}],
                            "image_std": [{},{},{}],
                            "resample": 3
                        }}"#,
                        mean[0], mean[1], mean[2], std[0], std[1], std[2]
                    ))
                    .unwrap(),
                );

                let shapes: &[(&str, u32, u32)] = &[
                    ("top_bottom_1k", 1024, 768),
                    ("top_bottom_16_9", 960, 540),
                    ("left_right_exif6", 480, 640),
                    ("pin_336x672_reuse", 256, 256),
                    ("pin_672x336", 672, 300),
                    ("pin_1008x336", 1008, 290),
                    ("pin_336x1008", 290, 1008),
                    ("one_row_border", 672, 670),
                    ("one_col_border", 670, 672),
                    ("exact_fit_672", 672, 672),
                    ("odd_tall", 313, 811),
                    ("odd_wide", 811, 313),
                ];

                for &(label, w, h) in shapes {
                    let img = DynamicImage::ImageRgb8(gradient(w, h, (w * 7 + h) as usize));
                    poison_pool_bytes(&[512 << 10, 1 << 20, 2 << 20, 4 << 20]);
                    assert!(
                        PLACED_POOL.held() >= (512 << 10) + (1 << 20) + (2 << 20) + (4 << 20),
                        "pool must actually hold poisoned buffers"
                    );
                    let _ = take_wire_road_counts();
                    let got = on_caller(|| {
                        proc.preprocess_wire(&[&img], EncoderDtype::BFloat16)
                            .unwrap()
                            .unwrap()
                            .encoder_input
                            .into_bytes_as(EncoderDtype::BFloat16)
                            .unwrap()
                    });
                    let counts = take_wire_road_counts();
                    let want = proc
                        .preprocess(&[&img])
                        .unwrap()
                        .encoder_input
                        .into_bytes_as(EncoderDtype::BFloat16)
                        .unwrap();
                    assert_bytes(&got, &want, &format!("{norm_label}/{label} {w}x{h}"));
                    assert_eq!(
                        counts.next_placed_grid,
                        usize::from(expect_placed),
                        "{norm_label}/{label} placed road count"
                    );
                    assert_eq!(
                        counts.next_overview_reuse,
                        usize::from(expect_placed && label == "pin_336x672_reuse"),
                        "{norm_label}/{label} overview reuse count"
                    );
                }
            }

            let proc = LlavaNextProcessor::new();
            let mut no_resize_proc = LlavaNextProcessor::new();
            no_resize_proc.base.transforms.do_resize = false;
            let small = DynamicImage::ImageRgb8(gradient(256, 256, 13));
            let _ = take_wire_road_counts();
            let nr_got = on_caller(|| {
                no_resize_proc
                    .preprocess_wire(&[&small], EncoderDtype::BFloat16)
                    .unwrap()
                    .unwrap()
                    .encoder_input
                    .into_bytes_as(EncoderDtype::BFloat16)
                    .unwrap()
            });
            assert_eq!(
                take_wire_road_counts().next_placed_grid,
                0,
                "do_resize=false must refuse direct placed road"
            );
            let nr_want = no_resize_proc
                .preprocess(&[&small])
                .unwrap()
                .encoder_input
                .into_bytes_as(EncoderDtype::BFloat16)
                .unwrap();
            assert_bytes(&nr_got, &nr_want, "do_resize=false fallback parity");
            let color_imgs: Vec<(&str, DynamicImage)> = vec![
                (
                    "rgba",
                    DynamicImage::ImageRgba8(image::ImageBuffer::from_fn(480, 640, |x, y| {
                        image::Rgba([
                            ((x * 17 + y * 5) % 251 + 2) as u8,
                            ((x * 3 + y * 29) % 251 + 2) as u8,
                            ((x * 11 + y * 13) % 251 + 2) as u8,
                            ((x + y) % 255) as u8,
                        ])
                    })),
                ),
                (
                    "luma8",
                    DynamicImage::ImageLuma8(image::ImageBuffer::from_fn(640, 400, |x, y| {
                        image::Luma([((x * 23 + y * 7) % 251 + 2) as u8])
                    })),
                ),
                (
                    "lumaa8",
                    DynamicImage::ImageLumaA8(image::ImageBuffer::from_fn(400, 640, |x, y| {
                        image::LumaA([((x * 19 + y * 11) % 251 + 2) as u8, ((x + y) % 255) as u8])
                    })),
                ),
                (
                    "exif6_rotated",
                    DynamicImage::ImageRgb8(gradient(640, 480, 17)).rotate90(),
                ),
            ];
            let refs: Vec<&DynamicImage> = color_imgs.iter().map(|(_, i)| i).collect();
            let _ = PLACED_POOL.trim_if_quiet() + PLACED_POOL.trim_if_quiet();
            poison_pool_bytes(&[512 << 10, 1 << 20, 2 << 20, 4 << 20]);
            // All four mixed-batch images select the 672x672 grid (5 patches each):
            // 4 * 5 * 3 * 336 * 336 * 2 = 13,547,520 B, pooled in the 16 MiB class.
            let expected_wire_bytes = 4 * 5 * 3 * 336 * 336 * 2;
            let mut dirty_wire = PLACED_POOL.take(expected_wire_bytes);
            dirty_wire.fill(0xA5);
            let dirty_wire_ptr = dirty_wire.as_ptr();
            PLACED_POOL.recycle(dirty_wire);
            assert!(
                PLACED_POOL.held() >= (16 << 20) + (4 << 20) + (2 << 20) + (1 << 20) + (512 << 10),
                "pool must hold poisoned intermediate classes and the 16 MiB wire buffer"
            );
            let _ = take_wire_road_counts();
            let batch_got = on_caller(|| {
                proc.preprocess_wire(&refs, EncoderDtype::BFloat16)
                    .unwrap()
                    .unwrap()
                    .encoder_input
                    .into_bytes_as(EncoderDtype::BFloat16)
                    .unwrap()
            });
            let batch_counts = take_wire_road_counts();
            assert_eq!(batch_got.len(), expected_wire_bytes);
            assert_eq!(
                batch_got.as_ptr(),
                dirty_wire_ptr,
                "mixed batch bf16 wire must reuse the poisoned 16 MiB buffer"
            );
            let batch_want = proc
                .preprocess(&refs)
                .unwrap()
                .encoder_input
                .into_bytes_as(EncoderDtype::BFloat16)
                .unwrap();
            assert_bytes(&batch_got, &batch_want, "mixed color/exif6 batch");
            assert_eq!(
                batch_counts.next_placed_grid,
                if expect_placed { refs.len() } else { 0 }
            );

            for dtype in [
                EncoderDtype::Float16,
                EncoderDtype::Float32,
                EncoderDtype::Uint8,
            ] {
                let _ = take_wire_road_counts();
                let img = &refs[0];
                let _ = on_caller(|| match proc.preprocess_wire(&[*img], dtype) {
                    Some(res) => res.unwrap(),
                    None => proc.preprocess(&[*img]).unwrap(),
                });
                assert_eq!(
                    take_wire_road_counts().next_placed_grid,
                    0,
                    "{dtype} must not take bf16 placed road"
                );
            }

            let _ = PLACED_POOL.trim_if_quiet() + PLACED_POOL.trim_if_quiet();
        });
    }

    thread_local! {
        static FAIL_TAKE_AFTER: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    }

    pub(super) fn maybe_fail_take(what: &str) -> Result<(), TransformError> {
        if let Some(rem) = FAIL_TAKE_AFTER.with(std::cell::Cell::get) {
            if rem == 0 {
                FAIL_TAKE_AFTER.with(|c| c.set(None));
                if let Err(err) = Vec::<u8>::new().try_reserve(usize::MAX) {
                    return Err(TransformError::ReserveRefused(format!(
                        "cannot reserve {what}: {err}"
                    )));
                }
            }
            FAIL_TAKE_AFTER.with(|c| c.set(Some(rem - 1)));
        }
        Ok(())
    }

    #[test]
    fn llava_next_placed_patch_grid_preserves_reservation_labels_and_oversized_errors() {
        struct ResetFailTake;
        impl Drop for ResetFailTake {
            fn drop(&mut self) {
                FAIL_TAKE_AFTER.with(|c| c.set(None));
            }
        }
        let with_fail_take_after =
            |n: usize, run: &dyn Fn() -> Result<PreprocessedEncoderInputs, TransformError>| {
                FAIL_TAKE_AFTER.with(|c| c.set(Some(n)));
                let _reset = ResetFailTake;
                run()
            };

        let mut bad_proc = LlavaNextProcessor::new();
        bad_proc.image_grid_pinpoints = vec![(336, 537_600)];
        let bad_img = DynamicImage::ImageRgb8(gradient(64, 128, 3));
        let want_537600 = "Shape error: LLaVA-NeXT canvas (336x537600) needs 541900800 bytes, above the 536870912 bytes decoder limit";
        let err_pinpoint = bad_proc
            .preprocess_wire(&[&bad_img], EncoderDtype::BFloat16)
            .unwrap()
            .expect_err("oversized pinpoint must fail");
        assert!(matches!(err_pinpoint, TransformError::ShapeError(_)));
        assert_eq!(err_pinpoint.to_string(), want_537600);

        let err_doubly_faulty = with_fail_take_after(0, &|| {
            bad_proc
                .preprocess_wire(&[&bad_img], EncoderDtype::BFloat16)
                .unwrap()
        })
        .expect_err("oversized pinpoint must fail with ShapeError before any reservation");
        assert!(matches!(err_doubly_faulty, TransformError::ShapeError(_)));
        assert_eq!(err_doubly_faulty.to_string(), want_537600);

        let proc = LlavaNextProcessor::new();
        let expect_placed = proc.takes_patch_formula(EncoderDtype::BFloat16);
        assert_eq!(expect_placed, host_f32_formula_runs());
        if !expect_placed {
            assert!(
                proc.base.transforms.patch_formula.is_none(),
                "without host AVX2, patch_formula must decline"
            );
            return;
        }

        {
            let formula = proc.base.transforms.patch_formula.as_ref().unwrap();
            let bad_batch = NextDirectBatch {
                side: 336,
                max_patches: 5,
                plans: vec![NextCanvasPlan {
                    target: (13_378, 13_378),
                    grid: (2, 2),
                }],
                feature_token_counts: vec![1],
            };
            let direct_err = proc
                .write_direct_placed_bf16(&[&bad_img], bad_batch, formula)
                .expect_err("write_direct_placed_bf16 must check plan.target");
            assert!(matches!(direct_err, TransformError::ShapeError(_)));
            assert_eq!(
                direct_err.to_string(),
                "Shape error: LLaVA-NeXT canvas (13378x13378) needs 536912652 bytes, above the 536870912 bytes decoder limit"
            );

            let bilinear_proc = LlavaNextProcessor::from_configs(
                &serde_json::json!({
                    "image_grid_pinpoints": [[336, 672], [672, 336], [672, 672]]
                }),
                &PreProcessorConfig::from_json(
                    r#"{"crop_size":{"height":336,"width":336},"size":{"shortest_edge":336},"resample":2}"#,
                )
                .unwrap(),
            );
            assert_eq!(
                bilinear_proc.image_grid_pinpoints,
                vec![(672, 336), (336, 672), (672, 672)]
            );
            assert_eq!(
                bilinear_proc.select_best_resolution((1024, 768)),
                (672, 672)
            );
            assert_eq!(bilinear_proc.select_best_resolution((500, 500)), (672, 672));
            let cases: &[(&str, &LlavaNextProcessor, (u32, u32), &str)] = &[
                (
                    "letterbox_bicubic",
                    &proc,
                    (1024, 768),
                    "cannot reserve LLaVA-NeXT canvas:",
                ),
                (
                    "pillarbox_bicubic",
                    &proc,
                    (480, 640),
                    "cannot reserve LLaVA-NeXT resize:",
                ),
                (
                    "letterbox_bilinear",
                    &bilinear_proc,
                    (1024, 768),
                    "cannot reserve LLaVA-NeXT resize:",
                ),
                (
                    "exact_fit_bilinear",
                    &bilinear_proc,
                    (500, 500),
                    "cannot reserve LLaVA-NeXT canvas:",
                ),
            ];
            for &(label, p, (w, h), want_prefix) in cases {
                let img = DynamicImage::ImageRgb8(gradient(w, h, (w + h) as usize));
                let err = with_fail_take_after(2, &|| {
                    p.preprocess_wire(&[&img], EncoderDtype::BFloat16).unwrap()
                })
                .expect_err("forced third reservation failure must return ReserveRefused");
                assert!(
                    matches!(&err, TransformError::ReserveRefused(msg) if msg.starts_with(want_prefix)),
                    "{label}: expected ReserveRefused starting with {want_prefix:?}, got {err:?}"
                );
            }
        }
    }

    #[test]
    fn llava_next_placed_bf16_composes_with_fma_only_f32_mul_add_refusal_norm() {
        use crate::{
            pixel_convert::{patch_grid_probe, F32PatchFormula},
            test_support::assert_same_bytes,
        };

        let std_val = 1.0_f64 / 255.0;
        let fma_table: [[f32; 256]; 3] = [std::array::from_fn(|b| {
            let rescaled = (b as f64 / 255.0) as f32;
            let centred = (f64::from(rescaled) - 0.5) as f32;
            (f64::from(centred) * 255.0) as f32
        }); 3];
        assert_eq!(
            fma_table[0][128].to_bits(),
            0x3f00_007f,
            "FMA-only table byte 128 must carry 0x3f00_007f"
        );
        let fma_levels = fma_table.map(|ch| ch.map(f32::to_le_bytes));
        let sep_slope = (2.0_f64.powi(-30) / std_val) as f32;
        let sep_intercept = (-0.5_f64 / std_val) as f32;
        let sep_levels: [[[u8; 4]; 256]; 3] =
            [std::array::from_fn(|b| ((((b as u32) * 0x0101_0101) >> 2) + 1) as f32)
                .map(|u| (u * sep_slope + sep_intercept).to_le_bytes()); 3];
        assert_eq!(sep_levels[0][128], 0x3f00_0000_u32.to_le_bytes());

        #[cfg(target_arch = "x86_64")]
        {
            // `affine_dispatch!` runs runtime AVX2+FMA iff AVX2+FMA are detected without static AVX2.
            let has_runtime_fma = host_f32_formula_runs()
                && std::arch::is_x86_feature_detected!("fma")
                && !cfg!(target_feature = "avx2");
            if has_runtime_fma {
                let f32_formula = F32PatchFormula::reproducing([0.5; 3], [std_val; 3], &fma_levels)
                    .expect("runtime AVX2+FMA host must accept FMA-only f32 table");
                assert!(
                    f32_formula.mul_add_params().is_none(),
                    "FMA-only f32 table must refuse mul_add_params"
                );
            } else {
                assert!(
                    F32PatchFormula::reproducing([0.5; 3], [std_val; 3], &fma_levels).is_none(),
                    "static-AVX2 or non-FMA build must decline FMA-only f32 table"
                );
                if host_f32_formula_runs() {
                    let sep_formula =
                        F32PatchFormula::reproducing([0.5; 3], [std_val; 3], &sep_levels).expect(
                            "static-AVX2 / no-FMA AVX2 host must accept separate-rounding table",
                        );
                    assert!(
                        sep_formula.mul_add_params().is_some(),
                        "separate-rounding table must accept mul_add_params"
                    );
                } else {
                    assert!(
                        F32PatchFormula::reproducing([0.5; 3], [std_val; 3], &sep_levels).is_none(),
                        "without host AVX2, separate-rounding f32 table must decline"
                    );
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            assert!(
                F32PatchFormula::reproducing([0.5; 3], [std_val; 3], &fma_levels).is_none(),
                "non-x86 target must decline FMA-only f32 table"
            );
            assert!(
                F32PatchFormula::reproducing([0.5; 3], [std_val; 3], &sep_levels).is_none(),
                "non-x86 target must decline separate-rounding f32 table"
            );
        }

        let mut proc = LlavaNextProcessor::from_configs(
            &serde_json::json!({
                "image_grid_pinpoints": [[336, 672], [672, 672]]
            }),
            &PreProcessorConfig::from_json(&format!(
                r#"{{"crop_size":{{"height":336,"width":336}},"size":{{"shortest_edge":336}},"image_mean":[0.5,0.5,0.5],"image_std":[{std_val},{std_val},{std_val}],"resample":3}}"#
            ))
            .unwrap(),
        );
        assert_eq!(proc.image_grid_pinpoints, vec![(672, 336), (672, 672)]);
        assert_eq!(proc.select_best_resolution((256, 256)), (672, 336));
        assert_eq!(proc.select_best_resolution((640, 480)), (672, 672));
        // Install the exact FMA-only table (`table[0][128] == 0x3f00_007f`) on the processor.
        let fma_norm = PixelNorm {
            scale: 1.0 / 255.0,
            offset: [0.5; 3],
            divisor: [std_val as f32; 3],
            channel_block: 1,
        };
        proc.base.transforms.norm = fma_norm;
        proc.base.transforms.table = fma_table;
        proc.base.transforms.patch_formula = PatchFormula::of_table(&fma_table, &fma_norm);
        let proc = proc.with_formula_side();
        assert_eq!(
            proc.base.transforms.table[0][128].to_bits(),
            0x3f00_007f,
            "processor fixture must carry FMA-only byte-128 level 0x3f00_007f"
        );

        let expect_bf16_placed = host_f32_formula_runs();
        assert_eq!(
            proc.takes_patch_formula(EncoderDtype::BFloat16),
            expect_bf16_placed,
            "placed bf16 road must follow host AVX2 support, not F32PatchFormula::mul_add_params"
        );
        assert!(
            !proc.takes_patch_formula(EncoderDtype::Float32),
            "float32 must never enter placed bf16 patch formula road"
        );

        for &(label, w, h, expect_reuse) in &[
            ("overview_reuse_256", 256u32, 256u32, true),
            ("letterbox_640x480", 640, 480, false),
        ] {
            let mut rgb = gradient(w, h, (w + h) as usize);
            rgb.put_pixel(0, 0, Rgb([128, 128, 128]));
            let img = DynamicImage::ImageRgb8(rgb);
            for dtype in [EncoderDtype::BFloat16, EncoderDtype::Float32] {
                let _ = take_wire_road_counts();
                let bc_before = patch_grid_probe::f32_broadcast_count();
                let got = on_caller(|| {
                    proc.preprocess_wire(&[&img], dtype)
                        .expect("float wire must return Some")
                        .expect("wire ok")
                        .encoder_input
                        .into_bytes_as(dtype)
                        .expect("wire bytes")
                });
                let counts = take_wire_road_counts();
                let bc_hits = patch_grid_probe::f32_broadcast_count() - bc_before;
                let want = proc
                    .preprocess(&[&img])
                    .expect("preprocess ok")
                    .encoder_input
                    .into_bytes_as(dtype)
                    .expect("tensor bytes");
                assert_same_bytes(&got, &want, &format!("composition {label} {dtype}"));
                assert_eq!(
                    bc_hits, 0,
                    "{label} {dtype}: LLaVA-NeXT must never call MoonViT f32 broadcast grid"
                );
                if dtype == EncoderDtype::BFloat16 {
                    assert_eq!(
                        counts.next_placed_grid,
                        usize::from(expect_bf16_placed),
                        "{label} bf16 placed road count"
                    );
                    assert_eq!(
                        counts.next_overview_reuse,
                        usize::from(expect_bf16_placed && expect_reuse),
                        "{label} bf16 overview reuse count"
                    );
                } else {
                    assert_eq!(
                        counts.next_placed_grid, 0,
                        "{label} f32 must stay off placed bf16 road"
                    );
                }
            }
        }
    }
}
