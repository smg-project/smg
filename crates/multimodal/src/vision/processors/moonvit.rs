//! Shared MoonViT preprocessing core for the Kimi vision family; it resizes, then zero-pads to the
//! alignment factor, because the model was trained on zero-padded images.

use std::{borrow::Cow, cell::Cell, collections::TryReserveError, iter::repeat_n, sync::OnceLock};

use image::{DynamicImage, GenericImageView};

use super::glm53_flash::splits_short_rows;
use crate::{
    buffer_pool,
    encoder_inputs::{f32_to_bf16_bits, f32_to_f16_bits, EncoderDtype, EncoderInput, PixelNorm},
    pixel_convert::{F16Formula, F32PatchFormula, PatchGrid, StripWriter, WireWriter},
    vision::{
        preprocessor_config::PreProcessorConfig,
        processor::{ModelSpecificValue, PreprocessedEncoderInputs},
        rgb_runs::{self, RgbSplitter},
        scratch,
        transforms::{self, TransformError, TransparentBg, TransparentBgFillStage},
    },
};

#[derive(Debug, Clone, Copy)]
pub(crate) struct MoonVitParams {
    pub patch_size: usize,
    pub merge_size: usize,
    pub in_patch_limit: usize,
    pub patch_limit_on_one_side: usize,
    pub mean: [f64; 3],
    pub std: [f64; 3],
}

impl MoonVitParams {
    #[inline]
    pub(crate) fn factor(&self) -> usize {
        self.patch_size * self.merge_size
    }

    /// K2.5 and K3 ship different `in_patch_limit` values, which silently caps resolution if the
    /// defaults win.
    pub(crate) fn resolved(self, config: &PreProcessorConfig) -> Self {
        Self {
            // A zero patch or merge size would divide by zero downstream.
            patch_size: config.get_patch_size(self.patch_size).max(1),
            merge_size: config.merge_size.unwrap_or(self.merge_size).max(1),
            in_patch_limit: config
                .get_extra::<usize>("in_patch_limit")
                .unwrap_or(self.in_patch_limit)
                .max(1),
            patch_limit_on_one_side: config
                .get_extra::<usize>("patch_limit_on_one_side")
                .unwrap_or(self.patch_limit_on_one_side)
                .max(1),
            mean: if config.image_mean.is_some() {
                config.get_image_mean()
            } else {
                self.mean
            },
            std: if config.image_std.is_some() {
                config.get_image_std()
            } else {
                self.std
            },
        }
    }

    /// Compute resize dimensions and padding, matching HF `navit_resize_image`.
    pub(crate) fn compute_resize_config(&self, width: usize, height: usize) -> ResizeConfig {
        let ps = self.patch_size;
        let patches_w = (width / ps).max(1) as f64;
        let patches_h = (height / ps).max(1) as f64;

        let s1 = (self.in_patch_limit as f64 / (patches_w * patches_h)).sqrt();
        let s2 = (self.patch_limit_on_one_side * ps) as f64 / width as f64;
        let s3 = (self.patch_limit_on_one_side * ps) as f64 / height as f64;
        let scale = f64::min(1.0, f64::min(s1, f64::min(s2, s3)));

        let new_w = ((width as f64 * scale) as usize).max(1);
        let new_h = ((height as f64 * scale) as usize).max(1);
        let new_w = new_w.min(self.patch_limit_on_one_side * ps);
        let new_h = new_h.min(self.patch_limit_on_one_side * ps);

        let factor = self.factor();
        let pad_width = (factor - new_w % factor) % factor;
        let pad_height = (factor - new_h % factor) % factor;

        let token_height = (new_h + pad_height) / factor;
        let token_width = (new_w + pad_width) / factor;
        let num_tokens = token_height * token_width;

        ResizeConfig {
            new_width: new_w,
            new_height: new_h,
            pad_width,
            pad_height,
            num_tokens,
        }
    }
}

pub(crate) struct ResizeConfig {
    pub new_width: usize,
    pub new_height: usize,
    pub pad_width: usize,
    pub pad_height: usize,
    pub num_tokens: usize,
}

/// Mirrors the reference `normalize`, which stores `f32` after each of three steps with double
/// operands; a fused multiply-add rounds once and flips bf16 roundings.
fn normalized_levels(mean: &[f64; 3], std: &[f64; 3]) -> [[f32; 256]; 3] {
    std::array::from_fn(|channel| {
        let std_inv = 1.0 / std[channel];
        std::array::from_fn(|level| {
            let rescaled = (level as f64 / 255.0) as f32;
            let centred = (f64::from(rescaled) - mean[channel]) as f32;
            (f64::from(centred) * std_inv) as f32
        })
    })
}

/// The resize must be Pillow's fixed-point bicubic to match the reference; with an after-resize
/// background the order matters, as the chessboard is painted at the target resolution.
fn append_patches(
    image: &DynamicImage,
    cfg: &ResizeConfig,
    patch_size: usize,
    transparent_bg: Option<TransparentBg>,
    write: impl FnOnce(&[u8], (usize, usize), (usize, usize)),
) -> Result<(), TransformError> {
    let bg = transparent_bg.filter(|_| image.color().has_alpha());

    // Alpha must survive the resample when the background is painted after the resize.
    let pre_flattened = match bg {
        Some(b) if b.stage == TransparentBgFillStage::BeforeResize => Some(
            DynamicImage::ImageRgb8(transforms::fill_transparent_bg(image, b.config)),
        ),
        Some(_) => None,
        None if image.color().has_alpha() => Some(DynamicImage::ImageRgb8(image.to_rgb8())),
        None => None,
    };
    let source = pre_flattened.as_ref().unwrap_or(image);

    let after_resize = bg.is_some_and(|b| b.stage == TransparentBgFillStage::AfterResize);
    let (new_w, new_h) = (cfg.new_width as u32, cfg.new_height as u32);
    let resized = if source.dimensions() == (new_w, new_h) {
        None
    } else if after_resize {
        Some(DynamicImage::ImageRgba8(
            transforms::resize_bicubic_pil_rgba(source, new_w, new_h),
        ))
    } else {
        let (width, height, rgb) = transforms::rgb_bytes(source);
        Some(DynamicImage::ImageRgb8(transforms::resize_bicubic_pil_rgb(
            &rgb,
            width as u32,
            height as u32,
            new_w,
            new_h,
        )?))
    };
    let resized = resized.as_ref().unwrap_or(source);

    let post_filled = bg
        .filter(|_| after_resize)
        .map(|b| transforms::fill_transparent_bg(resized, b.config));
    let (img_w, img_h, raw): (usize, usize, Cow<'_, [u8]>) = match &post_filled {
        Some(rgb) => (
            rgb.width() as usize,
            rgb.height() as usize,
            Cow::Borrowed(rgb.as_raw().as_slice()),
        ),
        None => transforms::rgb_bytes(resized),
    };
    let grid = (
        (cfg.new_width + cfg.pad_width) / patch_size,
        (cfg.new_height + cfg.pad_height) / patch_size,
    );
    write(&raw, (img_w, img_h), grid);
    Ok(())
}

fn write_patches(
    rgb: &[u8],
    (image_w, image_h): (usize, usize),
    (grid_w, grid_h): (usize, usize),
    patch: usize,
    levels: &[[f32; 256]; 3],
    out: &mut Vec<f32>,
) {
    let (pixels, _) = rgb.as_chunks::<3>();
    for top in (0..grid_h * patch).step_by(patch) {
        for left in (0..grid_w * patch).step_by(patch) {
            let inside = image_w.saturating_sub(left).min(patch);
            for (channel, table) in levels.iter().enumerate() {
                for y in top..top + patch {
                    let row = if y < image_h && inside > 0 {
                        &pixels[y * image_w + left..][..inside]
                    } else {
                        &[]
                    };
                    out.extend(row.iter().map(|pixel| table[usize::from(pixel[channel])]));
                    out.extend(repeat_n(table[0], patch - row.len()));
                }
            }
        }
    }
}

/// Kept out of line so the caller's state does not move these loops' registers.
#[inline(never)]
fn write_wire_patches<const N: usize>(
    rgb: &[u8],
    (image_w, image_h): (usize, usize),
    (grid_w, grid_h): (usize, usize),
    patch: usize,
    levels: &[[[u8; N]; 256]; 3],
    cells: &mut [[u8; N]],
) {
    let (image, _) = rgb.as_chunks::<3>();
    let mut written = 0;
    for top in (0..grid_h * patch).step_by(patch) {
        for left in (0..grid_w * patch).step_by(patch) {
            let inside = image_w.saturating_sub(left).min(patch);
            for (channel, table) in levels.iter().enumerate() {
                for y in top..top + patch {
                    let pixels = if y < image_h && inside > 0 {
                        &image[y * image_w + left..][..inside]
                    } else {
                        &[]
                    };
                    let row = &mut cells[written..written + patch];
                    if let (Ok(full), Ok(pixels)) = (
                        <&mut [[u8; N]; 14]>::try_from(&mut *row),
                        <&[[u8; 3]; 14]>::try_from(pixels),
                    ) {
                        for (cell, pixel) in full.iter_mut().zip(pixels) {
                            *cell = table[usize::from(pixel[channel])];
                        }
                    } else {
                        for (cell, pixel) in row.iter_mut().zip(pixels) {
                            *cell = table[usize::from(pixel[channel])];
                        }
                        row[pixels.len()..].fill(table[0]);
                    }
                    written += patch;
                }
            }
        }
    }
}

type WireLevels = [[[u8; 2]; 256]; 3];

const BFLOAT16: bool = true;
const FLOAT16: bool = false;

fn on_wire<const BF16: bool>(levels: [[f32; 256]; 3]) -> WireLevels {
    let narrow = |level: f32| {
        if BF16 {
            f32_to_bf16_bits(level)
        } else {
            f32_to_f16_bits(level)
        }
    };
    levels.map(|channel| channel.map(|level| narrow(level).to_le_bytes()))
}

enum PatchRoad {
    Planes(WireWriter),
    Gathered(WireWriter),
    Tables,
}

impl PatchRoad {
    fn uses_planes(patch: usize) -> bool {
        splits_short_rows(patch) && patch <= PLANES_PATCH_MAX
    }

    fn of(formula: Option<WireWriter>, patch: usize) -> Self {
        Self::chosen(formula, patch, splits_short_rows(patch))
    }

    fn chosen(formula: Option<WireWriter>, patch: usize, short_rows: bool) -> Self {
        match formula {
            Some(formula) if short_rows && patch <= PLANES_PATCH_MAX => Self::Planes(formula),
            Some(formula) => Self::Gathered(formula),
            None => Self::Tables,
        }
    }
}

const PLANES_PATCH_MAX: usize = rgb_runs::WHOLE_RUN - 1;

const PLANE_STEP: usize = 16;

/// Writer driving both per-channel plane runs and bottom partial-row gathers from one pad source.
trait PatchPlanesWriter<const N: usize>: StripWriter {
    fn pad(&self) -> [[u8; N]; 3];
    fn write_below(&self, dst: &mut [u8], rgb: &[u8], layout: &PatchGrid) -> bool;
}

impl PatchPlanesWriter<2> for WireWriter {
    #[inline(always)]
    fn pad(&self) -> [[u8; 2]; 3] {
        self.pad_half()
    }

    #[inline(always)]
    fn write_below(&self, dst: &mut [u8], rgb: &[u8], layout: &PatchGrid) -> bool {
        self.write_patches(dst, rgb, layout)
    }
}

struct F16PlanesWriter(F16Formula, [[u8; 2]; 3]);

impl StripWriter for F16PlanesWriter {
    #[inline(always)]
    fn element_size(&self) -> usize {
        self.0.element_size()
    }

    #[inline(always)]
    fn write_run(&self, dst: &mut [u8], src: &[u8], channel: usize) {
        self.0.write_run(dst, src, channel);
    }
}

impl PatchPlanesWriter<2> for F16PlanesWriter {
    #[inline(always)]
    fn pad(&self) -> [[u8; 2]; 3] {
        self.1
    }

    #[inline(always)]
    fn write_below(&self, dst: &mut [u8], rgb: &[u8], layout: &PatchGrid) -> bool {
        self.0.write_patches(dst, rgb, layout, self.1);
        true
    }
}

impl StripWriter for F32PatchFormula {
    #[inline(always)]
    fn element_size(&self) -> usize {
        4
    }

    #[inline(always)]
    fn write_run(&self, dst: &mut [u8], src: &[u8], channel: usize) {
        #[cfg(target_arch = "x86_64")]
        F32PatchFormula::write_run(self, dst, src, channel);
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (dst, src, channel);
            match *self {}
        }
    }
}

impl PatchPlanesWriter<4> for F32PatchFormula {
    #[inline(always)]
    fn pad(&self) -> [[u8; 4]; 3] {
        F32PatchFormula::pad(self)
    }

    #[inline(always)]
    fn write_below(&self, dst: &mut [u8], rgb: &[u8], layout: &PatchGrid) -> bool {
        self.write_patches(dst, rgb, layout);
        true
    }
}

/// Words past a run land on later cells of `dst`, which are written afterwards; returns `false`
/// when the rows below were not written and the caller must rewrite them.
#[inline(never)]
fn write_patch_planes<const N: usize, W: PatchPlanesWriter<N>>(
    dst: &mut [u8],
    rgb: &[u8],
    layout: &PatchGrid,
    formula: &W,
) -> bool {
    assert_eq!(
        formula.element_size(),
        N,
        "writer element size must match plane cell width"
    );
    let pad = formula.pad();
    let PatchGrid {
        image: (image_w, image_h),
        grid: (grid_w, grid_h),
        patch,
    } = *layout;
    debug_assert!(
        splits_short_rows(patch) && patch <= PLANES_PATCH_MAX,
        "a patch of {patch}: the planes road takes the short-row split's sides"
    );
    debug_assert_eq!(dst.len(), grid_w * grid_h * 3 * patch * patch * N);
    let plane = patch * patch;
    let full = (image_h / patch).min(grid_h);
    // Three planes, and the bytes a run of the last reads past it.
    let mut scratch = [0u8; 3 * PLANES_PATCH_MAX * PLANES_PATCH_MAX + PLANE_STEP - 1];
    let splitter = RgbSplitter::detect();
    let run = plane.next_multiple_of(PLANE_STEP);
    let corners = (0..full).flat_map(|row| (0..grid_w).map(move |column| (row, column)));
    for (index, (row, column)) in corners.enumerate() {
        let left = column * patch;
        let inside = image_w.saturating_sub(left).min(patch);
        if inside == 0 {
            for (channel, pad) in pad.into_iter().enumerate() {
                let at = (3 * index + channel) * plane;
                dst[N * at..N * (at + plane)]
                    .as_chunks_mut::<N>()
                    .0
                    .fill(pad);
            }
            continue;
        }
        let (red, rest) = scratch[..3 * plane].split_at_mut(plane);
        let (green, blue) = rest.split_at_mut(plane);
        let first = row * patch * image_w + left;
        if inside == patch {
            splitter.split_rows_short(&rgb[first * 3..], image_w, red, green, blue, patch);
        } else {
            for plane in [&mut *red, &mut *green, &mut *blue] {
                plane.fill(0);
            }
            for patch_y in 0..patch {
                let start = (first + patch_y * image_w) * 3;
                let at = patch_y * patch;
                splitter.split(
                    &rgb[start..start + inside * 3],
                    &mut red[at..at + inside],
                    &mut green[at..at + inside],
                    &mut blue[at..at + inside],
                );
            }
        }
        for channel in 0..3 {
            let at = (3 * index + channel) * plane;
            let cells = if N * (at + run) <= dst.len() {
                run
            } else {
                plane
            };
            let source = &scratch[channel * plane..channel * plane + cells];
            formula.write_run(&mut dst[N * at..N * (at + cells)], source, channel);
        }
    }
    // The patch rows below, after the planes' runs that reach into them.
    full == grid_h || {
        let below = PatchGrid {
            image: (image_w, image_h - full * patch),
            grid: (grid_w, grid_h - full),
            patch,
        };
        let cells = &mut dst[N * full * grid_w * 3 * plane..];
        formula.write_below(cells, &rgb[full * patch * image_w * 3..], &below)
    }
}

type F16RoadKey = [[u64; 3]; 2];

/// Validated `float16` wire formula decided once at processor construction.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MoonVitF16Road(Option<(F16RoadKey, F16Formula, [[u8; 2]; 3])>);

impl MoonVitF16Road {
    fn key(params: &MoonVitParams) -> F16RoadKey {
        [params.mean, params.std].map(|a| a.map(f64::to_bits))
    }

    /// Validates `params`'s `float16` formula once against its wire levels.
    pub(crate) fn for_params(params: &MoonVitParams) -> Self {
        let norm = wire_norm(params);
        let levels = on_wire::<FLOAT16>(normalized_levels(&params.mean, &params.std));
        if levels != on_wire::<FLOAT16>(norm.table_f32()) {
            return Self(None);
        }
        let pad = [levels[0][0], levels[1][0], levels[2][0]];
        let key = Self::key(params);
        Self(F16Formula::reproducing(&norm, &levels).map(|formula| (key, formula, pad)))
    }

    /// Returns the validated formula when `params`'s normalization matches this road's key.
    fn formula_for(self, params: &MoonVitParams) -> Option<(F16Formula, [[u8; 2]; 3])> {
        self.0
            .and_then(|(key, formula, pad)| (key == Self::key(params)).then_some((formula, pad)))
    }

    #[cfg(test)]
    pub(crate) fn is_formula(self) -> bool {
        self.0.is_some()
    }
}

#[inline(always)]
fn write_formula_image_wire<const N: usize, W: PatchPlanesWriter<N>>(
    cells: &mut [u8],
    rgb: &[u8],
    layout: &PatchGrid,
    writer: &W,
    use_planes: bool,
    fallback: impl FnOnce(&mut [u8], &[u8], &PatchGrid),
) {
    let by_planes = use_planes
        && layout.image.1 >= layout.patch
        && write_patch_planes(cells, rgb, layout, writer);
    if !by_planes {
        fallback(cells, rgb, layout);
    }
}

/// Out-of-line `float16` wire writer using a verified [`F16Formula`].
#[inline(never)]
fn preprocess_float16_wire(
    params: MoonVitParams,
    images: &[&DynamicImage],
    transparent_bg: Option<TransparentBg>,
    formula: F16Formula,
    pad: [[u8; 2]; 3],
) -> Result<PreprocessedEncoderInputs, TransformError> {
    let norm = wire_norm(&params);
    let patch = params.patch_size;
    let use_planes = PatchRoad::uses_planes(patch);
    let written = Cell::new(0);
    batch(
        params,
        images,
        transparent_bg,
        |elements| buffer_pool::try_take(elements.saturating_mul(2)).map_err(refused),
        |wire: &mut Vec<u8>, rgb, size, grid: (usize, usize)| {
            let elements = grid.0 * grid.1 * 3 * patch * patch;
            let cells = &mut wire[2 * written.get()..][..2 * elements];
            let layout = PatchGrid {
                image: size,
                grid,
                patch,
            };
            let writer = F16PlanesWriter(formula, pad);
            write_formula_image_wire(cells, rgb, &layout, &writer, use_planes, |c, r, l| {
                formula.write_patches(c, r, l, pad);
            });
            written.set(written.get() + elements);
        },
        |wire, total_patches| {
            let wire = covered(wire, 2 * written.get())?;
            EncoderInput::wire(
                wire,
                EncoderDtype::Float16,
                vec![total_patches, 3, patch, patch],
                norm,
            )
            .map_err(TransformError::ShapeError)
        },
    )
}

/// Run the full MoonViT pipeline over a batch of images.
pub(crate) fn preprocess(
    params: MoonVitParams,
    images: &[&DynamicImage],
    transparent_bg: Option<TransparentBg>,
) -> Result<PreprocessedEncoderInputs, TransformError> {
    let levels = normalized_levels(&params.mean, &params.std);
    batch(
        params,
        images,
        transparent_bg,
        |elements| {
            // Written out instead of `scratch::try_take_f32_cap`: mapping its result costs the
            // writer about 1 % more instructions.
            let mut out = scratch::take_kept_f32(elements);
            out.try_reserve(elements).map_err(refused)?;
            Ok(out)
        },
        |out, rgb, size, grid| write_patches(rgb, size, grid, params.patch_size, &levels, out),
        |patches, total_patches| {
            ndarray::Array4::from_shape_vec(
                (total_patches, 3, params.patch_size, params.patch_size),
                patches,
            )
            .map(EncoderInput::from)
            .map_err(|e| {
                TransformError::ShapeError(format!(
                    "Failed to create encoder_input [{total_patches}, 3, {}, {}]: {e}",
                    params.patch_size, params.patch_size
                ))
            })
        },
    )
}

fn wire_norm(params: &MoonVitParams) -> PixelNorm {
    PixelNorm {
        scale: 1.0,
        offset: params.mean.map(|mean| mean as f32 * 255.0),
        divisor: params.std.map(|std| std as f32 * 255.0),
        channel_block: params.patch_size * params.patch_size,
    }
}

/// A narrow wire is written only when every level matches its norm's; returns `None` otherwise,
/// leaving the caller the float tensor, and `None` for a byte wire.
pub(crate) fn preprocess_wire(
    params: MoonVitParams,
    images: &[&DynamicImage],
    transparent_bg: Option<TransparentBg>,
    dtype: EncoderDtype,
    f32_road: &MoonVitF32Road,
    f16_road: MoonVitF16Road,
) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
    let on_wire: fn([[f32; 256]; 3]) -> WireLevels = match dtype {
        EncoderDtype::BFloat16 => on_wire::<BFLOAT16>,
        EncoderDtype::Float16 => {
            if let Some((formula, pad)) = f16_road.formula_for(&params) {
                return Some(preprocess_float16_wire(
                    params,
                    images,
                    transparent_bg,
                    formula,
                    pad,
                ));
            }
            on_wire::<FLOAT16>
        }
        EncoderDtype::Float32 => {
            return Some(preprocess_float32_wire(
                params,
                images,
                transparent_bg,
                f32_road,
            ));
        }
        EncoderDtype::Uint8 => return None,
    };
    let norm = wire_norm(&params);
    let levels = on_wire(normalized_levels(&params.mean, &params.std));
    if levels != on_wire(norm.table_f32()) {
        return None;
    }
    let patch = params.patch_size;
    let road = PatchRoad::of(WireWriter::for_patches(&norm, dtype), patch);
    let written = Cell::new(0);
    Some(batch(
        params,
        images,
        transparent_bg,
        // A buffer of the pool: its bytes are a previous request's until the
        // patches cover it, and `covered` refuses it otherwise.
        |elements| buffer_pool::try_take(elements.saturating_mul(2)).map_err(refused),
        |wire: &mut Vec<u8>, rgb, size, grid: (usize, usize)| {
            let elements = grid.0 * grid.1 * 3 * patch * patch;
            let cells = &mut wire[2 * written.get()..][..2 * elements];
            let layout = PatchGrid {
                image: size,
                grid,
                patch,
            };
            write_image_wire(cells, rgb, &layout, &road, &levels);
            written.set(written.get() + elements);
        },
        |wire, total_patches| {
            let wire = covered(wire, 2 * written.get())?;
            EncoderInput::wire(wire, dtype, vec![total_patches, 3, patch, patch], norm)
                .map_err(TransformError::ShapeError)
        },
    ))
}

#[inline]
fn write_image_wire(
    cells: &mut [u8],
    rgb: &[u8],
    layout: &PatchGrid,
    road: &PatchRoad,
    levels: &WireLevels,
) {
    let PatchGrid {
        image: size,
        grid,
        patch,
    } = *layout;
    let by_formula = match road {
        PatchRoad::Planes(formula) if size.1 >= patch => {
            write_patch_planes(cells, rgb, layout, formula)
        }
        PatchRoad::Planes(formula) | PatchRoad::Gathered(formula) => {
            formula.write_patches(cells, rgb, layout)
        }
        PatchRoad::Tables => false,
    };
    if !by_formula {
        let (cells, _) = cells.as_chunks_mut::<2>();
        write_wire_patches(rgb, size, grid, patch, levels, cells);
    }
}

#[derive(Debug)]
enum PatchRoadF32 {
    Planes(F32PatchFormula),
    Gathered(F32PatchFormula),
    Tables,
}

type F32Levels = [[[u8; 4]; 256]; 3];
type F32RoadKey = ([[u64; 3]; 2], usize);

/// Lazy per-processor cache of `float32` wire road and level table; cloning resets.
#[derive(Default)]
pub(crate) struct MoonVitF32Road(OnceLock<(F32RoadKey, PatchRoadF32, F32Levels)>);

impl std::fmt::Debug for MoonVitF32Road {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MoonVitF32Road").finish_non_exhaustive()
    }
}

impl Clone for MoonVitF32Road {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl MoonVitF32Road {
    fn get_or_init(&self, params: &MoonVitParams) -> Option<(&PatchRoadF32, &F32Levels)> {
        let key = (
            [params.mean, params.std].map(|a| a.map(f64::to_bits)),
            params.patch_size,
        );
        let (cached, road, levels) = self.0.get_or_init(|| {
            #[cfg(test)]
            tests::F32_PROOF_CALLS.with(|c| c.set(c.get() + 1));
            let levels =
                normalized_levels(&params.mean, &params.std).map(|c| c.map(f32::to_le_bytes));
            let patch = params.patch_size;
            let road = match F32PatchFormula::reproducing(params.mean, params.std, &levels) {
                Some(formula) if PatchRoad::uses_planes(patch) => PatchRoadF32::Planes(formula),
                Some(formula) => PatchRoadF32::Gathered(formula),
                None => PatchRoadF32::Tables,
            };
            (key, road, levels)
        });
        (*cached == key).then_some((road, levels))
    }
}

#[cfg(target_arch = "x86_64")]
fn try_write_f32_fused_14(
    cells: &mut [u8],
    rgb: &[u8],
    layout: &PatchGrid,
    formula: &F32PatchFormula,
) -> bool {
    use crate::pixel_convert::avx2::write_f32_broadcast_patch_grid;

    const PATCH: usize = 14;
    const PLANE: usize = PATCH * PATCH;
    const PLANE_BYTES: usize = PLANE * 4;
    const PATCH_BYTES: usize = 3 * PLANE_BYTES;

    let PatchGrid {
        image: (image_w, image_h),
        grid: (grid_w, grid_h),
        patch,
    } = *layout;
    if patch != PATCH {
        return false;
    }
    let full_rows = (image_h / PATCH).min(grid_h);
    let full_cols = (image_w / PATCH).min(grid_w);
    if full_rows == 0 || full_cols == 0 {
        return false;
    }
    let Some((slope, intercept)) = formula.mul_add_params() else {
        return false;
    };
    assert_eq!(
        cells.len(),
        grid_w * grid_h * PATCH_BYTES,
        "moonvit f32 fused wire buffer length mismatch"
    );

    let full_band_bytes = full_rows * grid_w * PATCH_BYTES;
    if full_cols == grid_w {
        if !write_f32_broadcast_patch_grid::<PATCH, 1, false>(
            rgb,
            image_w,
            grid_w,
            0,
            &mut cells[..full_band_bytes],
            slope,
            intercept,
        ) {
            return false;
        }
    } else {
        let pad = formula.pad();
        let row_bytes_out = grid_w * PATCH_BYTES;
        let row_bytes_in = PATCH * image_w * 3;
        let mut row_ch = [[0u8; PATCH]; 3];
        for row in 0..full_rows {
            let row_dst = &mut cells[row * row_bytes_out..][..row_bytes_out];
            let row_rgb = &rgb[row * row_bytes_in..][..row_bytes_in];
            if !write_f32_broadcast_patch_grid::<PATCH, 1, false>(
                row_rgb,
                image_w,
                full_cols,
                0,
                &mut row_dst[..full_cols * PATCH_BYTES],
                slope,
                intercept,
            ) {
                return false;
            }
            for col in full_cols..grid_w {
                let left = col * PATCH;
                let inside = image_w.saturating_sub(left).min(PATCH);
                let col_dst = &mut row_dst[col * PATCH_BYTES..][..PATCH_BYTES];
                let (r_plane, rest) = col_dst.split_at_mut(PLANE_BYTES);
                let (g_plane, b_plane) = rest.split_at_mut(PLANE_BYTES);
                if inside == 0 {
                    for (plane_dst, pad_word) in [r_plane, g_plane, b_plane].into_iter().zip(pad) {
                        plane_dst.as_chunks_mut::<4>().0.fill(pad_word);
                    }
                    continue;
                }
                for dy in 0..PATCH {
                    let px = &row_rgb[(dy * image_w + left) * 3..][..inside * 3];
                    for (x, p) in px.as_chunks::<3>().0.iter().enumerate() {
                        row_ch[0][x] = p[0];
                        row_ch[1][x] = p[1];
                        row_ch[2][x] = p[2];
                    }
                    let off = dy * PATCH * 4;
                    for (ch, plane_dst) in [&mut *r_plane, &mut *g_plane, &mut *b_plane]
                        .into_iter()
                        .enumerate()
                    {
                        let dst_row = &mut plane_dst[off..off + PATCH * 4];
                        formula.write_run(&mut dst_row[..inside * 4], &row_ch[ch][..inside], ch);
                        dst_row[inside * 4..].as_chunks_mut::<4>().0.fill(pad[ch]);
                    }
                }
            }
        }
    }

    if full_rows < grid_h {
        let below = PatchGrid {
            image: (image_w, image_h - full_rows * PATCH),
            grid: (grid_w, grid_h - full_rows),
            patch: PATCH,
        };
        formula.write_patches(
            &mut cells[full_band_bytes..],
            &rgb[full_rows * PATCH * image_w * 3..],
            &below,
        );
    }
    true
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
fn try_write_f32_fused_14(_: &mut [u8], _: &[u8], _: &PatchGrid, _: &F32PatchFormula) -> bool {
    false
}

#[inline(always)]
fn write_f32_image_wire(
    cells: &mut [u8],
    rgb: &[u8],
    layout: &PatchGrid,
    road: &PatchRoadF32,
    levels: &F32Levels,
) {
    match road {
        PatchRoadF32::Planes(formula) => {
            if !try_write_f32_fused_14(cells, rgb, layout, formula) {
                write_formula_image_wire(cells, rgb, layout, formula, true, |c, r, l| {
                    formula.write_patches(c, r, l);
                });
            }
        }
        PatchRoadF32::Gathered(formula) => {
            formula.write_patches(cells, rgb, layout);
        }
        PatchRoadF32::Tables => {
            let (cells, _) = cells.as_chunks_mut::<4>();
            write_wire_patches(rgb, layout.image, layout.grid, layout.patch, levels, cells);
        }
    }
}

fn preprocess_float32_wire(
    params: MoonVitParams,
    images: &[&DynamicImage],
    transparent_bg: Option<TransparentBg>,
    f32_road: &MoonVitF32Road,
) -> Result<PreprocessedEncoderInputs, TransformError> {
    let (road, levels) = f32_road
        .get_or_init(&params)
        .ok_or_else(|| TransformError::ShapeError("MoonViT f32 road params mismatch".into()))?;
    let norm = wire_norm(&params);
    let patch = params.patch_size;
    let written = Cell::new(0);
    batch(
        params,
        images,
        transparent_bg,
        // A buffer of the pool: its bytes are a previous request's until the
        // patches cover it, and `covered` refuses it otherwise.
        |elements| buffer_pool::try_take(elements.saturating_mul(4)).map_err(refused),
        |wire: &mut Vec<u8>, rgb, size, grid: (usize, usize)| {
            let elements = grid.0 * grid.1 * 3 * patch * patch;
            let cells = &mut wire[4 * written.get()..][..4 * elements];
            let layout = PatchGrid {
                image: size,
                grid,
                patch,
            };
            write_f32_image_wire(cells, rgb, &layout, road, levels);
            written.set(written.get() + elements);
        },
        |wire, total_patches| {
            let wire = covered(wire, 4 * written.get())?;
            EncoderInput::wire(
                wire,
                EncoderDtype::Float32,
                vec![total_patches, 3, patch, patch],
                norm,
            )
            .map_err(TransformError::ShapeError)
        },
    )
}

/// Pool buffers hold a previous request's bytes until the patches cover every byte.
fn covered(wire: Vec<u8>, written: usize) -> Result<Vec<u8>, TransformError> {
    if written == wire.len() {
        Ok(wire)
    } else {
        Err(TransformError::ShapeError(format!(
            "MoonViT wire: {written} of {} bytes written",
            wire.len()
        )))
    }
}

fn refused(error: TryReserveError) -> TransformError {
    TransformError::ReserveRefused(format!("cannot reserve MoonViT patch output: {error}"))
}

fn batch<B>(
    params: MoonVitParams,
    images: &[&DynamicImage],
    transparent_bg: Option<TransparentBg>,
    take: impl FnOnce(usize) -> Result<B, TransformError>,
    mut write: impl FnMut(&mut B, &[u8], (usize, usize), (usize, usize)),
    wrap: impl FnOnce(B, usize) -> Result<EncoderInput, TransformError>,
) -> Result<PreprocessedEncoderInputs, TransformError> {
    TransformError::if_empty(images)?;

    let item_sizes: Vec<(u32, u32)> = images.iter().map(|img| img.dimensions()).collect();

    // A size `usize` cannot count saturates, here and where a wire widens it, and the take refuses
    // it.
    let patch_features = (3 * params.patch_size).saturating_mul(params.patch_size);
    let mut estimated_total = 0usize;
    for image in images {
        let (w, h) = image.dimensions();
        let cfg = params.compute_resize_config(w as usize, h as usize);
        let grid_h = (cfg.new_height + cfg.pad_height) / params.patch_size;
        let grid_w = (cfg.new_width + cfg.pad_width) / params.patch_size;
        estimated_total =
            estimated_total.saturating_add((grid_h * grid_w).saturating_mul(patch_features));
    }
    let mut all_patches = take(estimated_total)?;
    let mut patches_per_image: Vec<i64> = Vec::with_capacity(images.len());
    let mut grid_thw_data = Vec::with_capacity(images.len() * 3);
    let mut feature_token_counts = Vec::with_capacity(images.len());

    for image in images {
        let (w, h) = image.dimensions();
        let cfg = params.compute_resize_config(w as usize, h as usize);

        append_patches(
            image,
            &cfg,
            params.patch_size,
            transparent_bg,
            |rgb, size, grid| write(&mut all_patches, rgb, size, grid),
        )?;

        let padded_h = cfg.new_height + cfg.pad_height;
        let padded_w = cfg.new_width + cfg.pad_width;
        let grid_h = padded_h / params.patch_size;
        let grid_w = padded_w / params.patch_size;
        let grid_t = 1usize;

        grid_thw_data.push(grid_t as i64);
        grid_thw_data.push(grid_h as i64);
        grid_thw_data.push(grid_w as i64);

        let num_patches = grid_h * grid_w;
        feature_token_counts.push(cfg.num_tokens);

        patches_per_image.push(num_patches as i64);
    }

    let total_patches: usize = patches_per_image.iter().map(|&n| n as usize).sum();
    let encoder_input = wrap(all_patches, total_patches)?;

    Ok(
        PreprocessedEncoderInputs::new(encoder_input, feature_token_counts, item_sizes)
            .with_extra(
                "grid_thws",
                ModelSpecificValue::int_2d(grid_thw_data, images.len(), 3),
            )
            .with_extra(
                "patches_per_image",
                ModelSpecificValue::int_1d(patches_per_image),
            ),
    )
}

#[cfg(test)]
mod tests {
    use image::{Rgb, RgbImage};

    use super::*;
    use crate::{
        pixel_convert::patch_grid_probe,
        test_support::{assert_same_bytes, hex, lcg_bytes, lcg_rgb_image},
    };

    fn preprocess_wire(
        params: MoonVitParams,
        images: &[&DynamicImage],
        transparent_bg: Option<TransparentBg>,
        dtype: EncoderDtype,
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        super::preprocess_wire(
            params,
            images,
            transparent_bg,
            dtype,
            &MoonVitF32Road::default(),
            MoonVitF16Road::for_params(&params),
        )
    }

    fn reference_level(level: u8, mean: f64, std: f64) -> f32 {
        let rescaled = (f64::from(level) / 255.0) as f32;
        let centred = (f64::from(rescaled) - mean) as f32;
        (f64::from(centred) * (1.0 / std)) as f32
    }

    #[test]
    fn normalized_levels_carry_the_reference_bits() {
        let half = normalized_levels(&[0.5; 3], &[0.5; 3]);
        for (level, bits) in [
            (0, 0xbf80_0000),
            (1, 0xbf7d_fdfe),
            (2, 0xbf7b_fbfc),
            (3, 0xbf79_f9fa),
            (127, 0xbb80_8080),
            (128, 0x3b80_8100),
            (200, 0x3f11_9192),
            (254, 0x3f7d_fdfe),
            (255, 0x3f80_0000),
        ] {
            for (channel, table) in half.iter().enumerate() {
                assert_eq!(
                    table[level].to_bits(),
                    bits,
                    "level {level} channel {channel}"
                );
            }
        }

        let clip = normalized_levels(
            &[0.48145466, 0.4578275, 0.40821073],
            &[0.26862954, 0.26130258, 0.27577711],
        );
        for (level, bits) in [
            (0, [0xbfe5_68dc, 0xbfe0_44b8, 0xbfbd_77d7]),
            (1, [0xbfe3_8a80, 0xbfde_58f2, 0xbfbb_a5e1]),
            (2, [0xbfe1_ac23, 0xbfdc_6d2c, 0xbfb9_d3ea]),
            (3, [0xbfdf_cdc7, 0xbfda_8165, 0xbfb8_01f4]),
            (127, [0x3d7c_e09e, 0x3e1d_9533, 0x3ea6_c5e5]),
            (128, [0x3d9c_5626, 0x3e2c_f36d, 0x3eae_0dc3]),
            (200, [0x3f90_4f64, 0x3f9f_ee32, 0x3fae_90c9]),
            (254, [0x3ff5_36e5, 0x4003_d502, 0x4008_6d65]),
            (255, [0x3ff7_1542, 0x4004_cae5, 0x4009_5660]),
        ] {
            for (channel, (table, expected)) in clip.iter().zip(bits).enumerate() {
                assert_eq!(
                    table[level].to_bits(),
                    expected,
                    "level {level} channel {channel}"
                );
            }
        }
    }

    #[test]
    fn every_byte_level_normalizes_as_the_reference_does() {
        let params = MoonVitParams {
            patch_size: 14,
            merge_size: 2,
            in_patch_limit: 65536,
            patch_limit_on_one_side: 512,
            mean: [0.5; 3],
            std: [0.5; 3],
        };
        // 256 x 28: every level in every channel, under the patch budget, so
        // the resize is the identity; 24 columns of zero padding follow.
        let level_at = |x: usize, channel: usize| -> u8 {
            let x = x as u8;
            [x, 255 - x, x.wrapping_mul(7)][channel]
        };
        let image = DynamicImage::ImageRgb8(RgbImage::from_fn(256, 28, |x, _| {
            Rgb([
                level_at(x as usize, 0),
                level_at(x as usize, 1),
                level_at(x as usize, 2),
            ])
        }));

        let inputs = preprocess(params, &[&image], None).unwrap();

        let (grid_h, grid_w, patch) = (2, 20, 14);
        assert_eq!(
            inputs.encoder_input.shape(),
            &[grid_h * grid_w, 3, patch, patch]
        );
        let got = inputs.encoder_input_flat();
        let mut index = 0;
        for gh in 0..grid_h {
            for gw in 0..grid_w {
                for channel in 0..3 {
                    for py in 0..patch {
                        for px in 0..patch {
                            let x = gw * patch + px;
                            let level = if x < 256 { level_at(x, channel) } else { 0 };
                            let expected = reference_level(level, 0.5, 0.5);
                            assert_eq!(
                                got[index].to_bits(),
                                expected.to_bits(),
                                "patch ({gh}, {gw}) channel {channel} at ({px}, {py}): level {level}"
                            );
                            index += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(index, got.len());
    }

    fn generated_bytes(count: usize, seed: u32) -> Vec<u8> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 24) as u8
            })
            .collect()
    }

    fn digest_of(values: &[f32]) -> String {
        use sha2::{Digest, Sha256};

        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        hex(&Sha256::digest(&bytes))
    }

    fn params_with_a_budget_of_three_patches() -> MoonVitParams {
        MoonVitParams {
            patch_size: 14,
            merge_size: 2,
            in_patch_limit: 3,
            patch_limit_on_one_side: 512,
            mean: [0.5; 3],
            std: [0.5; 3],
        }
    }

    #[test]
    fn an_image_above_the_patch_budget_is_resized_as_the_reference_resizes_it() {
        let image = DynamicImage::ImageRgb8(
            RgbImage::from_raw(60, 40, generated_bytes(60 * 40 * 3, 7)).unwrap(),
        );

        let inputs = preprocess(params_with_a_budget_of_three_patches(), &[&image], None).unwrap();

        assert_eq!(inputs.encoder_input.shape(), &[8, 3, 14, 14]);
        let got = inputs.encoder_input_flat();
        for (index, bits) in [
            (0, 0xbeda_dada),
            (1, 0x3e0c_8c90),
            (17, 0x3e1c_9ca0),
            (500, 0x3e14_9498),
            (1000, 0x3e9a_9a9c),
            (4703, 0xbf80_0000),
        ] {
            assert_eq!(got[index].to_bits(), bits, "element {index}");
        }
        assert_eq!(
            digest_of(&got[..]),
            "2e7a80e6a16c2eeac525b208f17be6f3f508841d3dd322619ca2d6264b1b2283"
        );
    }

    #[test]
    fn an_alpha_image_resized_before_its_background_is_painted_matches_the_reference() {
        use crate::vision::transforms::{TransparentBgConfig, TransparentBgPattern};

        let mut rgba = generated_bytes(60 * 40 * 4, 11);
        for (index, pixel) in rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            match index % 60 {
                column if column < 10 => pixel[3] = 0,
                column if column >= 50 => pixel[3] = 255,
                _ => {}
            }
        }
        let image = DynamicImage::ImageRgba8(image::RgbaImage::from_raw(60, 40, rgba).unwrap());
        let chessboard = TransparentBg {
            config: TransparentBgConfig {
                pattern: TransparentBgPattern::Chessboard,
                chessboard_square_size: 8,
                chessboard_square_on_top_left: true,
                chessboard_white_value: 255,
                chessboard_gray_value: 180,
            },
            stage: TransparentBgFillStage::AfterResize,
        };

        let inputs = preprocess(
            params_with_a_budget_of_three_patches(),
            &[&image],
            Some(chessboard),
        )
        .unwrap();

        assert_eq!(inputs.encoder_input.shape(), &[8, 3, 14, 14]);
        let got = inputs.encoder_input_flat();
        for (index, bits) in [
            (0, 0x3f80_0000),
            (1, 0x3f80_0000),
            (17, 0x3f80_0000),
            (500, 0x3e24_a4a8),
            (1000, 0x3efe_ff00),
            (4703, 0xbf80_0000),
        ] {
            assert_eq!(got[index].to_bits(), bits, "element {index}");
        }
        assert_eq!(
            digest_of(&got[..]),
            "47e02f6a5305085afa077da8ab756e1380052bea0a4433ce584c1f1f7e972a50"
        );
    }

    #[test]
    fn write_patches_maps_each_channel_through_its_own_table_and_pads_with_its_zero() {
        let (image_w, image_h, patch) = (20, 16, 14);
        let rgb = generated_bytes(image_w * image_h * 3, 3);
        let levels: [[f32; 256]; 3] =
            std::array::from_fn(|c| std::array::from_fn(|level| (c * 1000 + level) as f32));
        let mut out = Vec::new();
        write_patches(&rgb, (image_w, image_h), (2, 2), patch, &levels, &mut out);
        assert_eq!(out.len(), 4 * 3 * patch * patch);
        let mut index = 0;
        for gh in 0..2 {
            for gw in 0..2 {
                for c in 0..3 {
                    for py in 0..patch {
                        for px in 0..patch {
                            let (x, y) = (gw * patch + px, gh * patch + py);
                            let level = if x < image_w && y < image_h {
                                rgb[(y * image_w + x) * 3 + c]
                            } else {
                                0
                            };
                            assert_eq!(
                                out[index].to_bits(),
                                levels[c][usize::from(level)].to_bits(),
                                "patch ({gh}, {gw}) channel {c} at ({px}, {py})"
                            );
                            index += 1;
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn the_one_pass_wire_is_the_float_tensors_write_in_every_float_dtype() {
        use crate::vision::transforms::{TransparentBgConfig, TransparentBgPattern};

        let small = DynamicImage::ImageRgb8(
            RgbImage::from_raw(28, 14, generated_bytes(28 * 14 * 3, 3)).unwrap(),
        );
        let large = DynamicImage::ImageRgb8(
            RgbImage::from_raw(60, 40, generated_bytes(60 * 40 * 3, 7)).unwrap(),
        );
        let alpha = DynamicImage::ImageRgba8(
            image::RgbaImage::from_raw(60, 40, generated_bytes(60 * 40 * 4, 11)).unwrap(),
        );
        let painted = TransparentBg {
            config: TransparentBgConfig {
                pattern: TransparentBgPattern::Chessboard,
                chessboard_square_size: 8,
                chessboard_square_on_top_left: true,
                chessboard_white_value: 255,
                chessboard_gray_value: 180,
            },
            stage: TransparentBgFillStage::AfterResize,
        };
        let params = params_with_a_budget_of_three_patches();
        let cases: [(Vec<&DynamicImage>, Option<TransparentBg>); 4] = [
            (vec![&small], None),
            (vec![&large], None),
            (vec![&small, &large], None),
            (vec![&alpha, &small], Some(painted)),
        ];
        for (images, background) in cases {
            let floats = preprocess(params, &images, background).unwrap();
            for dtype in [
                EncoderDtype::BFloat16,
                EncoderDtype::Float16,
                EncoderDtype::Float32,
            ] {
                let wire = preprocess_wire(params, &images, background, dtype)
                    .unwrap()
                    .unwrap();
                assert!(
                    matches!(
                        &wire.encoder_input,
                        EncoderInput::Wire { dtype: stored, norm, .. }
                            if *stored == dtype && *norm == wire_norm(&params)
                    ),
                    "{dtype}"
                );
                assert_eq!(
                    wire.encoder_input.write_as(dtype),
                    floats.encoder_input.write_as(dtype),
                    "{dtype}"
                );
                assert_eq!(wire.encoder_input.shape(), floats.encoder_input.shape());
                assert_eq!(wire.feature_token_counts, floats.feature_token_counts);
                assert_eq!(wire.item_sizes, floats.item_sizes);
                assert_eq!(wire.model_specific.len(), floats.model_specific.len());
                for (name, value) in &floats.model_specific {
                    assert_eq!(
                        format!("{:?}", wire.model_specific.get(name)),
                        format!("{:?}", Some(value)),
                        "{name}"
                    );
                }
            }
            assert!(
                preprocess_wire(params, &images, background, EncoderDtype::Uint8).is_none(),
                "uint8"
            );
        }
    }

    #[test]
    fn the_tables_walk_writes_the_wire_of_the_picked_road() {
        let small = DynamicImage::ImageRgb8(
            RgbImage::from_raw(28, 14, generated_bytes(28 * 14 * 3, 3)).unwrap(),
        );
        let large = DynamicImage::ImageRgb8(
            RgbImage::from_raw(60, 40, generated_bytes(60 * 40 * 3, 7)).unwrap(),
        );
        let params = params_with_a_budget_of_three_patches();
        let patch = params.patch_size;
        let dtypes = [EncoderDtype::BFloat16, EncoderDtype::Float16];
        let narrow: [fn(f32) -> u16; 2] = [f32_to_bf16_bits, f32_to_f16_bits];
        for (dtype, narrow) in dtypes.into_iter().zip(narrow) {
            let levels = normalized_levels(&params.mean, &params.std)
                .map(|channel| channel.map(|level| narrow(level).to_le_bytes()));
            let mut by_tables = Vec::new();
            let mut padded = 0;
            for image in [&small, &large] {
                let (width, height) = image.dimensions();
                let cfg = params.compute_resize_config(width as usize, height as usize);
                append_patches(image, &cfg, patch, None, |rgb, size, grid| {
                    let mut cells = vec![[0x55u8; 2]; grid.0 * grid.1 * 3 * patch * patch];
                    write_wire_patches(rgb, size, grid, patch, &levels, &mut cells);
                    by_tables.extend_from_slice(cells.as_flattened());
                    padded += usize::from(grid.0 * patch > size.0 || grid.1 * patch > size.1);
                })
                .unwrap();
            }
            assert_eq!(padded, 2, "{dtype}: both grids reach beyond their image");
            let picked = preprocess_wire(params, &[&small, &large], None, dtype)
                .unwrap()
                .unwrap();
            assert!(picked.encoder_input.write_as(dtype) == by_tables, "{dtype}");
        }
    }

    #[test]
    fn the_wires_norm_gives_every_narrow_level_and_not_the_float32_ones() {
        let params = params_with_a_budget_of_three_patches();
        let reference = normalized_levels(&params.mean, &params.std);
        let named = wire_norm(&params).table_f32();
        let narrow: [fn(f32) -> u16; 2] = [f32_to_bf16_bits, f32_to_f16_bits];
        for (channel, (reference, named)) in reference.iter().zip(&named).enumerate() {
            for (level, (reference, named)) in reference.iter().zip(named).enumerate() {
                for narrow in narrow {
                    assert_eq!(
                        narrow(*reference),
                        narrow(*named),
                        "channel {channel}, level {level}"
                    );
                }
            }
            let differing = reference
                .iter()
                .zip(named)
                .filter(|(reference, named)| reference.to_bits() != named.to_bits())
                .count();
            assert_eq!(differing, 128, "channel {channel}");
        }
    }

    #[test]
    fn a_narrow_wire_is_offered_exactly_where_its_norm_gives_every_level() {
        let image = DynamicImage::ImageRgb8(
            RgbImage::from_raw(28, 14, generated_bytes(28 * 14 * 3, 3)).unwrap(),
        );
        for (dtype, narrow) in [
            (EncoderDtype::BFloat16, f32_to_bf16_bits as fn(f32) -> u16),
            (EncoderDtype::Float16, f32_to_f16_bits),
        ] {
            let (mut offered, mut kept) = (0, 0);
            let (mut offered_pairs, mut kept_pair) = (Vec::new(), None);
            let agree = |params: &MoonVitParams| {
                let reference = normalized_levels(&params.mean, &params.std);
                let named = wire_norm(params).table_f32();
                reference.iter().zip(&named).all(|(reference, named)| {
                    reference
                        .iter()
                        .zip(named)
                        .all(|(reference, named)| narrow(*reference) == narrow(*named))
                })
            };
            for mean in [0.2, 0.4, 0.5, 0.48145466] {
                for std in [0.1, 0.25, 0.5, 0.26862954] {
                    let params = MoonVitParams {
                        mean: [mean; 3],
                        std: [std; 3],
                        ..params_with_a_budget_of_three_patches()
                    };
                    let wire = preprocess_wire(params, &[&image], None, dtype);
                    assert_eq!(
                        wire.is_some(),
                        agree(&params),
                        "{dtype}, mean {mean}, std {std}"
                    );
                    if let Some(wire) = wire {
                        let floats = preprocess(params, &[&image], None).unwrap();
                        assert_eq!(
                            wire.unwrap().encoder_input.write_as(dtype),
                            floats.encoder_input.write_as(dtype),
                            "{dtype}, mean {mean}, std {std}"
                        );
                        offered += 1;
                        offered_pairs.push((mean, std));
                    } else {
                        kept += 1;
                        kept_pair = Some((mean, std));
                    }
                }
            }
            assert!(
                offered > 0 && kept > 0,
                "{dtype}: {offered} pairs offered, {kept} kept"
            );
            let (offered_pair, kept_pair) = (
                *offered_pairs.last().expect("an offered pair"),
                kept_pair.expect("a kept pair"),
            );
            for odd in 0..3 {
                let (mut mean, mut std) = ([offered_pair.0; 3], [offered_pair.1; 3]);
                mean[odd] = kept_pair.0;
                std[odd] = kept_pair.1;
                let params = MoonVitParams {
                    mean,
                    std,
                    ..params_with_a_budget_of_three_patches()
                };
                assert!(!agree(&params), "{dtype}: channel {odd} misses a level");
                assert!(
                    preprocess_wire(params, &[&image], None, dtype).is_none(),
                    "{dtype}: no wire with channel {odd} of mean {mean:?}, std {std:?}"
                );
            }
            let pairs = offered_pairs.len();
            assert!(pairs >= 3, "{dtype}: {pairs} offered pairs");
            let [a, b, c] = [
                offered_pairs[0],
                offered_pairs[pairs / 2],
                offered_pairs[pairs - 1],
            ];
            let params = MoonVitParams {
                mean: [a.0, b.0, c.0],
                std: [a.1, b.1, c.1],
                ..params_with_a_budget_of_three_patches()
            };
            assert!(agree(&params), "{dtype}: three offered channels");
            let wire = preprocess_wire(params, &[&image], None, dtype)
                .expect("offered with three tables")
                .unwrap();
            assert!(
                matches!(&wire.encoder_input, EncoderInput::Wire { .. }),
                "{dtype}: offered input is not a wire"
            );
            assert_eq!(
                wire.encoder_input.pixel_norm(),
                Some(wire_norm(&params)),
                "{dtype}: wire norm"
            );
            let floats = preprocess(params, &[&image], None).unwrap();
            let wire_bytes = wire
                .encoder_input
                .view()
                .try_write_as(dtype)
                .expect("wire writes");
            let float_bytes = floats
                .encoder_input
                .view()
                .try_write_as(dtype)
                .expect("float tensor writes");
            assert_eq!(
                wire_bytes, float_bytes,
                "{dtype}: mean {:?}, std {:?}",
                params.mean, params.std
            );
        }
    }

    #[test]
    fn a_float32_wire_is_the_float_tensors_write_under_every_mean_and_std() {
        let image = DynamicImage::ImageRgb8(
            RgbImage::from_raw(28, 14, generated_bytes(28 * 14 * 3, 3)).unwrap(),
        );
        let mut cases = vec![([0.2, 0.5, 0.48145466], [0.26862954, 0.5, 0.1])];
        for mean in [0.2, 0.4, 0.5, 0.48145466] {
            for std in [0.1, 0.25, 0.5, 0.26862954] {
                cases.push(([mean; 3], [std; 3]));
            }
        }
        for (mean, std) in cases {
            let params = MoonVitParams {
                mean,
                std,
                ..params_with_a_budget_of_three_patches()
            };
            let floats = preprocess(params, &[&image], None).unwrap();
            let wire = preprocess_wire(params, &[&image], None, EncoderDtype::Float32)
                .expect("a float32 wire is offered under every mean and std")
                .unwrap();
            assert!(
                matches!(
                    &wire.encoder_input,
                    EncoderInput::Wire { dtype: EncoderDtype::Float32, norm, .. }
                        if *norm == wire_norm(&params)
                ),
                "mean {mean:?}, std {std:?}"
            );
            assert_eq!(
                wire.encoder_input.write_as(EncoderDtype::Float32),
                floats.encoder_input.write_as(EncoderDtype::Float32),
                "mean {mean:?}, std {std:?}"
            );
        }
    }

    #[test]
    fn a_wire_buffer_the_patches_did_not_cover_is_refused() {
        assert_eq!(covered(vec![7; 8], 8).expect("covered"), vec![7; 8]);
        for written in [0, 6, 10] {
            let error = covered(vec![7; 8], written).expect_err("not covered");
            assert!(
                error
                    .to_string()
                    .contains(&format!("{written} of 8 bytes written")),
                "{error}"
            );
        }
    }

    #[test]
    fn a_patch_output_that_cannot_be_reserved_is_an_error() {
        let params = MoonVitParams {
            patch_size: 1 << 30,
            merge_size: 1,
            ..params_with_a_budget_of_three_patches()
        };
        let image = DynamicImage::ImageRgb8(RgbImage::new(1, 1));
        let wire = |images: &[&DynamicImage]| {
            preprocess_wire(params, images, None, EncoderDtype::BFloat16).expect("a narrow wire")
        };

        for result in [
            wire(&[&image]),
            wire(&[&image; 6]),
            preprocess(params, &[&image], None),
        ] {
            assert!(
                matches!(&result, Err(TransformError::ReserveRefused(message))
                    if message
                        .strip_prefix("cannot reserve MoonViT patch output: ")
                        .is_some_and(|cause| !cause.is_empty())),
                "{result:?}"
            );
        }
    }

    fn params_with_patch(patch: usize) -> MoonVitParams {
        MoonVitParams {
            patch_size: patch,
            in_patch_limit: 1 << 20,
            ..params_with_a_budget_of_three_patches()
        }
    }

    #[test]
    fn the_planes_road_writes_the_tables_words_at_each_cut_of_the_last_patch() {
        let clip = MoonVitParams {
            mean: [0.48145466, 0.4578275, 0.40821073],
            std: [0.26862954, 0.26130258, 0.27577711],
            ..params_with_patch(14)
        };
        let mut cases = 0;
        for (norm, distinct) in [
            (wire_norm(&params_with_patch(14)), false),
            (wire_norm(&clip), true),
        ] {
            let levels = norm
                .table_f32()
                .map(|channel| channel.map(|level| f32_to_bf16_bits(level).to_le_bytes()));
            assert_eq!(
                levels[0] != levels[2],
                distinct,
                "the channels' words differ"
            );
            let Some(writer) = WireWriter::for_patches(&norm, EncoderDtype::BFloat16) else {
                continue;
            };
            for patch in 8..16 {
                for image_w in 1..=2 * patch + 2 {
                    for image_h in [1, patch - 1, patch, patch + 1, 2 * patch - 1, 2 * patch + 1] {
                        let seed = (image_w * 31 + image_h) as u32;
                        let rgb = generated_bytes(image_w * image_h * 3, seed);
                        for beyond in [0, 1] {
                            let grid = (
                                image_w.div_ceil(patch) + beyond,
                                image_h.div_ceil(patch) + beyond,
                            );
                            let layout = PatchGrid {
                                image: (image_w, image_h),
                                grid,
                                patch,
                            };
                            let label =
                                format!("patch {patch} image {image_w}x{image_h} grid {grid:?}");
                            let cells = grid.0 * grid.1 * 3 * patch * patch;
                            let mut by_tables = vec![[0x55u8; 2]; cells];
                            let size = (image_w, image_h);
                            write_wire_patches(&rgb, size, grid, patch, &levels, &mut by_tables);
                            let mut by_planes = vec![0xAAu8; 2 * cells];
                            assert!(write_patch_planes(&mut by_planes, &rgb, &layout, &writer));
                            assert!(by_planes == by_tables.as_flattened(), "{label}");
                            let mut by_gathering = vec![0x33u8; 2 * cells];
                            assert!(writer.write_patches(&mut by_gathering, &rgb, &layout));
                            assert!(by_planes == by_gathering, "{label}: gathered");
                            cases += 1;
                        }
                    }
                }
            }
        }
        let formula =
            WireWriter::for_patches(&wire_norm(&params_with_patch(14)), EncoderDtype::BFloat16)
                .is_some();
        assert_eq!(
            cases,
            if formula {
                2 * (8..16).map(|patch| (2 * patch + 2) * 6 * 2).sum::<usize>()
            } else {
                0
            }
        );
    }

    #[test]
    fn a_request_splits_its_patches_into_planes_where_its_patch_side_and_dtype_choose() {
        use crate::vision::{execution, rgb_runs::split_counts};
        let kernels = cfg!(all(target_arch = "x86_64", not(target_feature = "avx2")))
            && RgbSplitter::detect().is_vector();
        let formula =
            WireWriter::for_patches(&wire_norm(&params_with_patch(14)), EncoderDtype::BFloat16)
                .is_some();
        let p14 = params_with_patch(14);
        let f32_levels = normalized_levels(&p14.mean, &p14.std).map(|ch| ch.map(f32::to_le_bytes));
        let f32_formula = F32PatchFormula::reproducing(p14.mean, p14.std, &f32_levels).is_some();
        for patch in 0..=20 {
            assert!(
                matches!(PatchRoad::of(None, patch), PatchRoad::Tables),
                "patch {patch}: no formula, the tables"
            );
        }
        let sizes = (1..=20usize).flat_map(|patch| {
            [3 * patch + 1, patch, patch - 1]
                .into_iter()
                .filter(|&height| height > 0)
                .map(move |height| (patch, 5 * patch + 3, height))
        });
        for (patch, width, height) in sizes {
            let params = params_with_patch(patch);
            let image = DynamicImage::ImageRgb8(
                RgbImage::from_raw(
                    width as u32,
                    height as u32,
                    generated_bytes(width * height * 3, patch as u32),
                )
                .unwrap(),
            );
            let cfg = params.compute_resize_config(width, height);
            assert_eq!(
                (cfg.new_width, cfg.new_height),
                (width, height),
                "patch {patch} height {height}"
            );
            let whole = (width / patch) * (height / patch);
            if patch > 3 {
                assert_eq!(whole, 5 * (height / patch), "patch {patch} height {height}");
            }
            let floats = preprocess(params, &[&image], None).unwrap();
            for dtype in [
                EncoderDtype::BFloat16,
                EncoderDtype::Float16,
                EncoderDtype::Float32,
            ] {
                let label = format!("patch {patch} height {height} {dtype}");
                let has_formula = match dtype {
                    EncoderDtype::BFloat16 => formula,
                    EncoderDtype::Float16 => MoonVitF16Road::for_params(&params).is_formula(),
                    EncoderDtype::Float32 => f32_formula,
                    EncoderDtype::Uint8 => false,
                };
                let fused_f32 =
                    dtype == EncoderDtype::Float32 && has_formula && patch == 14 && whole > 0;
                let planes = has_formula && (8..16).contains(&patch) && !fused_f32;
                let before = split_counts();
                let fused_before = patch_grid_probe::f32_broadcast_count();
                let wire = execution::on_caller(|| preprocess_wire(params, &[&image], None, dtype))
                    .unwrap()
                    .unwrap();
                let after = split_counts();
                let fused_hits = patch_grid_probe::f32_broadcast_count() - fused_before;
                assert_eq!(
                    fused_hits > 0,
                    fused_f32,
                    "{label}: fused broadcast dispatch"
                );
                assert_eq!(
                    (after.short - before.short, after.whole - before.whole),
                    (if planes { whole } else { 0 }, 0),
                    "{label}: (short, whole) splits"
                );
                if kernels && planes {
                    // The 5 * patch + 3 width leaves at least 51 bytes on the rightmost whole
                    // patch's last row at patch 14, so no tails.
                    let expected_steps = if patch == 14 {
                        0
                    } else {
                        whole * patch * if patch > 8 { 2 } else { 1 }
                    };
                    assert_eq!(
                        after.eight_steps - before.eight_steps,
                        expected_steps,
                        "{label}: in-place eight-pixel steps"
                    );
                }
                assert!(
                    wire.encoder_input.write_as(dtype) == floats.encoder_input.write_as(dtype),
                    "{label}"
                );
            }
        }
    }

    #[test]
    fn the_planes_road_is_chosen_only_at_a_side_its_scratch_holds() {
        let norm = wire_norm(&params_with_patch(14));
        let writer = || WireWriter::of_table(&norm.table_f32(), EncoderDtype::BFloat16);
        for patch in 1..=2 * PLANES_PATCH_MAX {
            for short_rows in [false, true] {
                let planes = short_rows && patch <= PLANES_PATCH_MAX;
                let road = PatchRoad::chosen(writer(), patch, short_rows);
                assert_eq!(
                    (
                        matches!(road, PatchRoad::Planes(_)),
                        matches!(road, PatchRoad::Gathered(_))
                    ),
                    (planes, !planes),
                    "patch {patch}, short rows {short_rows}"
                );
                assert!(matches!(
                    PatchRoad::chosen(None, patch, short_rows),
                    PatchRoad::Tables
                ));
            }
            assert_eq!(
                matches!(PatchRoad::of(writer(), patch), PatchRoad::Planes(_)),
                splits_short_rows(patch) && patch <= PLANES_PATCH_MAX,
                "patch {patch}"
            );
        }
    }

    #[test]
    fn the_planes_writer_says_false_where_it_cannot_gather_the_rows_below() {
        let norm = wire_norm(&params_with_patch(14));
        let levels = norm
            .table_f32()
            .map(|channel| channel.map(|level| f32_to_bf16_bits(level).to_le_bytes()));
        let writer = WireWriter::of_table(&norm.table_f32(), EncoderDtype::BFloat16).unwrap();
        let patch = 14;
        for (image, grid, whole) in [
            ((28, 14), (2, 1), true),
            ((29, 28), (3, 2), true),
            ((28, 20), (2, 2), false),
            ((28, 14), (2, 2), false),
        ] {
            let rgb = generated_bytes(image.0 * image.1 * 3, (image.0 + image.1) as u32);
            let layout = PatchGrid { image, grid, patch };
            let cells = grid.0 * grid.1 * 3 * patch * patch;
            let mut by_tables = vec![[0x55u8; 2]; cells];
            write_wire_patches(&rgb, image, grid, patch, &levels, &mut by_tables);
            let mut by_planes = vec![0xAAu8; 2 * cells];
            let label = format!("image {image:?} grid {grid:?}");
            assert_eq!(
                write_patch_planes(&mut by_planes, &rgb, &layout, &writer),
                whole,
                "{label}"
            );
            if whole {
                assert!(by_planes == by_tables.as_flattened(), "{label}");
            } else {
                assert!(
                    by_planes != by_tables.as_flattened(),
                    "{label}: rows left as they were"
                );
            }
            let road = PatchRoad::chosen(
                WireWriter::of_table(&norm.table_f32(), EncoderDtype::BFloat16),
                patch,
                true,
            );
            assert!(matches!(road, PatchRoad::Planes(_)), "{label}");
            let mut wire = vec![0xAAu8; 2 * cells];
            write_image_wire(&mut wire, &rgb, &layout, &road, &levels);
            assert!(
                wire == by_tables.as_flattened(),
                "{label}: the request's wire"
            );
        }
    }

    #[test]
    #[should_panic(expected = "writer element size must match plane cell width")]
    fn planes_writer_rejects_mismatched_element_size() {
        let norm = wire_norm(&params_with_patch(14));
        let writer = WireWriter::of_table(&norm.table_f32(), EncoderDtype::Float32).unwrap();
        let layout = PatchGrid {
            image: (14, 14),
            grid: (1, 1),
            patch: 14,
        };
        let rgb = generated_bytes(14 * 14 * 3, 7);
        let mut wire = vec![0xAAu8; 3 * 14 * 14 * 2];
        let _ = write_patch_planes::<2, _>(&mut wire, &rgb, &layout, &writer);
    }

    #[test]
    fn float32_wire_formula_matches_tables_across_roads_edges_and_dirty_buffers() {
        use crate::vision::rgb_runs::split_counts;
        let clip_mean = [0.48145466, 0.4578275, 0.40821073];
        let clip_std = [0.26862954, 0.26130258, 0.27577711];
        let clip_levels =
            normalized_levels(&clip_mean, &clip_std).map(|ch| ch.map(f32::to_le_bytes));
        assert!(F32PatchFormula::reproducing(clip_mean, clip_std, &clip_levels).is_none());

        let norms = [
            ([0.5_f64; 3], [0.5_f64; 3], true),
            ([0.5_f64, 0.25, 0.75], [0.5_f64, 0.5, 0.25], true),
            ([0.0_f64; 3], [1.0_f64; 3], false),
        ];
        for (mean, std, expect_formula) in norms {
            let f32_levels = normalized_levels(&mean, &std);
            for patch in [1usize, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17] {
                let mut params = params_with_patch(patch);
                params.mean = mean;
                params.std = std;
                let cache = MoonVitF32Road::default();
                let (road, levels) = cache.get_or_init(&params).unwrap();
                #[cfg(target_arch = "x86_64")]
                let avx2 = std::arch::is_x86_feature_detected!("avx2");
                #[cfg(not(target_arch = "x86_64"))]
                let avx2 = false;
                if !avx2 || !expect_formula {
                    assert!(
                        matches!(road, PatchRoadF32::Tables),
                        "patch={patch} mean={mean:?} std={std:?} expect_formula={expect_formula}"
                    );
                } else if (8..16).contains(&patch) {
                    assert!(
                        matches!(road, PatchRoadF32::Planes(_)),
                        "patch={patch} mean={mean:?} std={std:?}"
                    );
                } else {
                    assert!(
                        matches!(road, PatchRoadF32::Gathered(_)),
                        "patch={patch} mean={mean:?} std={std:?}"
                    );
                }
                for (w, h, extra_col, extra_row) in [
                    (1usize, 1usize, 0usize, 0usize),
                    (1, 30, 0, 0),
                    (30, 1, 0, 0),
                    (patch, patch, 0, 0),
                    (patch, patch, 1, 0),
                    (patch, patch, 0, 1),
                    (patch, patch, 1, 1),
                    (patch.saturating_sub(1).max(1), patch, 0, 0),
                    (patch, patch.saturating_sub(1).max(1), 0, 0),
                    (patch, patch.saturating_sub(1).max(1), 1, 1),
                    (patch + 1, patch + 1, 0, 0),
                    (2 * patch + 5, 2 * patch + 3, 0, 0),
                    (2 * patch + 5, 2 * patch + 3, 1, 1),
                ] {
                    let gw = w.div_ceil(patch) + extra_col;
                    let gh = h.div_ceil(patch) + extra_row;
                    let layout = PatchGrid {
                        image: (w, h),
                        grid: (gw, gh),
                        patch,
                    };
                    let rgb = generated_bytes(w * h * 3, (patch * 101 + w * 7 + h) as u32);
                    let elems = gw * gh * 3 * patch * patch;
                    let mut got = vec![0xA5u8; elems * 4];
                    let before = split_counts();
                    let fused_before = patch_grid_probe::f32_broadcast_count();
                    write_f32_image_wire(&mut got, &rgb, &layout, road, levels);
                    let after = split_counts();
                    let fused_hits = patch_grid_probe::f32_broadcast_count() - fused_before;
                    let full_rows = (h / patch).min(gh);
                    let full_cols = (w / patch).min(gw);
                    let want_planes = matches!(road, PatchRoadF32::Planes(_)) && h >= patch;
                    let want_fused = want_planes && patch == 14 && full_rows > 0 && full_cols > 0;
                    let want_fused_calls = if !want_fused {
                        0
                    } else if full_cols == gw {
                        1
                    } else {
                        full_rows
                    };
                    assert_eq!(
                        fused_hits, want_fused_calls,
                        "fused broadcast calls mismatch patch={patch} {w}x{h} extra=({extra_col},{extra_row}) mean={mean:?} std={std:?}"
                    );
                    let (want_short_planes, want_one_run_planes) = if want_planes {
                        let partial_col = usize::from(w % patch != 0 && full_cols < gw);
                        (full_rows * full_cols, full_rows * partial_col * patch)
                    } else {
                        (0, 0)
                    };
                    let (want_short, want_one_run) = if want_fused {
                        (0, 0)
                    } else {
                        (want_short_planes, want_one_run_planes)
                    };
                    assert_eq!(
                        (
                            after.short - before.short,
                            after.one_run_entries - before.one_run_entries
                        ),
                        (want_short, want_one_run),
                        "road counters mismatch patch={patch} {w}x{h} extra=({extra_col},{extra_row}) mean={mean:?} std={std:?}"
                    );
                    let mut want_f32 = Vec::with_capacity(elems);
                    write_patches(&rgb, (w, h), (gw, gh), patch, &f32_levels, &mut want_f32);
                    let want: Vec<u8> = want_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
                    assert_eq!(
                        got, want,
                        "dirty 0xA5 f32 wire mismatch patch={patch} {w}x{h} extra=({extra_col},{extra_row}) mean={mean:?} std={std:?}"
                    );
                    if let PatchRoadF32::Planes(formula) = road {
                        let mut got_direct = vec![0xA5u8; elems * 4];
                        let mut direct_fb_hits = 0usize;
                        let before_d = split_counts();
                        write_formula_image_wire(
                            &mut got_direct,
                            &rgb,
                            &layout,
                            formula,
                            true,
                            |c, r, l| {
                                direct_fb_hits += 1;
                                formula.write_patches(c, r, l);
                            },
                        );
                        let after_d = split_counts();
                        assert_eq!(
                            direct_fb_hits,
                            usize::from(h < patch),
                            "fallback hits mismatch patch={patch} {w}x{h} extra=({extra_col},{extra_row}) mean={mean:?} std={std:?}"
                        );
                        assert_eq!(
                            (
                                after_d.short - before_d.short,
                                after_d.one_run_entries - before_d.one_run_entries
                            ),
                            (want_short_planes, want_one_run_planes),
                            "direct formula counters mismatch patch={patch} {w}x{h} extra=({extra_col},{extra_row}) mean={mean:?} std={std:?}"
                        );
                        assert_eq!(
                            got_direct, want,
                            "direct formula dirty 0xA5 f32 mismatch patch={patch} {w}x{h} extra=({extra_col},{extra_row}) mean={mean:?} std={std:?}"
                        );
                        if h >= patch && extra_row == 1 && w == patch && h == patch {
                            struct FalseBelowF32<'a>(&'a F32PatchFormula);
                            impl StripWriter for FalseBelowF32<'_> {
                                fn element_size(&self) -> usize {
                                    self.0.element_size()
                                }
                                fn write_run(&self, dst: &mut [u8], src: &[u8], channel: usize) {
                                    self.0.write_run(dst, src, channel);
                                }
                            }
                            impl PatchPlanesWriter<4> for FalseBelowF32<'_> {
                                fn pad(&self) -> [[u8; 4]; 3] {
                                    self.0.pad()
                                }
                                fn write_below(
                                    &self,
                                    _: &mut [u8],
                                    _: &[u8],
                                    _: &PatchGrid,
                                ) -> bool {
                                    false
                                }
                            }
                            let mut got_fb = vec![0xA5u8; elems * 4];
                            let mut fb_hits = 0usize;
                            write_formula_image_wire(
                                &mut got_fb,
                                &rgb,
                                &layout,
                                &FalseBelowF32(formula),
                                true,
                                |c, r, l| {
                                    fb_hits += 1;
                                    formula.write_patches(c, r, l);
                                },
                            );
                            assert_eq!(
                                fb_hits, 1,
                                "false write_below fallback not taken patch={patch} mean={mean:?} std={std:?}"
                            );
                            assert_eq!(
                                got_fb, want,
                                "false write_below dirty 0xA5 f32 mismatch patch={patch} {w}x{h} extra=({extra_col},{extra_row}) mean={mean:?} std={std:?}"
                            );
                        }
                    }
                }
            }
        }

        let p14 = params_with_patch(14);
        let imgs: Vec<DynamicImage> = [
            (1u32, 1u32),
            (1, 29),
            (29, 1),
            (14, 14),
            (15, 13),
            (28, 28),
            (37, 29),
            (56, 42),
            (63, 19),
            (80, 50),
        ]
        .into_iter()
        .enumerate()
        .map(|(i, (w, h))| {
            DynamicImage::ImageRgb8(
                RgbImage::from_raw(w, h, generated_bytes((w * h * 3) as usize, i as u32 + 3))
                    .unwrap(),
            )
        })
        .collect();
        for count in [1usize, 2, 10] {
            let refs: Vec<&DynamicImage> = imgs[..count].iter().collect();
            let got = preprocess_wire(p14, &refs, None, EncoderDtype::Float32)
                .unwrap()
                .unwrap()
                .encoder_input
                .write_as(EncoderDtype::Float32);
            let want = preprocess(p14, &refs, None)
                .unwrap()
                .encoder_input
                .write_as(EncoderDtype::Float32);
            assert_eq!(got, want, "mixed batch count={count}");
        }
        for (w, h) in [(0u32, 0u32), (0, 14), (14, 0)] {
            let empty = DynamicImage::ImageRgb8(RgbImage::new(w, h));
            let wire_err = preprocess_wire(p14, &[&empty], None, EncoderDtype::Float32)
                .unwrap()
                .unwrap_err()
                .to_string();
            let ref_err = preprocess(p14, &[&empty], None).unwrap_err().to_string();
            assert_eq!(wire_err, ref_err, "zero-sided {w}x{h}");
        }
    }

    #[test]
    fn float32_planes_request_pads_distinct_channel_column_and_bottom_row() {
        use crate::vision::{execution, rgb_runs::split_counts};
        // merge_size = 2 widens 9x9 at patch 9 to a 2x2 grid.
        let mut params = params_with_patch(9);
        params.mean = [0.5, 0.25, 0.75];
        params.std = [0.5, 0.5, 0.25];
        let image = DynamicImage::ImageRgb8(
            RgbImage::from_raw(9, 9, generated_bytes(9 * 9 * 3, 99)).unwrap(),
        );
        let want = preprocess(params, &[&image], None)
            .unwrap()
            .encoder_input
            .write_as(EncoderDtype::Float32);
        let before = split_counts();
        let wire = execution::on_caller(|| {
            preprocess_wire(params, &[&image], None, EncoderDtype::Float32)
        })
        .unwrap()
        .unwrap();
        let after = split_counts();
        let levels =
            normalized_levels(&params.mean, &params.std).map(|ch| ch.map(f32::to_le_bytes));
        let f32_formula = F32PatchFormula::reproducing(params.mean, params.std, &levels).is_some();
        assert_eq!(
            after.short - before.short,
            usize::from(f32_formula),
            "9x9 merge-padded float32 request must take the planes road when formula runs"
        );
        assert_eq!(
            wire.encoder_input.shape(),
            &[4, 3, 9, 9],
            "9x9 at patch 9 must pad to a 2x2 grid"
        );
        assert_eq!(
            wire.encoder_input.write_as(EncoderDtype::Float32),
            want,
            "9x9 distinct-norm float32 wire mismatch"
        );
    }

    thread_local! {
        pub(super) static F32_PROOF_CALLS: Cell<usize> = const { Cell::new(0) };
    }

    #[test]
    fn float32_road_proves_once_and_isolates_distinct_processor_configs() {
        use crate::vision::{
            processors::{KimiK25Processor, KimiK3Processor},
            VisionPreProcessor,
        };

        let img = DynamicImage::ImageRgb8(
            RgbImage::from_raw(31, 29, generated_bytes(31 * 29 * 3, 19)).unwrap(),
        );
        let custom_cfg = PreProcessorConfig {
            image_mean: Some(vec![0.481_454_66, 0.457_827_5, 0.408_210_73]),
            image_std: Some(vec![0.268_629_54, 0.261_302_58, 0.275_777_11]),
            ..Default::default()
        };

        let k25_def = KimiK25Processor::new();
        let k25_cus = KimiK25Processor::from_preprocessor_config(&custom_cfg);
        let k3_def = KimiK3Processor::new();
        let k3_cus = KimiK3Processor::from_preprocessor_config(&custom_cfg);

        let before = F32_PROOF_CALLS.get();
        let _ = k25_def.preprocess_wire(&[&img], EncoderDtype::BFloat16);
        let _ = k3_def.preprocess_wire(&[&img], EncoderDtype::Float16);
        assert_eq!(F32_PROOF_CALLS.get() - before, 0);

        let want_k25_def = k25_def
            .preprocess(&[&img])
            .unwrap()
            .encoder_input
            .write_as(EncoderDtype::Float32);
        let want_k25_cus = k25_cus
            .preprocess(&[&img])
            .unwrap()
            .encoder_input
            .write_as(EncoderDtype::Float32);
        let want_k3_def = k3_def
            .preprocess(&[&img])
            .unwrap()
            .encoder_input
            .write_as(EncoderDtype::Float32);
        let want_k3_cus = k3_cus
            .preprocess(&[&img])
            .unwrap()
            .encoder_input
            .write_as(EncoderDtype::Float32);
        assert_ne!(want_k25_def, want_k25_cus);

        let before = F32_PROOF_CALLS.get();
        for rep in 0..6 {
            for (label, proc, want) in [
                (
                    "k25_def",
                    &k25_def as &dyn VisionPreProcessor,
                    &want_k25_def,
                ),
                (
                    "k25_cus",
                    &k25_cus as &dyn VisionPreProcessor,
                    &want_k25_cus,
                ),
                ("k3_def", &k3_def as &dyn VisionPreProcessor, &want_k3_def),
                ("k3_cus", &k3_cus as &dyn VisionPreProcessor, &want_k3_cus),
            ] {
                let got = proc
                    .preprocess_wire(&[&img], EncoderDtype::Float32)
                    .unwrap()
                    .unwrap()
                    .encoder_input
                    .into_bytes_as(EncoderDtype::Float32)
                    .unwrap();
                assert_eq!(&got, want, "{label} rep={rep}");
            }
        }
        assert_eq!(
            F32_PROOF_CALLS.get() - before,
            4,
            "must prove once per processor"
        );

        let k25_clone = k25_def.clone();
        let before_clone = F32_PROOF_CALLS.get();
        for _ in 0..3 {
            let got = k25_clone
                .preprocess_wire(&[&img], EncoderDtype::Float32)
                .unwrap()
                .unwrap()
                .encoder_input
                .into_bytes_as(EncoderDtype::Float32)
                .unwrap();
            assert_eq!(got, want_k25_def);
        }
        assert_eq!(F32_PROOF_CALLS.get() - before_clone, 1);

        assert!(format!("{k25_def:?}").len() < 1024);
        assert!(format!("{k3_def:?}").len() < 1024);

        for base_mean in [[0.5_f64; 3], [0.481_454_66, 0.457_827_5, 0.408_210_73]] {
            let mut base = params_with_patch(14);
            base.mean = base_mean;
            let road = MoonVitF32Road::default();
            let f16_road = MoonVitF16Road::for_params(&base);
            super::preprocess_wire(base, &[&img], None, EncoderDtype::Float32, &road, f16_road)
                .unwrap()
                .unwrap();
            let mut cases = Vec::with_capacity(7);
            for ch in 0..3 {
                let mut m = base;
                m.mean[ch] += 0.1;
                cases.push(("mean", ch, m));
                let mut s = base;
                s.std[ch] += 0.1;
                cases.push(("std", ch, s));
            }
            let mut bad_patch = base;
            bad_patch.patch_size = 16;
            cases.push(("patch_size", 0, bad_patch));
            for (field, ch, other) in cases {
                let err = super::preprocess_wire(
                    other,
                    &[&img],
                    None,
                    EncoderDtype::Float32,
                    &road,
                    f16_road,
                )
                .unwrap()
                .unwrap_err();
                assert!(
                    matches!(&err, TransformError::ShapeError(m) if m.contains("params mismatch")),
                    "{field}[{ch}]: expected mismatch refusal, got {err:?}"
                );
            }
        }
    }

    /// MoonViT `float16` verdict matches target capability and rejects non-reproducing norms;
    /// planes (`patch=14`), gathered (`patch=16`, height `<14`), and dirty buffers match tables.
    #[test]
    fn float16_formula_verdict_and_roads_match_table() {
        #[cfg(all(
            target_arch = "x86_64",
            not(all(target_feature = "avx2", target_feature = "f16c"))
        ))]
        let expect_formula = std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("f16c");
        #[cfg(not(all(
            target_arch = "x86_64",
            not(all(target_feature = "avx2", target_feature = "f16c"))
        )))]
        let expect_formula = false;

        let default_params = params_with_patch(14);
        let default_road = MoonVitF16Road::for_params(&default_params);
        assert_eq!(
            default_road.is_formula(),
            expect_formula,
            "default MoonViT f16 verdict must match target capability"
        );

        // Non-reproducing config: `normalized_levels` equals `wire_norm.table_f32()` on all
        // 768 float16 words, yet both FMA and mul+add affine rounding disagree with the table.
        let mut mismatch = default_params;
        mismatch.mean = [18.0 / 255.0; 3];
        mismatch.std = [0.118; 3];
        let mm_norm = wire_norm(&mismatch);
        assert_eq!(
            on_wire::<FLOAT16>(normalized_levels(&mismatch.mean, &mismatch.std)),
            on_wire::<FLOAT16>(mm_norm.table_f32()),
            "mismatch fixture must reach F16Formula::reproducing"
        );
        assert!(
            !MoonVitF16Road::for_params(&mismatch).is_formula(),
            "non-reproducing norm must decline float16 formula"
        );
        // Non-finite std must also decline cleanly.
        let mut bad_std = default_params;
        bad_std.std = [0.0; 3];
        assert!(!MoonVitF16Road::for_params(&bad_std).is_formula());

        // Compare formula road against explicit table road (`MoonVitF16Road(None)`) across
        // planes (`patch=14`, height>=14), bottom partial rows (`15x15`, `29x27`), sub-patch
        // height (`30x5`), gathered (`patch=16`), mixed batch, and non-reproducing fallback.
        let mk_img = |w: u32, h: u32, seed: u8| {
            DynamicImage::ImageRgb8(RgbImage::from_fn(w, h, |x, y| {
                Rgb([
                    ((x.wrapping_mul(17) ^ y.wrapping_mul(31)) as u8).wrapping_add(seed),
                    ((x.wrapping_add(y.wrapping_mul(7))) as u8).wrapping_add(seed),
                    ((x.wrapping_mul(13).wrapping_sub(y)) as u8).wrapping_add(seed),
                ])
            }))
        };
        let sizes = [
            (1, 1),
            (13, 13),
            (14, 14),
            (15, 15),
            (30, 5),
            (5, 30),
            (43, 37),
        ];
        for patch in [14usize, 16usize] {
            let p = params_with_patch(patch);
            let f16_road = MoonVitF16Road::for_params(&p);
            assert_eq!(f16_road.is_formula(), expect_formula);
            for (idx, &(w, h)) in sizes.iter().enumerate() {
                let img = mk_img(w, h, idx as u8 * 19);
                let got = super::preprocess_wire(
                    p,
                    &[&img],
                    None,
                    EncoderDtype::Float16,
                    &MoonVitF32Road::default(),
                    f16_road,
                )
                .expect("f16 wire")
                .expect("formula ok")
                .encoder_input
                .into_bytes_as(EncoderDtype::Float16)
                .expect("f16 bytes");
                let want = super::preprocess_wire(
                    p,
                    &[&img],
                    None,
                    EncoderDtype::Float16,
                    &MoonVitF32Road::default(),
                    MoonVitF16Road(None),
                )
                .expect("f16 table wire")
                .expect("table ok")
                .encoder_input
                .into_bytes_as(EncoderDtype::Float16)
                .expect("table bytes");
                assert_eq!(got, want, "patch={patch} size={w}x{h}");
            }
        }

        // Dirty 0xA5 buffer directly into write_patch_planes and F16Formula::write_patches.
        if let Some((formula, pad)) = default_road.formula_for(&default_params) {
            for (patch, w, h) in [(14usize, 29usize, 27usize), (14, 15, 5), (16, 17, 19)] {
                let grid = (w.div_ceil(patch), h.div_ceil(patch));
                let rgb: Vec<u8> = (0..w * h * 3)
                    .map(|i| ((i * 37 + 11) & 255) as u8)
                    .collect();
                let layout = PatchGrid {
                    image: (w, h),
                    grid,
                    patch,
                };
                let levels = on_wire::<FLOAT16>(normalized_levels(
                    &default_params.mean,
                    &default_params.std,
                ));
                let bytes = grid.0 * grid.1 * 3 * patch * patch * 2;
                let mut want = vec![0xA5u8; bytes];
                let (want_cells, _) = want.as_chunks_mut::<2>();
                write_wire_patches(&rgb, (w, h), grid, patch, &levels, want_cells);

                let mut got_gather = vec![0xA5u8; bytes];
                formula.write_patches(&mut got_gather, &rgb, &layout, pad);
                assert_eq!(got_gather, want, "gathered patch={patch} {w}x{h}");

                if splits_short_rows(patch) && h >= patch {
                    let f16_writer = F16PlanesWriter(formula, pad);
                    let mut got_planes = vec![0xA5u8; bytes];
                    assert!(write_patch_planes(
                        &mut got_planes,
                        &rgb,
                        &layout,
                        &f16_writer
                    ));
                    assert_eq!(got_planes, want, "planes patch={patch} {w}x{h}");

                    let mut got_direct = vec![0xA5u8; bytes];
                    let mut direct_fb_hits = 0usize;
                    write_formula_image_wire(
                        &mut got_direct,
                        &rgb,
                        &layout,
                        &f16_writer,
                        true,
                        |c, r, l| {
                            direct_fb_hits += 1;
                            formula.write_patches(c, r, l, pad);
                        },
                    );
                    assert_eq!(direct_fb_hits, 0, "f16 planes must not fall back");
                    assert_eq!(got_direct, want, "f16 direct patch={patch} {w}x{h}");

                    struct FalseBelow(F16Formula, [[u8; 2]; 3]);
                    impl StripWriter for FalseBelow {
                        fn element_size(&self) -> usize {
                            self.0.element_size()
                        }
                        fn write_run(&self, dst: &mut [u8], src: &[u8], channel: usize) {
                            self.0.write_run(dst, src, channel);
                        }
                    }
                    impl PatchPlanesWriter<2> for FalseBelow {
                        fn pad(&self) -> [[u8; 2]; 3] {
                            self.1
                        }
                        fn write_below(&self, _: &mut [u8], _: &[u8], _: &PatchGrid) -> bool {
                            false
                        }
                    }
                    let mut got_fb = vec![0xA5u8; bytes];
                    let mut fb_hits = 0usize;
                    write_formula_image_wire(
                        &mut got_fb,
                        &rgb,
                        &layout,
                        &FalseBelow(formula, pad),
                        true,
                        |c, r, l| {
                            fb_hits += 1;
                            formula.write_patches(c, r, l, pad);
                        },
                    );
                    assert_eq!(fb_hits, 1, "false write_below must trigger write_patches");
                    assert_eq!(
                        got_fb, want,
                        "false write_below dirty buffer patch={patch} {w}x{h}"
                    );
                }
            }
        }

        // Non-reproducing norm still matches reference `preprocess` bytes via table road.
        let img = mk_img(29, 27, 3);
        let want_mm = preprocess(mismatch, &[&img], None)
            .expect("mismatch preprocess")
            .encoder_input
            .write_as(EncoderDtype::Float16);
        let got_mm = super::preprocess_wire(
            mismatch,
            &[&img],
            None,
            EncoderDtype::Float16,
            &MoonVitF32Road::default(),
            MoonVitF16Road::for_params(&mismatch),
        )
        .expect("mismatch fixture must take table wire")
        .expect("mismatch wire")
        .encoder_input
        .into_bytes_as(EncoderDtype::Float16)
        .expect("mismatch f16");
        assert_eq!(got_mm, want_mm);

        // Stale road for any changed normalization channel falls back to the table road.
        let mut stale_cases: Vec<(&str, MoonVitParams)> = Vec::with_capacity(7);
        let mut all_mean = default_params;
        all_mean.mean = [0.25; 3];
        stale_cases.push(("all_mean", all_mean));
        for (label, c, is_std) in [
            ("mean[0]", 0, false),
            ("mean[1]", 1, false),
            ("mean[2]", 2, false),
            ("std[0]", 0, true),
            ("std[1]", 1, true),
            ("std[2]", 2, true),
        ] {
            let mut other = default_params;
            if is_std {
                other.std[c] = 0.25;
            } else {
                other.mean[c] = 0.25;
            }
            stale_cases.push((label, other));
        }
        for (label, other) in stale_cases {
            assert!(
                default_road.formula_for(&other).is_none(),
                "stale f16 road must decline {label}"
            );
            let got_stale = super::preprocess_wire(
                other,
                &[&img],
                None,
                EncoderDtype::Float16,
                &MoonVitF32Road::default(),
                default_road,
            )
            .expect("stale f16 wire")
            .expect("stale ok")
            .encoder_input
            .into_bytes_as(EncoderDtype::Float16)
            .expect("stale f16");
            let want_other = super::preprocess_wire(
                other,
                &[&img],
                None,
                EncoderDtype::Float16,
                &MoonVitF32Road::default(),
                MoonVitF16Road(None),
            )
            .expect("other table wire")
            .expect("other table ok")
            .encoder_input
            .into_bytes_as(EncoderDtype::Float16)
            .expect("other table f16");
            assert_eq!(
                got_stale, want_other,
                "stale f16 road must take table road for {label}"
            );
        }

        let mut f64_a = default_params;
        f64_a.mean[0] = 0.51;
        let mut f64_b = default_params;
        f64_b.mean[0] = 0.50999999;
        assert_eq!(f64_a.mean[0] as f32, f64_b.mean[0] as f32);
        let levels_a = on_wire::<FLOAT16>(normalized_levels(&f64_a.mean, &f64_a.std));
        let levels_b = on_wire::<FLOAT16>(normalized_levels(&f64_b.mean, &f64_b.std));
        assert_eq!(u16::from_le_bytes(levels_a[0][130]), 0x8e6d);
        assert_eq!(u16::from_le_bytes(levels_b[0][130]), 0x8e6c);
        let road_a = MoonVitF16Road::for_params(&f64_a);
        assert_eq!(road_a.is_formula(), expect_formula);
        assert!(
            road_a.formula_for(&f64_b).is_none(),
            "stale f64-distinct mean must not match f32-equal key"
        );
        assert!(
            super::preprocess_wire(
                f64_b,
                &[&img],
                None,
                EncoderDtype::Float16,
                &MoonVitF32Road::default(),
                road_a,
            )
            .is_none(),
            "stale f16 road for 0.51 must decline 0.50999999 to None"
        );

        // Overflowing element count (`elements * 2`) refuses with ReserveRefused.
        let mut huge = default_params;
        huge.patch_size = 1 << 31;
        huge.merge_size = 1;
        huge.in_patch_limit = 1;
        huge.patch_limit_on_one_side = 1;
        let err = super::preprocess_wire(
            huge,
            &[&img],
            None,
            EncoderDtype::Float16,
            &MoonVitF32Road::default(),
            default_road,
        )
        .expect("huge f16 wire")
        .unwrap_err();
        assert!(
            matches!(err, TransformError::ReserveRefused(_)),
            "got {err:?}"
        );
    }

    #[test]
    fn moonvit_f32_fused_patch_grid_matches_planes_road_and_pins_dispatch() {
        #[cfg(target_arch = "x86_64")]
        let avx2 = {
            use crate::pixel_convert::avx2;
            avx2::detected()
        };
        #[cfg(not(target_arch = "x86_64"))]
        let avx2 = false;

        let mut params = params_with_patch(14);
        params.mean = [0.5, 0.25, 0.75];
        params.std = [0.5, 0.5, 0.25];
        let cache = MoonVitF32Road::default();
        let (road, levels) = cache.get_or_init(&params).unwrap();
        let f32_levels = normalized_levels(&params.mean, &params.std);

        for rem in 0..14usize {
            for &(aligned_w, h, extra_col, extra_row, aligned_calls, padded_calls) in &[
                (14usize, 14usize, 0usize, 0usize, 1usize, 1usize),
                (28, 28, 0, 0, 1, 2),
                (28, 31, 1, 1, 2, 2),
            ] {
                let w = aligned_w + rem;
                let gw = w.div_ceil(14) + extra_col;
                let gh = h.div_ceil(14) + extra_row;
                let layout = PatchGrid {
                    image: (w, h),
                    grid: (gw, gh),
                    patch: 14,
                };
                let rgb = lcg_bytes(w * h * 3, (w * 37 + h * 11 + extra_col) as u32);
                let elems = gw * gh * 3 * 14 * 14;
                let mut got = vec![0x5Au8; elems * 4];
                let before = patch_grid_probe::f32_broadcast_count();
                write_f32_image_wire(&mut got, &rgb, &layout, road, levels);
                let hits = patch_grid_probe::f32_broadcast_count() - before;

                let want_hits = if !avx2 {
                    0
                } else if rem == 0 {
                    aligned_calls
                } else {
                    padded_calls
                };
                assert_eq!(
                    hits, want_hits,
                    "broadcast_count mismatch w={w} h={h} gw={gw} gh={gh}"
                );

                let mut want_planes = vec![0xA5u8; elems * 4];
                if let PatchRoadF32::Planes(formula) = road {
                    write_formula_image_wire(
                        &mut want_planes,
                        &rgb,
                        &layout,
                        formula,
                        true,
                        |c, r, l| formula.write_patches(c, r, l),
                    );
                    assert_same_bytes(
                        &got,
                        &want_planes,
                        &format!("fused vs planes w={w} h={h} gw={gw} gh={gh}"),
                    );
                }
                let mut want_scalar = Vec::with_capacity(elems);
                write_patches(&rgb, (w, h), (gw, gh), 14, &f32_levels, &mut want_scalar);
                let want_bytes: Vec<u8> =
                    want_scalar.iter().flat_map(|v| v.to_le_bytes()).collect();
                assert_same_bytes(
                    &got,
                    &want_bytes,
                    &format!("fused vs scalar w={w} h={h} gw={gw} gh={gh}"),
                );
            }
        }

        let (big_gw, big_gh) = (96usize, 80usize);
        let (big_w, big_h) = (big_gw * 14, big_gh * 14);
        let big_elems = big_gw * big_gh * 3 * 14 * 14;
        assert_eq!(big_elems * 4, 18_063_360);
        let big_layout = PatchGrid {
            image: (big_w, big_h),
            grid: (big_gw, big_gh),
            patch: 14,
        };
        let big_rgb = lcg_bytes(big_w * big_h * 3, 4099);
        let mut big_got = vec![0xA5u8; big_elems * 4];
        let (b_bc, b_tw, b_cp) = (
            patch_grid_probe::f32_broadcast_count(),
            patch_grid_probe::f32_twin_count(),
            patch_grid_probe::f32_copy_count(),
        );
        write_f32_image_wire(&mut big_got, &big_rgb, &big_layout, road, levels);
        assert_eq!(
            (
                patch_grid_probe::f32_broadcast_count() - b_bc,
                patch_grid_probe::f32_twin_count() - b_tw,
                patch_grid_probe::f32_copy_count() - b_cp,
            ),
            (usize::from(avx2), 0, 0),
            "MoonViT >16 MiB wire must take single temporal=1 road without twin/copy"
        );
        let mut big_want_f32 = Vec::with_capacity(big_elems);
        write_patches(
            &big_rgb,
            (big_w, big_h),
            (big_gw, big_gh),
            14,
            &f32_levels,
            &mut big_want_f32,
        );
        let big_want: Vec<u8> = big_want_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_same_bytes(&big_got, &big_want, "MoonViT >16 MiB wire parity");

        let default_params = params_with_patch(14);
        let default_road = MoonVitF32Road::default();
        for &(w, h, expect_calls) in &[
            (1u32, 1u32, 0usize),
            (13, 15, 0),
            (14, 14, 1),
            (15, 13, 0),
            (28, 28, 1),
            (29, 31, 2),
            (75, 45, 3),
            (333, 221, 15),
        ] {
            let img = lcg_rgb_image(w, h, w.wrapping_mul(19) ^ h);
            let before = patch_grid_probe::f32_broadcast_count();
            let got = super::preprocess_wire(
                default_params,
                &[&img],
                None,
                EncoderDtype::Float32,
                &default_road,
                MoonVitF16Road(None),
            )
            .expect("f32 wire")
            .expect("f32 wire ok")
            .encoder_input
            .into_bytes_as(EncoderDtype::Float32)
            .expect("f32 bytes");
            let hits = patch_grid_probe::f32_broadcast_count() - before;
            assert_eq!(
                hits,
                expect_calls * usize::from(avx2),
                "end-to-end fused dispatch mismatch {w}x{h}"
            );
            let want = preprocess(default_params, &[&img], None)
                .expect("f32 tensor ok")
                .encoder_input
                .into_bytes_as(EncoderDtype::Float32)
                .expect("tensor f32 bytes");
            assert_same_bytes(&got, &want, &format!("end-to-end f32 parity {w}x{h}"));
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn moonvit_f32_fused_refuses_mismatched_buffer_len() {
        use crate::pixel_convert::avx2;

        if !avx2::detected() {
            return;
        }
        let params = params_with_patch(14);
        let cache = MoonVitF32Road::default();
        let (road, _) = cache.get_or_init(&params).unwrap();
        let PatchRoadF32::Planes(formula) = road else {
            panic!("expected Planes road on AVX2");
        };
        let layout = PatchGrid {
            image: (28, 14),
            grid: (2, 1),
            patch: 14,
        };
        let rgb = lcg_bytes(28 * 14 * 3, 5);
        let exact = 2 * 3 * 14 * 14 * 4;
        for bad_len in [exact + 4, exact - 4] {
            let res = std::panic::catch_unwind(|| {
                let mut cells = vec![0xA5u8; bad_len];
                let _ = try_write_f32_fused_14(&mut cells, &rgb, &layout, formula);
            });
            let err = res.expect_err("mismatched cells len must panic");
            let msg = err
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| err.downcast_ref::<String>().map(String::as_str))
                .unwrap_or("");
            assert!(
                msg.contains("moonvit f32 fused wire buffer length mismatch"),
                "unexpected panic for len={bad_len}: {msg}"
            );
        }
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    #[test]
    fn moonvit_f32_without_avx2_declines_without_writing_or_dispatching() {
        let params = params_with_patch(14);
        let prebuilt = MoonVitF32Road::default();
        let (prebuilt_road, _) = prebuilt.get_or_init(&params).unwrap();
        let img = lcg_rgb_image(42, 28, 91);
        let want = preprocess(params, &[&img], None)
            .unwrap()
            .encoder_input
            .into_bytes_as(EncoderDtype::Float32)
            .unwrap();

        patch_grid_probe::without_avx2(|| {
            let fresh_road = MoonVitF32Road::default();
            let (road, _) = fresh_road.get_or_init(&params).unwrap();
            assert!(
                matches!(road, PatchRoadF32::Tables),
                "without AVX2 MoonVitF32Road must select Tables"
            );
            let before = patch_grid_probe::f32_broadcast_count();
            let got = super::preprocess_wire(
                params,
                &[&img],
                None,
                EncoderDtype::Float32,
                &fresh_road,
                MoonVitF16Road(None),
            )
            .unwrap()
            .unwrap()
            .encoder_input
            .into_bytes_as(EncoderDtype::Float32)
            .unwrap();
            assert_eq!(patch_grid_probe::f32_broadcast_count() - before, 0);
            assert_same_bytes(&got, &want, "without_avx2 f32 parity");

            if let PatchRoadF32::Planes(formula) = prebuilt_road {
                let layout = PatchGrid {
                    image: (28, 14),
                    grid: (2, 1),
                    patch: 14,
                };
                let rgb = lcg_bytes(28 * 14 * 3, 17);
                let mut cells = vec![0xA5u8; 2 * 3 * 14 * 14 * 4];
                let b0 = patch_grid_probe::f32_broadcast_count();
                assert!(!try_write_f32_fused_14(&mut cells, &rgb, &layout, formula));
                assert_eq!(patch_grid_probe::f32_broadcast_count() - b0, 0);
                assert!(cells.iter().all(|&b| b == 0xA5));
            }
        });
    }

    #[test]
    fn moonvit_f32_fma_only_norm_refuses_fused_writer_and_keeps_planes_parity() {
        use crate::vision::{execution, rgb_runs::split_counts};

        let mut params = params_with_patch(14);
        params.mean = [0.5_f64; 3];
        params.std = [1.0 / 255.0; 3];

        let ref_levels: [[[u8; 4]; 256]; 3] = [std::array::from_fn(|b| {
            let rescaled = (b as f64 / 255.0) as f32;
            let centred = (f64::from(rescaled) - 0.5) as f32;
            ((f64::from(centred) * 255.0) as f32).to_le_bytes()
        }); 3];
        assert_eq!(
            ref_levels[0][128],
            0x3f00_007f_u32.to_le_bytes(),
            "mean=0.5 std=1/255 byte 128 must carry FMA bit pattern"
        );
        let accepted_formula = F32PatchFormula::reproducing(params.mean, params.std, &ref_levels);

        let road_cache = MoonVitF32Road::default();
        let (road, _) = road_cache.get_or_init(&params).unwrap();

        let (w, h) = (28usize, 28usize);
        let cfg = params.compute_resize_config(w, h);
        assert_eq!((cfg.new_width, cfg.new_height), (w, h));
        let mut raw = Vec::with_capacity(w * h * 3);
        for idx in 0..(w * h) {
            if idx == 0 {
                raw.extend_from_slice(&[128, 128, 128]);
            } else {
                raw.push((idx % 256) as u8);
                raw.push(((idx + 85) % 256) as u8);
                raw.push(((idx + 170) % 256) as u8);
            }
        }
        let img =
            DynamicImage::ImageRgb8(RgbImage::from_raw(w as u32, h as u32, raw.clone()).unwrap());

        let mut scalar_ref = Vec::with_capacity(2 * 2 * 3 * 14 * 14 * 4);
        for gy in 0..2 {
            for gx in 0..2 {
                for (ch, ch_levels) in ref_levels.iter().enumerate() {
                    for dy in 0..14 {
                        for dx in 0..14 {
                            let v = raw[((gy * 14 + dy) * w + (gx * 14 + dx)) * 3 + ch];
                            scalar_ref.extend_from_slice(&ch_levels[usize::from(v)]);
                        }
                    }
                }
            }
        }
        assert_eq!(&scalar_ref[..4], &0x3f00_007f_u32.to_le_bytes());

        let want = preprocess(params, &[&img], None)
            .expect("fma-only preprocess ok")
            .encoder_input
            .into_bytes_as(EncoderDtype::Float32)
            .expect("fma-only tensor bytes");

        let fused_before = patch_grid_probe::f32_broadcast_count();
        let splits_before = split_counts();
        let got = execution::on_caller(|| {
            super::preprocess_wire(
                params,
                &[&img],
                None,
                EncoderDtype::Float32,
                &road_cache,
                MoonVitF16Road(None),
            )
        })
        .expect("fma-only wire")
        .expect("fma-only wire ok")
        .encoder_input
        .into_bytes_as(EncoderDtype::Float32)
        .expect("fma-only wire bytes");
        let fused_hits = patch_grid_probe::f32_broadcast_count() - fused_before;
        let short_splits = split_counts().short - splits_before.short;

        assert_eq!(
            fused_hits, 0,
            "fused mul+add writer must refuse FMA-only normalization"
        );
        assert_eq!(
            &got[..4],
            &0x3f00_007f_u32.to_le_bytes(),
            "byte 128 must preserve FMA rounding rather than separate mul+add 0x3f000000"
        );
        assert_same_bytes(&got, &want, "fma-only norm wire vs preprocess");
        assert_same_bytes(&got, &scalar_ref, "fma-only norm wire vs scalar reference");

        if let Some(formula) = accepted_formula {
            assert!(
                matches!(road, PatchRoadF32::Planes(_)),
                "accepted FMA-only 14x14 formula must select Planes road"
            );
            #[cfg(target_arch = "x86_64")]
            assert!(
                formula.mul_add_params().is_none(),
                "accepted FMA-only formula must refuse mul_add_params"
            );
            #[cfg(not(target_arch = "x86_64"))]
            let _ = formula;
            assert_eq!(
                short_splits, 4,
                "2x2 full 14x14 patches must run through the Planes road"
            );
        } else {
            assert!(
                matches!(road, PatchRoadF32::Tables),
                "without an accepted FMA formula, road must decline to Tables"
            );
            assert_eq!(
                short_splits, 0,
                "Tables road must not run Planes short splits"
            );
        }
    }
}
