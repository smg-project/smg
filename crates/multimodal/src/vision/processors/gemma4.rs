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
            pil_to_filter, resize_bicubic_torch_aa_pooled, resize_bicubic_torch_aa_rgb,
            resize_rgb_bytes, rgb_bytes, ClipBicubic, ClipResizeScratch, TransformError,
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
    /// Whether `rgb` succeeds, checked without converting or allocating.
    fn has_valid_rgb(&self) -> bool {
        true
    }
    /// Validate `rgb` without converting. `stack` runs this per frame ahead of any resize or
    /// kernel cache admission, so an impl whose `rgb` can fail must override this.
    fn validate_rgb(&self) -> Result<(), TransformError> {
        Ok(())
    }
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

impl RgbSource for &DynamicImage {
    fn dimensions(&self) -> (u32, u32) {
        GenericImageView::dimensions(*self)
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

    fn has_valid_rgb(&self) -> bool {
        (self.width as usize)
            .checked_mul(self.height as usize)
            .and_then(|pixels| pixels.checked_mul(CHANNELS))
            == Some(self.data.len())
    }

    fn validate_rgb(&self) -> Result<(), TransformError> {
        if self.has_valid_rgb() {
            return Ok(());
        }
        let expected = (self.width as usize)
            .saturating_mul(self.height as usize)
            .saturating_mul(CHANNELS);
        Err(shape(format!(
            "Gemma 4 RGB frame has {} bytes, expected {expected} for {}x{}",
            self.data.len(),
            self.width,
            self.height
        )))
    }

    fn rgb(&self) -> Result<Cow<'_, [u8]>, TransformError> {
        self.validate_rgb().map(|()| Cow::Borrowed(self.data))
    }
}

struct Layout {
    height: usize,
    width: usize,
    grid_h: usize,
    grid_w: usize,
}

// `tests/gemma4_alloc_pins.rs` refuses a batch's layouts by this size.
const _: () = assert!(size_of::<Layout>() == 4 * size_of::<usize>());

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

    /// [`Self::pixels`], reusing `shared` and `scratch` when `shared` matches this frame's size.
    fn pixels_shared<'a>(
        &self,
        raw: Cow<'a, [u8]>,
        source_w: usize,
        source_h: usize,
        filter: FilterType,
        shared: Option<&ClipBicubic>,
        scratch: &'a mut ClipResizeScratch,
    ) -> Result<Cow<'a, [u8]>, TransformError> {
        if (self.height, self.width) == (source_h, source_w) {
            return Ok(raw);
        }
        if let Some(bytes) = shared
            .map(|k| scratch.resize(k, source_w as u32, source_h as u32, &raw))
            .transpose()
            .map_err(|error| {
                TransformError::ReserveRefused(format!(
                    "Gemma 4 resized frame ({}x{}): {error}",
                    self.width, self.height
                ))
            })?
            .flatten()
        {
            return Ok(Cow::Borrowed(bytes));
        }
        self.pixels(raw, source_w, source_h, filter)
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

/// Byte size of one default 16x16 RGB patch gathered on the stack before vector conversion.
const PATCH_STACK_BYTES: usize = DEFAULT_PATCH_SIZE * DEFAULT_PATCH_SIZE * CHANNELS;

/// Per-batch state shared across frames in [`stack`]: pixel writer and cached resize kernels.
struct BatchEncoder<'a> {
    params: Params,
    pixels: &'a Pixels,
    writer: Option<Option<WireWriter>>,
    shared: Option<ClipBicubic>,
    resize_scratch: ClipResizeScratch,
}

impl<'a> BatchEncoder<'a> {
    fn new(params: Params, pixels: &'a Pixels) -> Self {
        Self {
            params,
            pixels,
            writer: None,
            shared: None,
            resize_scratch: ClipResizeScratch::default(),
        }
    }

    /// Lazily build the `f32` writer once the first frame passes validation.
    fn writer(&mut self) -> Option<&WireWriter> {
        let pixels = self.pixels;
        self.writer
            .get_or_insert_with(|| {
                (cfg!(target_endian = "little") && pixels.one_table())
                    .then(|| WireWriter::new(&pixels.norm, EncoderDtype::Float32))
                    .flatten()
            })
            .as_ref()
    }

    fn clear_shared(&mut self) {
        self.shared = None;
        self.resize_scratch = ClipResizeScratch::default();
    }

    /// Reuse the cached clip kernel for `source`, or build one when `share` is set for a run.
    fn shared_resize(
        &mut self,
        share: bool,
        source: (u32, u32),
        layout: &Layout,
    ) -> Option<&ClipBicubic> {
        let target = (
            u32::try_from(layout.width).ok()?,
            u32::try_from(layout.height).ok()?,
        );
        if self
            .shared
            .as_ref()
            .is_some_and(|kernels| !kernels.takes_to(source, target))
        {
            self.clear_shared();
        }
        if self.pixels.filter != FilterType::CatmullRom
            || (layout.height, layout.width) == (source.1 as usize, source.0 as usize)
        {
            return None;
        }
        if self
            .shared
            .as_ref()
            .is_some_and(|kernels| kernels.takes_to(source, target))
        {
            return self.shared.as_ref();
        }
        if share {
            self.shared = ClipBicubic::torch_aa(2, source, target);
            self.shared.as_ref()
        } else {
            None
        }
    }

    /// Write one pre-validated frame's patches and zero padding into `band`.
    fn encode<F: RgbSource>(
        &mut self,
        frame: &F,
        layout: &Layout,
        share: bool,
        band: &mut [f32],
    ) -> Result<(), TransformError> {
        let (src_w, src_h) = frame.dimensions();
        let (source_w, source_h) = (src_w as usize, src_h as usize);
        let raw = frame.rgb()?;
        let filter = self.pixels.filter;
        let _ = self.writer();
        let has_shared = self.shared_resize(share, (src_w, src_h), layout).is_some();
        let params = self.params;
        {
            let shared = has_shared.then_some(self.shared.as_ref()).flatten();
            let data = layout.pixels_shared(
                raw,
                source_w,
                source_h,
                filter,
                shared,
                &mut self.resize_scratch,
            )?;
            if let Some(writer) = self.writer.as_ref().and_then(Option::as_ref) {
                write_wire_bands(
                    &data,
                    layout,
                    params,
                    writer,
                    bytemuck::cast_slice_mut(band),
                );
            } else {
                let written = write_patches_with_lut(&self.pixels.lut, &data, layout, params, band);
                band[written..].fill(0.0);
            }
        }
        if !share && self.shared.is_some() {
            self.clear_shared();
        }
        Ok(())
    }
}

/// Convert `data`'s patches into `band` using per-channel tables, returning floats written.
fn write_patches_with_lut(
    lut: &[[f32; 256]; 3],
    data: &[u8],
    layout: &Layout,
    params: Params,
    band: &mut [f32],
) -> usize {
    let run = params.patch * CHANNELS;
    let row_bytes = layout.width * CHANNELS;
    let [red, green, blue] = lut;
    let mut written = 0;
    for patch_y in 0..layout.grid_h {
        for patch_x in 0..layout.grid_w {
            for dy in 0..params.patch {
                let source = (patch_y * params.patch + dy) * row_bytes + patch_x * run;
                for (dst, &[r, g, b]) in band[written..written + run]
                    .as_chunks_mut::<3>()
                    .0
                    .iter_mut()
                    .zip(data[source..source + run].as_chunks::<3>().0)
                {
                    *dst = [red[r as usize], green[g as usize], blue[b as usize]];
                }
                written += run;
            }
        }
    }
    written
}

struct PooledFrame(Vec<u8>);

impl PooledFrame {
    fn take(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.0)
    }
}

impl Drop for PooledFrame {
    fn drop(&mut self) {
        buffer_pool::recycle(std::mem::take(&mut self.0));
    }
}

/// Write `data`'s RGB patches into `band` in reading order and zero any trailing padding slots.
fn write_wire_bands<W: StripWriter>(
    data: &[u8],
    layout: &Layout,
    params: Params,
    writer: &W,
    band: &mut [u8],
) {
    let run = params.patch * CHANNELS;
    let run_bytes = run * writer.element_size();
    let row_bytes = layout.width * CHANNELS;
    let patch_bytes = params.patch_pixels();
    let dst_patch_bytes = params.patch * run_bytes;
    let patch_rows_bytes = layout.grid_w * dst_patch_bytes;
    let src_strip_bytes = params.patch * row_bytes;
    assert_eq!(
        layout.width,
        layout.grid_w * params.patch,
        "Gemma 4 layout width {} must equal grid_w * patch ({})",
        layout.width,
        layout.grid_w * params.patch
    );
    assert_eq!(
        data.len(),
        layout.grid_h * src_strip_bytes,
        "Gemma 4 RGB buffer length {} must equal {} for {}x{}",
        data.len(),
        layout.grid_h * src_strip_bytes,
        layout.width,
        layout.height
    );
    let (real_band, pad_band) = band.split_at_mut(layout.grid_h * patch_rows_bytes);
    if patch_bytes <= PATCH_STACK_BYTES {
        let mut patch_buf = [0_u8; PATCH_STACK_BYTES];
        for (dst_strip, src_strip) in real_band
            .chunks_exact_mut(patch_rows_bytes)
            .zip(data.chunks_exact(src_strip_bytes))
        {
            for (patch_x, dst_patch) in dst_strip.chunks_exact_mut(dst_patch_bytes).enumerate() {
                let col = patch_x * run;
                for (dst_row, src_row) in patch_buf[..patch_bytes]
                    .chunks_exact_mut(run)
                    .zip(src_strip.chunks_exact(row_bytes))
                {
                    dst_row.copy_from_slice(&src_row[col..col + run]);
                }
                writer.write_run(dst_patch, &patch_buf[..patch_bytes], 0);
            }
        }
    } else {
        for (dst_strip, src_strip) in real_band
            .chunks_exact_mut(patch_rows_bytes)
            .zip(data.chunks_exact(src_strip_bytes))
        {
            for (patch_x, dst_patch) in dst_strip.chunks_exact_mut(dst_patch_bytes).enumerate() {
                let col = patch_x * run;
                for (dst_row, src_row) in dst_patch
                    .chunks_exact_mut(run_bytes)
                    .zip(src_strip.chunks_exact(row_bytes))
                {
                    writer.write_run(dst_row, &src_row[col..col + run], 0);
                }
            }
        }
    }
    pad_band.fill(0);
}

/// [`BatchEncoder::encode`] straight into the wire: writes one image's patches in `writer`'s dtype
/// into `band` (zero-padding trailing slots) and its positions into `positions`, returning the
/// soft-token count. Channels share one table ([`Pixels::one_table`]), so each patch converts as
/// one run (or per patch row above `PATCH_STACK_BYTES`).
fn encode_wire<W: StripWriter>(
    image: &DynamicImage,
    layout: &Layout,
    params: Params,
    pixels: &Pixels,
    writer: &W,
    band: &mut [u8],
    positions: &mut [i64],
) -> Result<usize, TransformError> {
    let (source_w, source_h) = GenericImageView::dimensions(image);
    let (source_w, source_h) = (source_w as usize, source_h as usize);
    if cfg!(target_arch = "x86_64")
        && (layout.height, layout.width) != (source_h, source_w)
        && pixels.filter == FilterType::CatmullRom
    {
        let resized = PooledFrame(
            resize_bicubic_torch_aa_pooled(image, layout.width as u32, layout.height as u32)
                .into_rgb8()
                .into_raw(),
        );
        write_wire_bands(&resized.0, layout, params, writer, band);
    } else {
        let data = layout.pixels(image.rgb()?, source_w, source_h, pixels.filter)?;
        write_wire_bands(&data, layout, params, writer, band);
    }
    layout.write_positions(positions);
    Ok(layout.num_patches() / (params.pool * params.pool))
}

/// Whether frame `index` shares a resize kernel with `index + 1` inside an unbroken equal-size run.
fn shares_with_next<F: RgbSource>(frames: &[F], index: usize, pixels: &Pixels) -> bool {
    pixels.do_resize
        && pixels.filter == FilterType::CatmullRom
        && frames
            .get(index + 1)
            .is_some_and(|next| next.dimensions() == frames[index].dimensions())
}

/// Validate every frame's layout and RGB byte length in frame order before any resize runs.
fn preflight_layouts<F: RgbSource>(
    frames: &[F],
    params: Params,
    pixels: &Pixels,
) -> Result<Vec<Layout>, TransformError> {
    let mut layouts = Vec::new();
    layouts.try_reserve_exact(frames.len()).map_err(refused)?;
    for frame in frames {
        let (src_w, src_h) = frame.dimensions();
        layouts.push(Layout::new(src_w as usize, src_h as usize, params, pixels)?);
        frame.validate_rgb()?;
    }
    Ok(layouts)
}

/// Encode a batch of images or frames along the first dimension.
fn stack<F: RgbSource>(
    frames: &[F],
    params: Params,
    pixels: &Pixels,
) -> Result<(Array3<f32>, ModelSpecificValue, Vec<usize>), TransformError> {
    let count = frames.len();
    let (max_patches, patch_pixels) = (params.max_patches(), params.patch_pixels());
    let frame_values = max_patches.checked_mul(patch_pixels).ok_or_else(|| {
        TransformError::ReserveRefused("Gemma 4 patch batch size overflow".into())
    })?;
    let elements = frame_values.checked_mul(count).ok_or_else(|| {
        TransformError::ReserveRefused("Gemma 4 patch batch size overflow".into())
    })?;
    let pos_per_frame = max_patches * 2;
    let pos_len = pos_per_frame.checked_mul(count).ok_or_else(|| {
        TransformError::ReserveRefused("Gemma 4 patch batch size overflow".into())
    })?;
    // Reserve ahead of preflight to keep `ReserveRefused` before frame `ShapeError`; zero-fill
    // cold storage only after preflight so malformed batches pay no batch-wide clear.
    let mut values = scratch::try_reserve_f32_for_whole_write(elements).map_err(refused)?;
    let layouts = match preflight_layouts(frames, params, pixels) {
        Ok(layouts) => layouts,
        Err(error) => {
            // Return only a populated pooled buffer so fresh len-0 storage cannot evict warm ones.
            if !values.is_empty() {
                scratch::give_f32(values);
            }
            return Err(error);
        }
    };
    if values.len() >= elements {
        values.truncate(elements);
    } else {
        values.resize(elements, 0.0);
    }
    let mut encoder = BatchEncoder::new(params, pixels);
    for (index, ((frame, layout), band)) in frames
        .iter()
        .zip(&layouts)
        .zip(values.chunks_exact_mut(frame_values))
        .enumerate()
    {
        let share = shares_with_next(frames, index, pixels);
        encoder.encode(frame, layout, share, band)?;
    }
    // Release resize kernels and writer tables before allocating `positions` to keep peak live
    // bytes below the per-frame resize peak.
    drop(encoder);
    let mut positions = Vec::new();
    positions.try_reserve_exact(pos_len).map_err(refused)?;
    positions.resize(pos_len, 0);
    let pool_area = params.pool * params.pool;
    let mut tokens = Vec::with_capacity(count);
    for (layout, pos) in layouts
        .iter()
        .zip(positions.chunks_exact_mut(pos_per_frame))
    {
        layout.write_positions(pos);
        tokens.push(layout.num_patches() / pool_area);
    }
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
    let (tensor, positions, tokens) = stack(frames, params, pixels)?;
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
        debug_assert_eq!(writer.element_size(), dtype.element_size());
        TransformError::if_empty(images)?;
        let params = self.params_for(Modality::Image)?;
        let (max_patches, patch_pixels) = (params.max_patches(), params.patch_pixels());
        let band_bytes = max_patches
            .checked_mul(patch_pixels)
            .and_then(|elements| elements.checked_mul(writer.element_size()))
            .ok_or_else(|| TransformError::ReserveRefused("Gemma 4 wire size overflow".into()))?;
        let wire_len = band_bytes
            .checked_mul(images.len())
            .ok_or_else(|| TransformError::ReserveRefused("Gemma 4 wire size overflow".into()))?;
        // `ReserveRefused` outranks `ShapeError` for a length no allocation can hold.
        if wire_len > isize::MAX as usize {
            let mut probe = Vec::<u8>::new();
            probe.try_reserve_exact(wire_len).map_err(refused)?;
        }
        let layouts = preflight_layouts(images, params, &self.pixels)?;
        // A pooled buffer: its bytes are a previous request's until the bands
        // below, padding included, are written.
        let mut wire = PooledFrame(buffer_pool::try_take(wire_len).map_err(refused)?);
        let mut positions = vec![0_i64; images.len() * max_patches * 2];
        let mut tokens = Vec::with_capacity(images.len());
        for (((image, layout), band), positions) in images
            .iter()
            .zip(&layouts)
            .zip(wire.0.chunks_exact_mut(band_bytes))
            .zip(positions.chunks_exact_mut(max_patches * 2))
        {
            tokens.push(encode_wire(
                image,
                layout,
                params,
                &self.pixels,
                writer,
                band,
                positions,
            )?);
        }
        let encoder_input = EncoderInput::wire(
            wire.take(),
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
        let (tensor, positions, tokens) = stack(images, params, &self.pixels)?;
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
        let mut values = vec![f32::NAN; params.max_patches() * params.patch_pixels()];
        let mut positions = vec![99_i64; params.max_patches() * 2];
        let mut encoder = BatchEncoder::new(params, &pipeline);
        let layout = Layout::new(width, height, params, &pipeline).unwrap();
        encoder.encode(&frame, &layout, false, &mut values).unwrap();
        layout.write_positions(&mut positions);
        let tokens = layout.num_patches() / (params.pool * params.pool);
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

    /// Reused scratch storage filled with NaN is overwritten completely, padding included.
    #[test]
    fn reused_poisoned_scratch_writes_every_patch_and_zero_padding() {
        std::thread::spawn(|| {
            let processor =
                Gemma4Processor::from_config_for(&video_config(), Modality::Video).unwrap();
            let frames = vec![gradient(320, 240, 11); 3];
            let clip = VideoClipOptions::sampled_at(2.0);
            let elements = 3 * 630 * 768;
            // Prime this thread's float pool so `give_f32` retains the poisoned buffer.
            drop(scratch::take_f32_cap(16));
            let poisoned_nan = vec![f32::from_bits(0x7fc0_1234); elements];
            let planted_nan = poisoned_nan.as_ptr();
            scratch::give_f32(poisoned_nan);
            let first = processor.preprocess_video(&frames, &clip).unwrap();
            assert_eq!(
                first.encoder_input.as_f32().as_ptr(),
                planted_nan,
                "the NaN-poisoned buffer must be reused"
            );
            let first_bits: Vec<u32> = first
                .encoder_input
                .as_f32()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert!(
                first_bits.iter().all(|&b| !f32::from_bits(b).is_nan()),
                "no stale NaN may survive"
            );
            // Frame 0 has 567 real patches; patches 567..630 must be exact +0.0.
            assert!(
                first_bits[567 * 768..630 * 768].iter().all(|&b| b == 0),
                "padding must be overwritten with +0.0"
            );
            let poisoned_val = vec![42.0_f32; elements];
            let planted_val = poisoned_val.as_ptr();
            scratch::give_f32(poisoned_val);
            let second = processor.preprocess_video(&frames, &clip).unwrap();
            assert_eq!(
                second.encoder_input.as_f32().as_ptr(),
                planted_val,
                "the 42.0-poisoned buffer must be reused"
            );
            let second_bits: Vec<u32> = second
                .encoder_input
                .as_f32()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(first_bits, second_bits);

            // Second run with patch_size = 24 (> PATCH_STACK_BYTES) exercises the per-row writer
            // branch on uncleared poisoned storage as well.
            let cfg24: PreProcessorConfig = serde_json::from_value(serde_json::json!({
                "patch_size": 24,
                "video_processor_type": "Gemma4VideoProcessor"
            }))
            .unwrap();
            let proc24 = Gemma4Processor::from_config_for(&cfg24, Modality::Video).unwrap();
            let frames24 = vec![gradient(320, 240, 13); 2];
            let elems24 = 2 * 630 * (24 * 24 * 3);
            let clean24 = proc24.preprocess_video(&frames24, &clip).unwrap();
            let clean24_bits: Vec<u32> = clean24
                .encoder_input
                .as_f32()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let poisoned24 = vec![f32::from_bits(0x7fc0_1234); elems24];
            let planted24 = poisoned24.as_ptr();
            scratch::give_f32(poisoned24);
            let dirty24 = proc24.preprocess_video(&frames24, &clip).unwrap();
            assert_eq!(
                dirty24.encoder_input.as_f32().as_ptr(),
                planted24,
                "the patch_size=24 poisoned buffer must be reused"
            );
            let dirty24_bits: Vec<u32> = dirty24
                .encoder_input
                .as_f32()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(dirty24_bits, clean24_bits);
        })
        .join()
        .unwrap();
    }

    /// Mixed-size batches (including transposed equal-byte sizes) never reuse the wrong kernel.
    #[test]
    fn mixed_size_batches_match_single_image_resizes() {
        let processor = Gemma4Processor::from_config_for(&image_config(), Modality::Image).unwrap();
        let a = gradient(120, 80, 1);
        let b = gradient(80, 120, 2);
        let c = gradient(192, 108, 3);
        let batches = [vec![&a, &b], vec![&a, &a, &b, &b], vec![&a, &b, &c, &a]];
        for batch in batches {
            let stacked = processor.preprocess(&batch).unwrap();
            let stacked_vals = stacked.encoder_input.as_f32();
            for (idx, image) in batch.iter().enumerate() {
                let single = processor.preprocess(&[*image]).unwrap();
                assert_eq!(
                    stacked_vals.index_axis(ndarray::Axis(0), idx),
                    single
                        .encoder_input
                        .as_f32()
                        .index_axis(ndarray::Axis(0), 0),
                    "frame {idx} of batch len {}",
                    batch.len()
                );
            }
        }
    }

    /// Distinct per-channel norms, non-bicubic filters, and non-default patch sizes stay exact.
    #[test]
    fn distinct_channels_non_bicubic_filters_and_other_patch_sizes_stay_exact() {
        let clip = VideoClipOptions::sampled_at(2.0);
        // 1. Distinct per-channel normalization takes the per-channel LUT path; check the whole
        // tensor (all patches, rows, pixels with distinct RGB channels, and zero padding).
        let norm_cfg: PreProcessorConfig = serde_json::from_value(serde_json::json!({
            "do_normalize": true,
            "do_resize": false,
            "image_mean": [0.2, 0.5, 0.8],
            "image_std": [0.4, 0.5, 0.6],
            "video_processor_type": "Gemma4VideoProcessor"
        }))
        .unwrap();
        let norm_proc = Gemma4Processor::from_config_for(&norm_cfg, Modality::Video).unwrap();
        let (width, height) = (96_usize, 48_usize);
        let pixels = gradient_rgb(width, height, 5);
        // Confirm pixel (1, 0) carries three distinct bytes so channel swaps cannot pass.
        assert_ne!(pixels[3], pixels[4]);
        assert_ne!(pixels[4], pixels[5]);
        let frame_ref = RgbFrameRef {
            width: width as u32,
            height: height as u32,
            data: &pixels,
        };
        let norm_out = norm_proc
            .preprocess_video_rgb(&[frame_ref, frame_ref], &clip)
            .unwrap();
        let lut = pixel_norm(&norm_cfg).unwrap().table_f32();
        let video_params = Params::from_config(&norm_cfg, true).unwrap();
        let (patch, patch_pixels) = (video_params.patch, video_params.patch_pixels());
        let (grid_w, grid_h) = (width / patch, height / patch);
        let frame_elems = video_params.max_patches() * patch_pixels;
        let mut expected_frame = vec![0.0_f32; frame_elems];
        for patch_y in 0..grid_h {
            for patch_x in 0..grid_w {
                for dy in 0..patch {
                    for dx in 0..patch {
                        for (channel, table) in lut.iter().enumerate() {
                            let source = ((patch_y * patch + dy) * width + patch_x * patch + dx)
                                * CHANNELS
                                + channel;
                            let index = (patch_y * grid_w + patch_x) * patch_pixels
                                + (dy * patch + dx) * CHANNELS
                                + channel;
                            expected_frame[index] = table[pixels[source] as usize];
                        }
                    }
                }
            }
        }
        let mut expected = Vec::with_capacity(2 * frame_elems);
        expected.extend_from_slice(&expected_frame);
        expected.extend_from_slice(&expected_frame);
        let actual_bits: Vec<u32> = norm_out
            .encoder_input
            .as_f32()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let expected_bits: Vec<u32> = expected.iter().map(|v| v.to_bits()).collect();
        assert_eq!(actual_bits, expected_bits);

        // 2. Non-bicubic filters (Triangle = 2, Nearest = 0) never enter ClipBicubic::torch_aa.
        for resample in [0_u64, 2] {
            let cfg: PreProcessorConfig = serde_json::from_value(serde_json::json!({
                "resample": resample,
                "video_processor_type": "Gemma4VideoProcessor"
            }))
            .unwrap();
            let proc = Gemma4Processor::from_config_for(&cfg, Modality::Video).unwrap();
            let frames = [gradient(120, 90, 3), gradient(120, 90, 7)];
            let multi = proc.preprocess_video(&frames, &clip).unwrap();
            for (idx, frame) in frames.iter().enumerate() {
                let single = proc
                    .preprocess_video(std::slice::from_ref(frame), &clip)
                    .unwrap();
                assert_eq!(
                    multi
                        .encoder_input
                        .as_f32()
                        .index_axis(ndarray::Axis(0), idx),
                    single
                        .encoder_input
                        .as_f32()
                        .index_axis(ndarray::Axis(0), 0),
                    "resample={resample} frame {idx}"
                );
            }
        }

        // 3. Patch sizes below (8) and above (24) the 16x16 stack buffer match one-pass wire.
        for patch_size in [8_usize, 24] {
            let cfg: PreProcessorConfig = serde_json::from_value(serde_json::json!({
                "patch_size": patch_size,
                "video_processor_type": "Gemma4VideoProcessor"
            }))
            .unwrap();
            let proc = Gemma4Processor::from_config_for(&cfg, Modality::Video).unwrap();
            let frames = [gradient(120, 90, 4), gradient(120, 90, 9)];
            let multi = proc.preprocess_video(&frames, &clip).unwrap();
            for (idx, frame) in frames.iter().enumerate() {
                let single = proc
                    .preprocess_video(std::slice::from_ref(frame), &clip)
                    .unwrap();
                assert_eq!(
                    multi
                        .encoder_input
                        .as_f32()
                        .index_axis(ndarray::Axis(0), idx),
                    single
                        .encoder_input
                        .as_f32()
                        .index_axis(ndarray::Axis(0), 0),
                    "patch_size={patch_size} frame {idx}"
                );
            }
            let img_proc = Gemma4Processor::from_config_for(&cfg, Modality::Image).unwrap();
            let refs = [&frames[0], &frames[1]];
            let two_pass = img_proc.preprocess(&refs).unwrap();
            let one_pass = img_proc
                .preprocess_wire(&refs, EncoderDtype::Float32)
                .unwrap()
                .unwrap();
            assert_eq!(
                two_pass.encoder_input.write_as(EncoderDtype::Float32),
                one_pass.encoder_input.write_as(EncoderDtype::Float32),
                "patch_size={patch_size} wire parity"
            );
        }
    }

    /// Malformed borrowed frames fail with `ShapeError` before any kernel work.
    #[test]
    fn malformed_video_frames_return_shape_errors_before_kernel_work() {
        let processor = Gemma4Processor::from_config_for(&video_config(), Modality::Video).unwrap();
        let clip = VideoClipOptions::sampled_at(2.0);
        let good_data = vec![12_u8; 64 * 64 * 3];
        let good = RgbFrameRef {
            width: 64,
            height: 64,
            data: &good_data,
        };
        let short = RgbFrameRef {
            width: 64,
            height: 64,
            data: &[0_u8; 10],
        };
        let empty = RgbFrameRef {
            width: 64,
            height: 64,
            data: &[],
        };
        let long_data = vec![0_u8; 64 * 64 * 3 + 1];
        let long = RgbFrameRef {
            width: 64,
            height: 64,
            data: &long_data,
        };
        let huge = RgbFrameRef {
            width: 200_000,
            height: 1,
            data: &[0_u8; 3],
        };
        for frames in [
            vec![short, short],
            vec![empty, empty],
            vec![long, long],
            vec![good, short],
            vec![good, empty],
            vec![huge, huge],
        ] {
            let err = processor.preprocess_video_rgb(&frames, &clip).unwrap_err();
            assert!(
                matches!(err, TransformError::ShapeError(ref msg) if msg.contains("Gemma 4 RGB frame has")),
                "{err:?}"
            );
        }
        for (w, h) in [(0_u32, 10_u32), (10, 0), (0, 0)] {
            let zero = RgbFrameRef {
                width: w,
                height: h,
                data: &[],
            };
            let err = processor
                .preprocess_video_rgb(&[zero, zero], &clip)
                .unwrap_err();
            assert!(
                matches!(err, TransformError::ShapeError(ref msg) if msg.contains("cannot resize an empty")),
                "{w}x{h}: {err:?}"
            );
        }
    }

    /// `RgbFrameRef::has_valid_rgb` and `rgb` match checked `w * h * 3` over sizes and overflow.
    #[test]
    fn rgb_frame_ref_validity_matches_rgb_across_sizes_and_overflow() {
        let buf = vec![0_u8; 64 * 64 * 3 + 3];
        for (w, h) in [
            (0_u32, 0_u32),
            (0, 5),
            (5, 0),
            (1, 1),
            (7, 13),
            (64, 64),
            (1 << 31, 1 << 31),
            (3_070_130_189, 2_002_818_875),
            (u32::MAX, u32::MAX),
        ] {
            let exact = (w as usize)
                .checked_mul(h as usize)
                .and_then(|p| p.checked_mul(CHANNELS));
            let sat = (w as usize)
                .saturating_mul(h as usize)
                .saturating_mul(CHANNELS);
            let mut lens = vec![0, 1, 3, 509];
            if let Some(n) = exact {
                if n > 0 && n <= buf.len() {
                    lens.push(n - 1);
                }
                if n <= buf.len() {
                    lens.push(n);
                }
                if n < buf.len() {
                    lens.push(n + 1);
                }
            }
            for len in lens {
                let frame = RgbFrameRef {
                    width: w,
                    height: h,
                    data: &buf[..len],
                };
                let expected = exact == Some(len);
                let valid = frame.has_valid_rgb();
                assert_eq!(valid, expected, "{w}x{h} len={len}");
                let res = frame.rgb();
                assert_eq!(res.is_ok(), expected, "{w}x{h} len={len}");
                if let Err(TransformError::ShapeError(msg)) = res {
                    assert_eq!(
                        msg,
                        format!("Gemma 4 RGB frame has {len} bytes, expected {sat} for {w}x{h}")
                    );
                } else if !expected {
                    panic!("expected ShapeError for {w}x{h} len={len}");
                }
            }
        }
    }

    /// `shares_with_next` matches the adjacent-run oracle across fixed, random, and off configs.
    #[test]
    fn shares_with_next_matches_adjacent_run_oracle() {
        let pixels_on = Pixels::from_config(&PreProcessorConfig::default()).unwrap();
        let pixels_no_resize =
            Pixels::from_config(&PreProcessorConfig::from_json(r#"{"do_resize":false}"#).unwrap())
                .unwrap();
        let pixels_bilinear = Pixels::from_config(
            &PreProcessorConfig::from_json(r#"{"do_resize":true,"resampling":2}"#).unwrap(),
        )
        .unwrap();
        let oracle = |sizes: &[(u32, u32)]| -> Vec<bool> {
            (0..sizes.len())
                .map(|i| i + 1 < sizes.len() && sizes[i + 1] == sizes[i])
                .collect()
        };
        let check = |batch: &[(u32, u32)], label: &str| {
            let frames: Vec<RgbFrameRef<'_>> = batch
                .iter()
                .map(|&(w, h)| RgbFrameRef {
                    width: w,
                    height: h,
                    data: &[],
                })
                .collect();
            let got: Vec<bool> = (0..frames.len())
                .map(|i| shares_with_next(&frames, i, &pixels_on))
                .collect();
            assert_eq!(got, oracle(batch), "{label}");
            for off in [&pixels_no_resize, &pixels_bilinear] {
                assert!(
                    (0..frames.len()).all(|i| !shares_with_next(&frames, i, off)),
                    "{label} disabled"
                );
            }
        };
        for batch in [
            vec![],
            vec![(64, 64)],
            vec![(64, 64); 8],
            vec![(64, 64), (64, 65), (65, 64), (65, 65)],
            vec![(10, 20), (10, 20), (30, 40), (50, 60)],
            vec![(10, 20), (30, 40), (10, 20), (50, 60), (30, 40)],
        ] {
            check(&batch, "fixed");
        }
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 32) as u32
        };
        for case in 0..256_usize {
            let len = (case % 64) + 1;
            let pool = (case % 16) + 1;
            let batch: Vec<(u32, u32)> = (0..len)
                .map(|_| {
                    let id = next() % pool as u32;
                    (100 + (id % 5), 200 + (id / 5))
                })
                .collect();
            check(&batch, "random");
        }
    }

    /// Reusing a dirty thread-local `f32` buffer across 4->2, 2->2, and 2->4 clips matches fresh
    /// threads in shape and bytes (including zero padding) with pointer-pinned reuse.
    #[test]
    fn pooled_f32_scratch_reuse_matches_fresh_thread_across_frame_counts() {
        const POISON_BITS: u32 = 0xA5A5_A5A5;

        let clip = VideoClipOptions::sampled_at(2.0);
        // 48x48 resizes to 384x384 (576 patches of 630), leaving 54 zero-padding patches/frame.
        let raw: Vec<u8> = (0..48 * 48 * 3)
            .map(|i| ((i * 19 + 7) % 251) as u8)
            .collect();
        let fresh_run = |n: usize| -> (Vec<usize>, Vec<u8>) {
            let raw_c = raw.clone();
            std::thread::spawn(move || {
                let proc = Gemma4Processor::from_config_for(&video_config(), Modality::Video)
                    .expect("video processor");
                let frame = RgbFrameRef {
                    width: 48,
                    height: 48,
                    data: &raw_c,
                };
                let frames = vec![frame; n];
                let out = proc.preprocess_video_rgb(&frames, &clip).expect("fresh");
                let shape = out.encoder_input.shape().to_vec();
                let bytes = out.encoder_input.write_as(EncoderDtype::Float32);
                (shape, bytes)
            })
            .join()
            .expect("fresh thread")
        };
        let (shape2, gold2) = fresh_run(2);
        let (shape4, gold4) = fresh_run(4);
        assert_eq!(shape2, vec![2, 630, 768]);
        assert_eq!(shape4, vec![4, 630, 768]);

        let raw_t = raw;
        std::thread::spawn(move || {
            let proc = Gemma4Processor::from_config_for(&video_config(), Modality::Video)
                .expect("video processor");
            let frame = RgbFrameRef {
                width: 48,
                height: 48,
                data: &raw_t,
            };
            let check_and_poison = |mut out: PreprocessedEncoderInputs,
                                    want_shape: &[usize],
                                    want_bytes: &[u8],
                                    expect_ptr: Option<*const f32>,
                                    label: &str|
             -> *const f32 {
                assert_eq!(out.encoder_input.shape(), want_shape, "{label} shape");
                let got_bytes = out.encoder_input.write_as(EncoderDtype::Float32);
                assert_eq!(got_bytes, want_bytes, "{label} bytes");
                let ptr = match &mut out.encoder_input {
                    EncoderInput::F32(arr) => {
                        let ptr = arr.as_ptr();
                        if let Some(prev) = expect_ptr {
                            assert_eq!(ptr, prev, "{label} must reuse pooled f32 buffer");
                        }
                        let slice = arr.as_slice().expect("contiguous");
                        assert!(
                            !slice.iter().any(|v| v.to_bits() == POISON_BITS),
                            "{label} stale poison"
                        );
                        for frame_band in arr.outer_iter() {
                            let band = frame_band.as_slice().expect("contiguous");
                            assert!(
                                band[576 * 768..].iter().all(|v| v.to_bits() == 0),
                                "{label} padding must be zero"
                            );
                        }
                        arr.fill(f32::from_bits(POISON_BITS));
                        ptr
                    }
                    _ => panic!("{label}: expected F32"),
                };
                drop(
                    out.encoder_input
                        .into_bytes_as(EncoderDtype::Float32)
                        .expect("return to F32_LOCAL"),
                );
                ptr
            };

            // 4 -> 2 (shrink: pins `values.truncate(elements)`).
            let out4 = proc
                .preprocess_video_rgb(&[frame; 4], &clip)
                .expect("initial 4-frame");
            let ptr4 = check_and_poison(out4, &shape4, &gold4, None, "init_4");

            let out2 = proc
                .preprocess_video_rgb(&[frame; 2], &clip)
                .expect("shrink 4->2");
            let ptr2 = check_and_poison(out2, &shape2, &gold2, Some(ptr4), "shrink_4_to_2");

            // 2 -> 2 (equal size into dirty 0xA5 buffer).
            let out2_eq = proc
                .preprocess_video_rgb(&[frame; 2], &clip)
                .expect("equal 2->2");
            let ptr2_eq = check_and_poison(out2_eq, &shape2, &gold2, Some(ptr2), "equal_2_to_2");

            // 2 -> 4 (grow len back within kept 4-frame capacity: pins `values.resize`).
            let out4_grow = proc
                .preprocess_video_rgb(&[frame; 4], &clip)
                .expect("grow 2->4");
            let _ = check_and_poison(out4_grow, &shape4, &gold4, Some(ptr2_eq), "grow_2_to_4");

            // Over-cap reservation fits `usize` but exceeds `isize::MAX` -> `CapacityOverflow`.
            #[cfg(target_pointer_width = "64")]
            const OVERFLOW_PATCH: usize = 1 << 27;
            #[cfg(target_pointer_width = "32")]
            const OVERFLOW_PATCH: usize = 1 << 11;
            let huge_cfg = PreProcessorConfig::from_json(&format!(
                r#"{{"patch_size":{OVERFLOW_PATCH},"pooling_kernel_size":1,"max_soft_tokens":70,"video_processor_type":"Gemma4VideoProcessor"}}"#
            ))
            .expect("huge cfg");
            let huge_proc =
                Gemma4Processor::from_config_for(&huge_cfg, Modality::Video).expect("huge proc");
            let bad = RgbFrameRef {
                width: 64,
                height: 64,
                data: &[],
            };
            let over_res = huge_proc.preprocess_video_rgb(&[bad], &clip);
            assert!(
                matches!(
                    over_res,
                    Err(TransformError::ReserveRefused(ref msg))
                        if msg.contains("exceeded the collection's maximum")
                ),
                "expected CapacityOverflow ReserveRefused, got {over_res:?}"
            );
        })
        .join()
        .expect("reuse thread");
    }

    #[test]
    fn write_wire_bands_matches_reference_at_single_row_last_band_and_large_patch() {
        fn reference_band<W: StripWriter>(
            data: &[u8],
            layout: &Layout,
            params: Params,
            writer: &W,
        ) -> Vec<u8> {
            let run = params.patch * CHANNELS;
            let run_bytes = run * writer.element_size();
            let row_bytes = layout.width * CHANNELS;
            let total_bytes = params.max_patches() * params.patch_pixels() * writer.element_size();
            let mut expected = vec![0_u8; total_bytes];
            let mut written = 0;
            for patch_y in 0..layout.grid_h {
                for patch_x in 0..layout.grid_w {
                    for dy in 0..params.patch {
                        let src = (patch_y * params.patch + dy) * row_bytes + patch_x * run;
                        writer.write_run(
                            &mut expected[written..written + run_bytes],
                            &data[src..src + run],
                            0,
                        );
                        written += run_bytes;
                    }
                }
            }
            expected
        }

        for (patch, grid_w, grid_h, extra_patches) in [(16, 4, 1, 2), (16, 3, 5, 4), (24, 2, 2, 1)]
        {
            let params = Params {
                patch,
                pool: 1,
                max_soft_tokens: grid_w * grid_h + extra_patches,
            };
            let layout = Layout {
                height: grid_h * patch,
                width: grid_w * patch,
                grid_h,
                grid_w,
            };
            let data: Vec<u8> = (0..layout.height * layout.width * CHANNELS)
                .map(|i| ((i * 37 + 13) % 251) as u8)
                .collect();
            let norm = PixelNorm {
                scale: 1.0 / 255.0,
                offset: [0.0; 3],
                divisor: [1.0; 3],
                channel_block: 1,
            };
            for dtype in [
                EncoderDtype::Float32,
                EncoderDtype::Float16,
                EncoderDtype::BFloat16,
            ] {
                let writer = WireWriter::new(&norm, dtype)
                    .unwrap_or_else(|| panic!("wire writer patch={patch} dtype={dtype:?}"));
                let total_bytes =
                    params.max_patches() * params.patch_pixels() * writer.element_size();
                let mut got = vec![0xa5_u8; total_bytes];
                write_wire_bands(&data, &layout, params, &writer, &mut got);
                let expected = reference_band(&data, &layout, params, &writer);
                assert_eq!(
                    got, expected,
                    "patch={patch} grid={grid_w}x{grid_h} dtype={dtype:?}"
                );
            }
            if let Some(formula) = F16FormulaVerdict::for_norm(&norm).formula() {
                let total_bytes =
                    params.max_patches() * params.patch_pixels() * formula.element_size();
                let mut got = vec![0xa5_u8; total_bytes];
                write_wire_bands(&data, &layout, params, &formula, &mut got);
                let writer = WireWriter::new(&norm, EncoderDtype::Float16)
                    .unwrap_or_else(|| panic!("f16 writer patch={patch}"));
                let expected = reference_band(&data, &layout, params, &writer);
                assert_eq!(
                    got, expected,
                    "F16Formula mismatch patch={patch} grid={grid_w}x{grid_h}"
                );
            }
        }
    }

    #[test]
    #[should_panic(expected = "Gemma 4 RGB buffer length")]
    fn write_wire_bands_panics_on_short_source() {
        let params = Params {
            patch: 16,
            pool: 1,
            max_soft_tokens: 70,
        };
        let layout = Layout {
            height: 16,
            width: 32,
            grid_h: 1,
            grid_w: 2,
        };
        let norm = PixelNorm {
            scale: 1.0 / 255.0,
            offset: [0.0; 3],
            divisor: [1.0; 3],
            channel_block: 1,
        };
        let writer = WireWriter::new(&norm, EncoderDtype::BFloat16).expect("bf16 writer");
        let mut band = vec![0xa5_u8; params.max_patches() * params.patch_pixels() * 2];
        let short_data = vec![0_u8; layout.height * layout.width * CHANNELS - 1];
        write_wire_bands(&short_data, &layout, params, &writer, &mut band);
    }

    #[test]
    fn pooled_frame_recycles_on_drop_and_releases_on_take() {
        static MINE: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        let cap = 1_usize << 19;
        buffer_pool::with_pool(&MINE, || {
            let _ = MINE.trim_if_quiet() + MINE.trim_if_quiet();
            assert_eq!(MINE.held(), 0);
            drop(PooledFrame(Vec::with_capacity(cap)));
            assert_eq!(MINE.held(), cap, "drop must return the pooled buffer");
            let taken = PooledFrame(buffer_pool::take(cap)).take();
            assert_eq!(taken.capacity(), cap);
            assert_eq!(
                MINE.held(),
                0,
                "take must transfer ownership without recycling on drop"
            );
            drop(taken);
        });
    }

    #[test]
    fn preprocess_into_wire_recycles_wire_and_frame_on_writer_panic() {
        use crate::vision::execution::on_caller;

        static UNWIND_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        static FRESH_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        struct PanickingWriter;
        impl StripWriter for PanickingWriter {
            fn element_size(&self) -> usize {
                EncoderDtype::BFloat16.element_size()
            }
            fn write_run(&self, _dst: &mut [u8], _src: &[u8], _channel: usize) {
                panic!("simulated strip writer unwind");
            }
        }

        let processor = Gemma4Processor::from_config_for(&image_config(), Modality::Image)
            .expect("image processor");
        let params = processor.params_for(Modality::Image).expect("image params");
        let img = DynamicImage::ImageRgb8(
            RgbImage::from_raw(640, 480, gradient_rgb(640, 480, 1)).expect("640x480 rgb"),
        );
        let layout = Layout::new(640, 480, params, &processor.pixels).expect("640x480 layout");
        assert_ne!(
            (layout.width, layout.height),
            (640, 480),
            "640x480 must enter pooled bicubic resize"
        );
        let wire_len = params.max_patches() * params.patch_pixels() * 2;
        let frame_len = layout.width * layout.height * CHANNELS;
        let wire_cap = buffer_pool::allocation_capacity(wire_len);
        let frame_cap = buffer_pool::allocation_capacity(frame_len);
        assert_ne!(
            wire_cap, frame_cap,
            "wire and frame must occupy distinct pool classes"
        );

        let fresh_bytes = buffer_pool::with_pool(&FRESH_POOL, || {
            let _ = FRESH_POOL.trim_if_quiet() + FRESH_POOL.trim_if_quiet();
            let res = on_caller(|| processor.preprocess_wire(&[&img], EncoderDtype::BFloat16))
                .expect("bf16 wire road")
                .expect("fresh preprocess_wire");
            let bytes = res.encoder_input.write_as(EncoderDtype::BFloat16);
            let _ = FRESH_POOL.trim_if_quiet() + FRESH_POOL.trim_if_quiet();
            bytes
        });

        buffer_pool::with_pool(&UNWIND_POOL, || {
            let _ = UNWIND_POOL.trim_if_quiet() + UNWIND_POOL.trim_if_quiet();
            assert_eq!(UNWIND_POOL.held(), 0);
            let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = on_caller(|| {
                    processor.preprocess_into_wire(
                        &[&img],
                        EncoderDtype::BFloat16,
                        &PanickingWriter,
                    )
                });
            }));
            assert!(unwound.is_err(), "PanickingWriter must unwind");

            let held_after_unwind = UNWIND_POOL.held();
            assert!(
                held_after_unwind >= wire_cap,
                "wire buffer was not recycled on unwind: held={held_after_unwind} wire_cap={wire_cap}"
            );
            let took_wire = buffer_pool::try_take(wire_len).expect("take recycled wire");
            assert_eq!(took_wire.capacity(), wire_cap);
            assert_eq!(
                UNWIND_POOL.held(),
                held_after_unwind - wire_cap,
                "wire class was not returned to UNWIND_POOL on unwind"
            );
            #[cfg(target_arch = "x86_64")]
            {
                let held_before_frame = UNWIND_POOL.held();
                assert!(
                    held_before_frame >= frame_cap,
                    "resized frame was not recycled on unwind: held={held_before_frame} frame_cap={frame_cap}"
                );
                let took_frame = buffer_pool::try_take(frame_len).expect("take recycled frame");
                assert_eq!(took_frame.capacity(), frame_cap);
                assert_eq!(
                    UNWIND_POOL.held(),
                    held_before_frame - frame_cap,
                    "frame class was not returned to UNWIND_POOL on unwind"
                );
                buffer_pool::recycle(took_frame);
            }
            buffer_pool::recycle(took_wire);

            let recovered =
                on_caller(|| processor.preprocess_wire(&[&img], EncoderDtype::BFloat16))
                    .expect("bf16 wire road")
                    .expect("good request after unwind");
            assert_eq!(
                recovered.encoder_input.write_as(EncoderDtype::BFloat16),
                fresh_bytes,
                "pool must produce identical bytes after unwind"
            );
            let _ = UNWIND_POOL.trim_if_quiet() + UNWIND_POOL.trim_if_quiet();
            assert_eq!(UNWIND_POOL.held(), 0);
        });
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[test]
    fn non_x86_oversized_frame_does_not_decrement_pool_over_counter() {
        static OVER_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        const POST_RESIZE_SENTINEL: &str = "post-resize writer element_size sentinel";
        struct DummyWriter;
        impl StripWriter for DummyWriter {
            fn element_size(&self) -> usize {
                std::panic::panic_any(POST_RESIZE_SENTINEL);
            }
            fn write_run(&self, _dst: &mut [u8], _src: &[u8], _channel: usize) {
                panic!("element_size panics before write_run");
            }
        }

        let processor = Gemma4Processor::from_config_for(&image_config(), Modality::Image)
            .expect("image processor");
        let params = Params {
            patch: 16,
            pool: 1,
            max_soft_tokens: 174_763,
        };
        // 16 * 2_796_208 * 3 = 134,217,984 B > buffer_pool::LARGEST (128 MiB).
        let layout = Layout {
            width: 16,
            height: 2_796_208,
            grid_w: 1,
            grid_h: 174_763,
        };
        let img =
            DynamicImage::ImageRgb8(RgbImage::from_raw(1, 1, vec![10, 20, 30]).expect("1x1 rgb"));
        let over_len = buffer_pool::LARGEST + 4096;
        buffer_pool::with_pool(&OVER_POOL, || {
            let _ = OVER_POOL.trim_if_quiet() + OVER_POOL.trim_if_quiet();
            let first = buffer_pool::try_take(over_len).expect("first over");
            let second = buffer_pool::try_take(over_len).expect("second over");
            let over_cap = first.capacity();
            buffer_pool::recycle(first);
            assert_eq!(
                OVER_POOL.held(),
                over_cap,
                "waiting over buffer must stay held"
            );

            let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut empty_band = [];
                let mut positions = [];
                let _ = encode_wire(
                    &img,
                    &layout,
                    params,
                    &processor.pixels,
                    &DummyWriter,
                    &mut empty_band,
                    &mut positions,
                );
            }));
            let payload = unwound.expect_err("writer.element_size must unwind after resize");
            assert_eq!(
                payload.downcast_ref::<&str>().copied(),
                Some(POST_RESIZE_SENTINEL),
                "unwind must come from post-resize writer.element_size"
            );
            assert_eq!(
                OVER_POOL.held(),
                over_cap,
                "non-x86 oversized frame must not recycle into pool or evict waiting over buffer"
            );
            buffer_pool::recycle(second);
            let _ = OVER_POOL.trim_if_quiet() + OVER_POOL.trim_if_quiet();
            assert_eq!(OVER_POOL.held(), 0);
        });
    }
}
