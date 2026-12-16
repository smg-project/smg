//! HEIF, HEIC, and AVIF header inspection and pooled decoding backed by `libheif-rs`.
//!
//! Decodes directly into `media`'s buffer pool rather than going through `libheif-rs`'s built-in
//! `image` integration:
//! - Converts >8-bit (10/12-bit) samples to full-range 8-bit via
//!   `DecodingOptions::set_convert_hdr_to_8bit(true)` instead of returning unscaled `Rgb16`/`Rgba16`.
//! - Enables `DecodingOptions::set_strict_decoding(true)` so broken or missing grid tiles fail
//!   instead of silently producing black blocks.
//! - Copies planar `planes.y` for monochrome (`L8`) images and promotes monochrome-with-alpha to
//!   `Rgba8` via `libheif`.
//! - Enforces `image::Limits` and the peak decode budget on `HeifContext`'s `SecurityLimits`
//!   before container parsing and before codec decoding.
//! - Defers pooled destination allocation until after `LibHeif::decode` frees its source and
//!   color-conversion intermediate planes.

mod peak_memory;

use std::{error::Error, io::Cursor};

use image::{
    error::{DecodingError, ImageFormatHint, LimitError, LimitErrorKind},
    ColorType, DynamicImage, GrayImage, ImageError, ImageResult, LimitSupport, Limits, RgbImage,
    RgbaImage,
};
use libheif_rs::{
    ColorSpace, DecodingOptions, HeifContext, HeifError, HeifErrorCode, HeifErrorSubCode, Image,
    ImageHandle, LibHeif, Plane, Planes, RgbChroma, SecurityLimits, StreamReader,
};
pub(super) use peak_memory::pooled_destination_charge;
#[cfg(test)]
pub(super) use peak_memory::HeifPeakEstimate;
#[cfg(not(test))]
use peak_memory::HeifPeakEstimate;
use peak_memory::{estimate_peak_decode_bytes, MAX_GRID_DECODING_THREADS};
#[cfg(test)]
pub(super) use peak_memory::{
    estimate_peak_decode_bytes_for_layout, libheif_plane_alloc_bytes, HeifItemLayout,
    HeifPeakLayout,
};

/// Minimum length of an ISOBMFF `ftyp` box header (4-byte size + `ftyp` + major brand + version).
const FTYP_HEADER_LEN: usize = 16;

/// ISOBMFF `ftyp` major or compatible brands handled by this module:
/// HEIF (`mif1`, `mif2`, `mif3`, `msf1`, `jpgs`, `j2ki`), HEIC (`heic`, `heix`, `hevc`, `hevx`),
/// and AVIF (`avif`, `avis`).
const HEIF_BRANDS: &[[u8; 4]] = &[
    *b"mif1", *b"mif2", *b"mif3", *b"msf1", *b"jpgs", *b"j2ki", *b"heic", *b"heix", *b"hevc",
    *b"hevx", *b"avif", *b"avis",
];

/// Header metadata and peak pixel-buffer estimate for a HEIF, HEIC, or AVIF container.
#[derive(Debug)]
pub(super) struct HeifHeaderInfo {
    /// Post-transformation output width and height.
    pub(super) dimensions: (u32, u32),
    /// 8-bit `ColorType` emitted by `decode_into_pool`.
    pub(super) color_type: ColorType,
    /// Peak live pixel-buffer bytes across `libheif` decoding and pooled row copy.
    pub(super) peak_decode_bytes: usize,
}

/// Closed set of 8-bit pixel layouts emitted by this decoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OutputFormat {
    L8,
    Rgb8,
    Rgba8,
}

impl OutputFormat {
    /// Selects the 8-bit output format for a primary image's preferred color space and alpha flag.
    ///
    /// Monochrome images with alpha are promoted to `Rgba8` so `libheif` handles alpha depth
    /// matching and interleaving in one conversion pass.
    fn from_source(color_space: ColorSpace, has_alpha: bool) -> ImageResult<Self> {
        let is_monochrome = match color_space {
            ColorSpace::Monochrome => true,
            ColorSpace::YCbCr(_) | ColorSpace::Rgb(_) | ColorSpace::Undefined => false,
            #[expect(
                deprecated,
                reason = "reject legacy NonVisual variant alongside Custom and FilterArray"
            )]
            ColorSpace::NonVisual | ColorSpace::Custom | ColorSpace::FilterArray => {
                return Err(decoding_error(
                    "container does not contain visual image data",
                ));
            }
            _ => false,
        };
        Ok(match (is_monochrome, has_alpha) {
            (true, false) => Self::L8,
            (false, false) => Self::Rgb8,
            (_, true) => Self::Rgba8,
        })
    }

    const fn color_type(self) -> ColorType {
        match self {
            Self::L8 => ColorType::L8,
            Self::Rgb8 => ColorType::Rgb8,
            Self::Rgba8 => ColorType::Rgba8,
        }
    }

    const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::L8 => 1,
            Self::Rgb8 => 3,
            Self::Rgba8 => 4,
        }
    }

    const fn storage_bits_per_pixel(self) -> u8 {
        match self {
            Self::L8 => 8,
            Self::Rgb8 => 24,
            Self::Rgba8 => 32,
        }
    }

    const fn target_color_space(self) -> ColorSpace {
        match self {
            Self::L8 => ColorSpace::Monochrome,
            Self::Rgb8 => ColorSpace::Rgb(RgbChroma::Rgb),
            Self::Rgba8 => ColorSpace::Rgb(RgbChroma::Rgba),
        }
    }

    fn extract_plane<'a>(self, planes: &'a Planes<&'a [u8]>) -> ImageResult<&'a Plane<&'a [u8]>> {
        match self {
            Self::L8 => planes
                .y
                .as_ref()
                .ok_or_else(|| decoding_error("monochrome image is missing Y plane")),
            Self::Rgb8 | Self::Rgba8 => planes
                .interleaved
                .as_ref()
                .ok_or_else(|| decoding_error("RGB/RGBA image is missing interleaved plane")),
        }
    }

    fn into_dynamic_image(
        self,
        width: u32,
        height: u32,
        pixels: Vec<u8>,
    ) -> ImageResult<DynamicImage> {
        let image = match self {
            Self::L8 => GrayImage::from_raw(width, height, pixels).map(DynamicImage::ImageLuma8),
            Self::Rgb8 => RgbImage::from_raw(width, height, pixels).map(DynamicImage::ImageRgb8),
            Self::Rgba8 => RgbaImage::from_raw(width, height, pixels).map(DynamicImage::ImageRgba8),
        };
        image.ok_or_else(|| {
            ImageError::Parameter(image::error::ParameterError::from_kind(
                image::error::ParameterErrorKind::DimensionMismatch,
            ))
        })
    }
}

/// Validated non-zero output geometry and byte strides for a packed 8-bit image.
#[derive(Clone, Copy)]
struct OutputLayout {
    width: u32,
    height: u32,
    format: OutputFormat,
    row_size: usize,
    expected_bytes: usize,
}

impl OutputLayout {
    fn new(width: u32, height: u32, format: OutputFormat) -> ImageResult<Self> {
        if width == 0 || height == 0 {
            return Err(decoding_error("image has zero width or height"));
        }
        let row_size = usize::try_from(width)
            .ok()
            .and_then(|w| w.checked_mul(format.bytes_per_pixel()))
            .ok_or_else(|| decoding_error("image row size overflows usize"))?;
        let expected_bytes = usize::try_from(height)
            .ok()
            .and_then(|h| h.checked_mul(row_size))
            .ok_or_else(|| decoding_error("image buffer size overflows usize"))?;
        Ok(Self {
            width,
            height,
            format,
            row_size,
            expected_bytes,
        })
    }
}

/// Parsed HEIF container handle paired with its owning `HeifContext`.
///
/// Field declaration order keeps `handle` dropped before `context` (Rust drops struct fields in
/// declaration order). `decode_into_pooled_pixels` keeps decoded `Image` values strictly local
/// while borrowing `&self`, so `libheif` always releases image planes while `context` is still
/// alive (`libheif` accounts plane memory under the context's address in `sMemoryUsage`).
struct OpenedHeif<'a> {
    handle: ImageHandle,
    context: HeifContext<'a>,
    color_space: ColorSpace,
    format: OutputFormat,
}

impl<'a> OpenedHeif<'a> {
    /// Parses `bytes` under `limits` and resolves the primary image handle and 8-bit format.
    fn open(bytes: &'a [u8], limits: &Limits) -> ImageResult<Self> {
        let mut context = HeifContext::new().map_err(heif_error)?;
        context.set_max_decoding_threads(MAX_GRID_DECODING_THREADS as u32);
        apply_security_limits(&mut context, limits, None)?;
        let total_size = u64::try_from(bytes.len()).map_err(decoding_error)?;
        context
            .read_reader(Box::new(StreamReader::new(Cursor::new(bytes), total_size)))
            .map_err(heif_error)?;
        let handle = context.primary_image_handle().map_err(heif_error)?;
        let color_space = handle.preferred_decoding_colorspace().map_err(heif_error)?;
        let format = OutputFormat::from_source(color_space, handle.has_alpha_channel())?;
        Ok(Self {
            handle,
            context,
            color_space,
            format,
        })
    }

    fn output_layout(&self) -> ImageResult<OutputLayout> {
        OutputLayout::new(self.handle.width(), self.handle.height(), self.format)
    }

    fn estimate_peak(&self, bytes: &[u8]) -> ImageResult<HeifPeakEstimate> {
        estimate_peak_decode_bytes(
            &self.context,
            &self.handle,
            bytes,
            self.color_space,
            self.format.color_type(),
            bytes.len(),
        )
    }

    /// Runs `LibHeif::decode`, reserves `copy_bytes`, takes a pooled buffer, copies all rows, and
    /// drops the decoded `libheif` image before returning (while `self.context` remains live).
    fn decode_into_pooled_pixels(
        &self,
        limits: &mut Limits,
        copy_bytes: u64,
        layout: OutputLayout,
        on_native_decode: impl FnOnce(),
    ) -> ImageResult<Vec<u8>> {
        // Decode before taking the pooled destination buffer so source planes and
        // color-conversion intermediates are freed before the destination is allocated.
        on_native_decode();
        let img = decode_heif_image(&self.handle, self.format)?;
        limits.reserve(copy_bytes)?;
        let mut pixels = super::buffer_pool::take(layout.expected_bytes);
        if let Err(err) = copy_decoded_plane(&img, layout, &mut pixels) {
            super::buffer_pool::recycle(pixels);
            return Err(err);
        }
        Ok(pixels)
    }
}

/// Returns whether `bytes` begins with an ISOBMFF `ftyp` box naming a HEIF, HEIC, or AVIF brand
/// as either its major brand or a compatible brand within the declared `ftyp` box size.
pub(super) fn is_heif_container(bytes: &[u8]) -> bool {
    if bytes.len() < FTYP_HEADER_LEN || &bytes[4..8] != b"ftyp" {
        return false;
    }
    let (brand_offset, box_end) = match u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
    {
        0 => (8usize, bytes.len()),
        1 => {
            let Some(box_size) = bytes
                .get(8..16)
                .and_then(|s| s.try_into().ok())
                .map(u64::from_be_bytes)
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| n >= 24 && bytes.len() >= 24)
            else {
                return false;
            };
            (16usize, box_size.min(bytes.len()))
        }
        size if (size as usize) >= FTYP_HEADER_LEN => (8usize, (size as usize).min(bytes.len())),
        _ => return false,
    };
    let compat_start = brand_offset + 8;
    let Ok(major) = <[u8; 4]>::try_from(bytes.get(brand_offset..brand_offset + 4).unwrap_or(&[]))
    else {
        return false;
    };
    HEIF_BRANDS.contains(&major)
        || (compat_start < box_end
            && bytes[compat_start..box_end]
                .as_chunks::<4>()
                .0
                .iter()
                .any(|brand| HEIF_BRANDS.contains(brand)))
}

/// Returns the heap scratch bytes required for derived-image peak estimation (`0` for non-derived
/// containers and small `<= 16`-item / `<= 8`-`dimg` grids).
#[cfg(test)]
pub(super) fn derived_scratch_bytes(bytes: &[u8]) -> usize {
    peak_memory::derived_scratch_bytes(bytes)
}

/// Returns `(derived_scratch_bytes, header_scratch_bytes)` required before opening `bytes`.
pub(super) fn pre_open_scratch_bytes(bytes: &[u8]) -> (usize, usize) {
    peak_memory::pre_open_scratch_bytes(bytes)
}

/// Reads header metadata and peak pixel-buffer requirements for a HEIF, HEIC, or AVIF container.
pub(super) fn read_header_info(bytes: &[u8]) -> ImageResult<HeifHeaderInfo> {
    let limits = Limits::default();
    let opened = OpenedHeif::open(bytes, &limits)?;
    let layout = opened.output_layout()?;
    let peak_decode_bytes = opened.estimate_peak(bytes)?.peak_bytes();
    // `decode_into_pool` reserves this peak under the same limits; refuse here so header
    // inspection does not admit an image whose pixel decode is always refused.
    limits
        .clone()
        .reserve(u64::try_from(peak_decode_bytes).unwrap_or(u64::MAX))?;
    Ok(HeifHeaderInfo {
        dimensions: (layout.width, layout.height),
        color_type: layout.format.color_type(),
        peak_decode_bytes,
    })
}

/// Returns the full `HeifPeakEstimate` for `bytes` under `Limits::default`.
#[cfg(test)]
pub(super) fn test_peak_estimate(bytes: &[u8]) -> ImageResult<HeifPeakEstimate> {
    OpenedHeif::open(bytes, &Limits::default())?.estimate_peak(bytes)
}

/// Decodes a HEIF, HEIC, or AVIF container into a pooled buffer under `Limits::default`,
/// allocating the pooled destination only after `libheif` frees its source/intermediate planes.
pub(super) fn decode_into_pool(bytes: &[u8]) -> ImageResult<DynamicImage> {
    decode_into_pool_with_limits(bytes, Limits::default())
}

/// Decodes a HEIF, HEIC, or AVIF container into a pooled buffer under explicit `limits`,
/// allocating the pooled destination only after `libheif` frees its source/intermediate planes.
pub(super) fn decode_into_pool_with_limits(
    bytes: &[u8],
    limits: Limits,
) -> ImageResult<DynamicImage> {
    decode_into_pool_core(bytes, limits, || {})
}

#[cfg(test)]
pub(super) fn decode_into_pool_with_limits_and_probe<F: FnOnce()>(
    bytes: &[u8],
    limits: Limits,
    on_native_decode: F,
) -> ImageResult<DynamicImage> {
    decode_into_pool_core(bytes, limits, on_native_decode)
}

#[cfg(test)]
pub(super) fn decode_with_native_limits_only(bytes: &[u8], limits: Limits) -> ImageResult<()> {
    let opened = OpenedHeif::open(bytes, &limits)?;
    decode_heif_image(&opened.handle, opened.format)?;
    Ok(())
}

fn decode_into_pool_core<F: FnOnce()>(
    bytes: &[u8],
    mut limits: Limits,
    on_native_decode: F,
) -> ImageResult<DynamicImage> {
    limits.check_support(&LimitSupport::default())?;
    let mut opened = OpenedHeif::open(bytes, &limits)?;
    let layout = opened.output_layout()?;

    limits.check_dimensions(layout.width, layout.height)?;
    let scratch_bytes =
        u64::try_from(peak_memory::derived_scratch_bytes(bytes)).unwrap_or(u64::MAX);
    limits.clone().reserve(scratch_bytes)?;
    let estimate = opened.estimate_peak(bytes)?;
    let peak_bytes = u64::try_from(estimate.peak_bytes()).unwrap_or(u64::MAX);
    let copy_bytes = u64::try_from(estimate.copy_phase_bytes).unwrap_or(u64::MAX);
    // Verify the caller's budget covers the full modeled decode peak (including untracked native
    // copies and the copy phase) without subtracting it from `limits` while `LibHeif::decode`
    // runs: the destination buffer is allocated only after `LibHeif::decode` frees its source and
    // intermediate planes, so `max_alloc = Some(header.peak_decode_bytes)` passes cleanly.
    limits.clone().reserve(peak_bytes)?;
    apply_security_limits(&mut opened.context, &limits, Some(estimate))?;

    let pixels =
        opened.decode_into_pooled_pixels(&mut limits, copy_bytes, layout, on_native_decode)?;
    drop(opened);

    layout
        .format
        .into_dynamic_image(layout.width, layout.height, pixels)
}

/// Wraps a decoder error message or source error as an `ImageError::Decoding`.
pub(super) fn decoding_error(err: impl Into<Box<dyn Error + Send + Sync>>) -> ImageError {
    ImageError::Decoding(DecodingError::new(
        ImageFormatHint::Name("heif".into()),
        err,
    ))
}

/// Converts a `HeifError` into an `ImageError`, preserving memory/security limit refusals
/// as `ImageError::Limits`.
fn heif_error(err: HeifError) -> ImageError {
    if matches!(err.sub_code, HeifErrorSubCode::SecurityLimitExceeded)
        || matches!(err.code, HeifErrorCode::MemoryAllocationError)
    {
        return ImageError::Limits(LimitError::from_kind(LimitErrorKind::InsufficientMemory));
    }
    decoding_error(err)
}

/// Caps a `libheif` limit (where `0` means disabled) to at most `bound` (clamped to `>= 1`).
fn cap_nonzero_limit(current: u64, bound: u64) -> u64 {
    let bound = bound.max(1);
    if current == 0 {
        bound
    } else {
        current.min(bound)
    }
}

/// Applies `image::Limits` memory caps (and an optional decode-budget backstop) to `context`.
///
/// Output dimension limits are checked separately via `Limits::check_dimensions`; `libheif`'s
/// `max_image_size_pixels` guards pre-crop coded planes and is bounded by `max_alloc` and any
/// decode-budget estimate.
fn apply_security_limits(
    context: &mut HeifContext<'_>,
    limits: &Limits,
    estimate: Option<HeifPeakEstimate>,
) -> ImageResult<()> {
    let mut security = SecurityLimits::default();
    if let Some(max_alloc) = limits.max_alloc {
        security.set_max_total_memory(cap_nonzero_limit(security.max_total_memory(), max_alloc));
        security.set_max_memory_block_size(cap_nonzero_limit(
            security.max_memory_block_size(),
            max_alloc,
        ));
        security.set_max_image_size_pixels(cap_nonzero_limit(
            security.max_image_size_pixels(),
            max_alloc,
        ));
        // `Box_colr` holds `rawData` and `color_profile_raw` simultaneously (`nclx.cc:427-432`).
        let profile_cap = u32::try_from(cap_nonzero_limit(
            u64::from(security.max_color_profile_size()),
            max_alloc / 2,
        ))
        .unwrap_or(u32::MAX);
        security.set_max_color_profile_size(profile_cap);
    }
    if let Some(est) = estimate {
        let mem_cap = u64::try_from(est.tracked_native_decode_bytes).unwrap_or(u64::MAX);
        security.set_max_total_memory(cap_nonzero_limit(security.max_total_memory(), mem_cap));
        security.set_max_memory_block_size(cap_nonzero_limit(
            security.max_memory_block_size(),
            mem_cap,
        ));
        // `max_total_memory` only tracks libheif's `MemoryHandle` buffers, while the codec plugin
        // allocates its decoded picture before copying into one. Each decoded pixel takes at least
        // one tracked byte, so capping `max_image_size_pixels` refuses oversized items before
        // codec allocation.
        security.set_max_image_size_pixels(cap_nonzero_limit(
            security.max_image_size_pixels(),
            est.max_image_size_pixels,
        ));
    }
    context.set_security_limits(&security).map_err(heif_error)
}

/// Decodes `image_handle` into a `libheif` `Image` in the 8-bit target color space.
fn decode_heif_image(image_handle: &ImageHandle, format: OutputFormat) -> ImageResult<Image> {
    let mut options = DecodingOptions::new().ok_or_else(|| {
        ImageError::Limits(LimitError::from_kind(LimitErrorKind::InsufficientMemory))
    })?;
    options.set_convert_hdr_to_8bit(true);
    // Non-strict mode silently skips broken/missing grid tiles leaving black blocks and
    // only attaches a warning; fail cleanly on malformed inputs instead.
    options.set_strict_decoding(true);

    let target_color_space = format.target_color_space();
    let img = LibHeif::new()
        .decode(image_handle, target_color_space, Some(options))
        .map_err(heif_error)?;
    if img.color_space() != Some(target_color_space) {
        return Err(decoding_error(format!(
            "decoded color space mismatch: expected {target_color_space:?}, got {:?}",
            img.color_space()
        )));
    }
    Ok(img)
}

/// Validates `img`'s plane layout and copies all rows into `buf`.
fn copy_decoded_plane(img: &Image, layout: OutputLayout, buf: &mut [u8]) -> ImageResult<()> {
    let planes = img.planes();
    let plane = layout.format.extract_plane(&planes)?;
    if plane.width != layout.width || plane.height != layout.height {
        return Err(decoding_error(format!(
            "decoded plane dimensions {}x{} do not match header {}x{}",
            plane.width, plane.height, layout.width, layout.height
        )));
    }
    let expected_bpp = layout.format.storage_bits_per_pixel();
    if plane.storage_bits_per_pixel != expected_bpp {
        return Err(decoding_error(format!(
            "unexpected plane storage depth: expected {expected_bpp} bpp, got {}",
            plane.storage_bits_per_pixel
        )));
    }
    if plane.stride < layout.row_size {
        return Err(decoding_error(format!(
            "plane stride {} is smaller than row size {}",
            plane.stride, layout.row_size
        )));
    }
    let required_src = usize::try_from(layout.height)
        .ok()
        .and_then(|h| h.checked_mul(plane.stride))
        .ok_or_else(|| decoding_error("source plane byte length overflows usize"))?;
    if plane.data.len() < required_src || buf.len() != layout.expected_bytes {
        return Err(decoding_error(format!(
            "plane/buffer length mismatch (src={}, need>={required_src}; dst={}, need={})",
            plane.data.len(),
            buf.len(),
            layout.expected_bytes
        )));
    }
    copy_plane_rows(
        plane.data,
        plane.stride,
        buf,
        layout.row_size,
        layout.height as usize,
    );
    if layout.format == OutputFormat::Rgba8 && img.is_premultiplied_alpha() {
        unpremultiply_rgba8(buf);
    }
    Ok(())
}

/// Converts packed RGBA8 pixels in-place from premultiplied alpha to straight alpha.
pub(super) fn unpremultiply_rgba8(rgba: &mut [u8]) {
    for px in rgba.as_chunks_mut::<4>().0 {
        let alpha = u16::from(px[3]);
        if alpha == 0 {
            px[0] = 0;
            px[1] = 0;
            px[2] = 0;
        } else if alpha < 255 {
            let half = alpha / 2;
            for channel in &mut px[..3] {
                let straight = (u16::from(*channel) * 255 + half) / alpha;
                *channel = straight.min(255) as u8;
            }
        }
    }
}

/// Copies `height` rows of `row_size` bytes from a strided `src` plane into a packed `dst` buffer.
pub(super) fn copy_plane_rows(
    src: &[u8],
    stride: usize,
    dst: &mut [u8],
    row_size: usize,
    height: usize,
) {
    if stride == row_size {
        dst.copy_from_slice(&src[..dst.len()]);
    } else {
        for (dst_row, src_row) in dst
            .chunks_exact_mut(row_size)
            .zip(src.chunks_exact(stride).take(height))
        {
            dst_row.copy_from_slice(&src_row[..row_size]);
        }
    }
}
