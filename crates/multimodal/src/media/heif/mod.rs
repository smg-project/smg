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
use peak_memory::{estimate_peak_decode_bytes, HeifPeakEstimate};
#[cfg(test)]
pub(super) use peak_memory::{
    estimate_peak_decode_bytes_for_layout, libheif_plane_alloc_bytes, HeifItemLayout,
    HeifPeakLayout,
};

/// Minimum length of an ISOBMFF `ftyp` box header (4-byte size + `ftyp` + major brand + version).
const FTYP_HEADER_LEN: usize = 16;

/// ISOBMFF `ftyp` major brands handled by this module (HEIF, HEIC, and AVIF).
#[rustfmt::skip]
const HEIF_MAJOR_BRANDS: &[[u8; 4]] = &[
    // HEIF
    *b"mif1", *b"mif2", *b"mif3", *b"msf1", *b"jpgs", *b"j2ki",
    // HEIC
    *b"heic", *b"heix", *b"hevc", *b"hevx",
    // AVIF
    *b"avif", *b"avis",
];

/// Header metadata and peak pixel-buffer estimate for a HEIF, HEIC, or AVIF container.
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

/// Decode-time `libheif` `SecurityLimits` caps derived from the header peak estimate.
#[derive(Clone, Copy)]
struct DecodeBudgetCap {
    /// Caps `SecurityLimits::max_total_memory` (tracked `DataExtent` buffers + pixel planes).
    max_total_memory: u64,
    /// Caps `SecurityLimits::max_image_size_pixels` before codec frame allocation.
    max_image_size_pixels: u64,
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

    fn estimate_peak(&self, coded_item_bytes: usize) -> HeifPeakEstimate {
        estimate_peak_decode_bytes(
            &self.handle,
            self.color_space,
            self.format.color_type(),
            coded_item_bytes,
        )
    }

    fn apply_decode_budget(
        &mut self,
        limits: &Limits,
        estimate: HeifPeakEstimate,
    ) -> ImageResult<()> {
        apply_security_limits(
            &mut self.context,
            limits,
            Some(DecodeBudgetCap {
                max_total_memory: u64::try_from(estimate.native_decode_bytes).unwrap_or(u64::MAX),
                max_image_size_pixels: u64::try_from(estimate.pixel_decode_bytes)
                    .unwrap_or(u64::MAX),
            }),
        )
    }

    /// Runs `LibHeif::decode`, reserves `copy_bytes`, takes a pooled buffer, copies all rows, and
    /// drops the decoded `libheif` image before returning (while `self.context` remains live).
    fn decode_into_pooled_pixels(
        &self,
        limits: &mut Limits,
        copy_bytes: u64,
        layout: OutputLayout,
    ) -> ImageResult<Vec<u8>> {
        // Decode before taking the pooled destination buffer so source planes and
        // color-conversion intermediates are freed before the destination is allocated.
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
    let raw_size = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let (brand_offset, box_end) = match raw_size {
        0 => (8usize, bytes.len()),
        1 => {
            if bytes.len() < 24 {
                return false;
            }
            let large_size = u64::from_be_bytes([
                bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14],
                bytes[15],
            ]);
            let Ok(box_size) = usize::try_from(large_size) else {
                return false;
            };
            if box_size < 24 {
                return false;
            }
            (16usize, box_size.min(bytes.len()))
        }
        size => {
            let box_size = size as usize;
            if box_size < FTYP_HEADER_LEN {
                return false;
            }
            (8usize, box_size.min(bytes.len()))
        }
    };
    if bytes.len() < brand_offset + 8 {
        return false;
    }
    let is_heif_brand = |candidate: &[u8; 4]| HEIF_MAJOR_BRANDS.contains(candidate);
    let major: [u8; 4] = [
        bytes[brand_offset],
        bytes[brand_offset + 1],
        bytes[brand_offset + 2],
        bytes[brand_offset + 3],
    ];
    if is_heif_brand(&major) {
        return true;
    }
    // Also recognize compatible brands inside `ftyp` (e.g., an AVIF with major brand `isom` and
    // compatible brand `avif`), while leaving `isom`-only files on the generic reader path.
    let compat_start = brand_offset + 8;
    compat_start < box_end
        && bytes[compat_start..box_end]
            .as_chunks::<4>()
            .0
            .iter()
            .any(is_heif_brand)
}

/// Reads header metadata and peak pixel-buffer requirements for a HEIF, HEIC, or AVIF container.
pub(super) fn read_header_info(bytes: &[u8]) -> ImageResult<HeifHeaderInfo> {
    let opened = OpenedHeif::open(bytes, &Limits::default())?;
    let layout = opened.output_layout()?;
    let peak_decode_bytes = opened.estimate_peak(bytes.len()).peak_bytes();
    Ok(HeifHeaderInfo {
        dimensions: (layout.width, layout.height),
        color_type: layout.format.color_type(),
        peak_decode_bytes,
    })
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
    mut limits: Limits,
) -> ImageResult<DynamicImage> {
    limits.check_support(&LimitSupport::default())?;
    let mut opened = OpenedHeif::open(bytes, &limits)?;
    let layout = opened.output_layout()?;

    limits.check_dimensions(layout.width, layout.height)?;
    let estimate = opened.estimate_peak(bytes.len());
    let copy_bytes = u64::try_from(estimate.copy_phase_bytes).unwrap_or(u64::MAX);
    // Verify the caller's budget can cover the copy phase (output plane + packed destination +
    // cached `DataExtent` bytes) without subtracting it from `limits` while `LibHeif::decode`
    // runs: the destination buffer is allocated only after `LibHeif::decode` frees its source and
    // intermediate planes, so a caller passing `max_alloc = Some(header.peak_decode_bytes)` keeps
    // the full native decode budget.
    limits.clone().reserve(copy_bytes)?;
    opened.apply_decode_budget(&limits, estimate)?;

    let pixels = opened.decode_into_pooled_pixels(&mut limits, copy_bytes, layout)?;
    drop(opened);

    layout
        .format
        .into_dynamic_image(layout.width, layout.height, pixels)
}

/// Wraps a decoder error message or source error as an `ImageError::Decoding`.
fn decoding_error(err: impl Into<Box<dyn Error + Send + Sync>>) -> ImageError {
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

/// Applies `image::Limits` memory caps (and an optional `DecodeBudgetCap` backstop) to a
/// `HeifContext`'s `SecurityLimits`.
///
/// Output dimension limits (`max_image_width` / `max_image_height`) are checked separately on
/// post-transformation output dimensions via `Limits::check_dimensions`; `libheif`'s
/// `max_image_size_pixels` guards pre-crop coded planes (e.g., an HEVC 64×64 coded frame
/// cropped via `clap` to 8×8) and is bounded by `max_alloc` and any `decode_budget_cap`.
fn apply_security_limits(
    context: &mut HeifContext<'_>,
    limits: &Limits,
    decode_budget_cap: Option<DecodeBudgetCap>,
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
    }
    if let Some(cap) = decode_budget_cap {
        security.set_max_total_memory(cap_nonzero_limit(
            security.max_total_memory(),
            cap.max_total_memory,
        ));
        // `max_total_memory` only tracks libheif's `MemoryHandle` buffers, and the codec plugin
        // allocates its decoded picture before copying into one. Each decoded pixel takes at least
        // one tracked byte, so an item (or grid tile) larger than `cap.max_image_size_pixels`
        // would fail anyway; capping `max_image_size_pixels` refuses it at `ispe`/coded-size
        // checks before decoding.
        security.set_max_image_size_pixels(cap_nonzero_limit(
            security.max_image_size_pixels(),
            cap.max_image_size_pixels,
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
    let expected_storage_bits = layout.format.storage_bits_per_pixel();
    if plane.storage_bits_per_pixel != expected_storage_bits {
        return Err(decoding_error(format!(
            "unexpected plane storage depth: expected {expected_storage_bits} bpp, got {}",
            plane.storage_bits_per_pixel
        )));
    }
    if plane.stride < layout.row_size {
        return Err(decoding_error(format!(
            "plane stride {} is smaller than row size {}",
            plane.stride, layout.row_size
        )));
    }
    let required_src_bytes = usize::try_from(layout.height)
        .ok()
        .and_then(|h| h.checked_mul(plane.stride))
        .ok_or_else(|| decoding_error("source plane byte length overflows usize"))?;
    if plane.data.len() < required_src_bytes {
        return Err(decoding_error(format!(
            "plane buffer too short: expected at least {required_src_bytes} bytes, got {}",
            plane.data.len()
        )));
    }
    if buf.len() != layout.expected_bytes {
        return Err(decoding_error(format!(
            "destination buffer length {} does not match expected {} bytes",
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
