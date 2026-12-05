//! HEIF/HEIC/AVIF header inspection and decoding backed by `libheif-rs`.
//!
//! Decodes directly into `media`'s buffer pool rather than going through `libheif-rs`'s built-in
//! `image` integration:
//! - Always converts >8-bit (10/12-bit) HEIF/HEIC/AVIF samples to full-range 8-bit via
//!   `DecodingOptions::set_convert_hdr_to_8bit(true)` instead of returning unscaled `Rgb16`/`Rgba16`.
//! - Copies planar `planes.y` for monochrome (`L8`) images instead of requiring `planes.interleaved`.
//! - Applies `image::Limits` to `HeifContext`'s `SecurityLimits` both before container parsing
//!   and before decoding.
//! - Defers pooled destination allocation until after `LibHeif::decode` frees its decoded source
//!   and color-conversion intermediate planes.

use std::{error::Error, io::Cursor};

use image::{
    error::{DecodingError, ImageFormatHint, LimitError, LimitErrorKind},
    ColorType, DynamicImage, GrayImage, ImageError, ImageResult, LimitSupport, Limits, RgbImage,
    RgbaImage,
};
use libheif_rs::{
    Chroma, ColorSpace, DecodingOptions, HeifContext, HeifError, HeifErrorCode, HeifErrorSubCode,
    Image, ImageHandle, LibHeif, RgbChroma, SecurityLimits, StreamReader,
};

/// Minimum length of an ISOBMFF `ftyp` box header (4-byte size + `ftyp` + major brand + version).
const FTYP_HEADER_LEN: usize = 16;

/// ISOBMFF `ftyp` major brands handled by this module (HEIF, HEIC, and AVIF).
#[rustfmt::skip]
const HEIF_MAJOR_BRANDS: &[[u8; 4]] = &[
    // HEIF
    *b"mif1", *b"mif2", *b"msf1", *b"jpgs", *b"j2ki",
    // HEIC
    *b"heic", *b"heix", *b"hevc", *b"hevx",
    // AVIF
    *b"avif", *b"avis",
];

/// Returns whether `bytes` begins with an ISOBMFF `ftyp` box naming a HEIF, HEIC, or AVIF brand.
pub(super) fn is_heif_container(bytes: &[u8]) -> bool {
    bytes.len() >= FTYP_HEADER_LEN
        && &bytes[4..8] == b"ftyp"
        && HEIF_MAJOR_BRANDS.iter().any(|brand| &bytes[8..12] == brand)
}

/// Wraps a decoder error message or source error as an [`ImageError::Decoding`].
fn decoding_error(err: impl Into<Box<dyn Error + Send + Sync>>) -> ImageError {
    ImageError::Decoding(DecodingError::new(
        ImageFormatHint::Name("heif".into()),
        err,
    ))
}

/// Converts a [`HeifError`] into an [`ImageError`], preserving memory/security limit refusals
/// as [`ImageError::Limits`].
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

/// Applies `image::Limits` memory caps to a [`HeifContext`]'s [`SecurityLimits`].
///
/// Output dimension limits (`max_image_width` / `max_image_height`) are checked separately on
/// post-transformation output dimensions via [`Limits::check_dimensions`]; `libheif`'s
/// `max_image_size_pixels` guards pre-crop coded planes (e.g., an HEVC 64×64 coded frame
/// cropped via `clap` to 8×8) and is bounded only by `max_alloc`.
fn apply_security_limits(context: &mut HeifContext<'_>, limits: &Limits) -> ImageResult<()> {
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
    context.set_security_limits(&security).map_err(heif_error)
}

/// Header metadata and peak pixel-buffer estimate for a HEIF/HEIC/AVIF container.
pub(super) struct HeifHeaderInfo {
    /// Post-transformation output width and height.
    pub(super) dimensions: (u32, u32),
    /// 8-bit [`ColorType`] emitted by [`decode_into_pool`].
    pub(super) color_type: ColorType,
    /// Peak live pixel-buffer bytes across `libheif` decoding and pooled row copy.
    pub(super) peak_decode_bytes: usize,
}

/// Exact byte allocation of a single `libheif` `ComponentStorage` plane
/// (`libheif/image/pixelimage.cc`: `rounded_size`, 16-byte stride alignment,
/// 512-byte stride cache-set offset, and 15-byte alignment slack).
pub(super) fn libheif_plane_alloc_bytes(width: u32, height: u32, bytes_per_pixel: usize) -> usize {
    const ALIGNMENT: usize = 16;
    let mem_w = ((width as usize).saturating_add(1) & !1).max(64);
    let mem_h = ((height as usize).saturating_add(1) & !1).max(64);
    let mut stride = mem_w
        .saturating_mul(bytes_per_pixel)
        .saturating_add(ALIGNMENT - 1)
        & !(ALIGNMENT - 1);
    if stride.is_multiple_of(512) {
        stride = stride.saturating_add(64);
    }
    mem_h.saturating_mul(stride).saturating_add(ALIGNMENT - 1)
}

/// Input geometry and sample layout for [`estimate_peak_decode_bytes_for_layout`].
#[derive(Clone, Copy)]
pub(super) struct HeifPeakLayout {
    /// Pre-transform coded (`ispe`) dimensions (or output dimensions when `ispe` is absent).
    pub(super) coded_dims: (u32, u32),
    /// Post-transform (`irot`/`imir`/`clap`) output dimensions.
    pub(super) out_dims: (u32, u32),
    pub(super) color_space: ColorSpace,
    pub(super) color_type: ColorType,
    pub(super) luma_bpp: usize,
    pub(super) chroma_bpp: usize,
    pub(super) has_alpha: bool,
}

/// Estimates peak live pixel-buffer bytes during [`decode_into_pool`] across all four phases:
///
/// 1. Primary image transformations (`irot`/`imir`/`clap` in `ImageItem::decode_image`, before
///    alpha attachment), including pre-crop `4:4:4` upsampling and rotated/cropped `4:4:4` copies
///    for subsampled YCbCr (`4:2:0` / `4:2:2`) in both coded orientations.
/// 2. Alpha auxiliary image decode/transform/scale alongside the post-transform primary image.
/// 3. Multi-step `ColorConversionPipeline::convert_image` (post-transform input + step `in` +
///    step `out` or final `libheif` output plane).
/// 4. Pooled row copy after `LibHeif::decode` releases its source and intermediate images.
pub(super) fn estimate_peak_decode_bytes_for_layout(layout: HeifPeakLayout) -> usize {
    let (coded_w, coded_h) = layout.coded_dims;
    let (out_w, out_h) = layout.out_dims;
    let luma_bpp = layout.luma_bpp;
    let chroma_bpp = layout.chroma_bpp;
    let sample_bpp = luma_bpp.max(chroma_bpp);
    let has_alpha = layout.has_alpha;
    let color_space = layout.color_space;
    let out_bpp = usize::from(layout.color_type.bytes_per_pixel());

    let destination_bytes = (out_w as usize)
        .saturating_mul(out_h as usize)
        .saturating_mul(out_bpp);
    let libheif_output_bytes = libheif_plane_alloc_bytes(out_w, out_h, out_bpp);

    // `irot` 90°/270° swaps width and height before `clap`, and stride padding (64-px floor,
    // 16-byte alignment, 512-byte cache-set bump) can differ across orientations and crop sizes.
    let plane_max_orient = |w: u32, h: u32, bpp: usize| {
        libheif_plane_alloc_bytes(w, h, bpp).max(libheif_plane_alloc_bytes(h, w, bpp))
    };
    let plane_pre_or_post = |bpp: usize| {
        plane_max_orient(coded_w, coded_h, bpp).max(libheif_plane_alloc_bytes(out_w, out_h, bpp))
    };
    let rgb_or_interleaved_bytes = |w: u32, h: u32, channels: usize, bpp: usize| {
        libheif_plane_alloc_bytes(w, h, bpp)
            .saturating_mul(channels)
            .max(libheif_plane_alloc_bytes(
                w,
                h,
                bpp.saturating_mul(channels),
            ))
    };

    // Phase 1: primary image decode and `irot`/`imir`/`clap` transforms (before alpha attachment).
    let primary_coded_bytes = match color_space {
        ColorSpace::Monochrome => libheif_plane_alloc_bytes(coded_w, coded_h, luma_bpp),
        ColorSpace::YCbCr(chroma) => {
            let y = libheif_plane_alloc_bytes(coded_w, coded_h, luma_bpp);
            let (cw, ch) = match chroma {
                Chroma::C420 => (coded_w.div_ceil(2), coded_h.div_ceil(2)),
                Chroma::C422 => (coded_w.div_ceil(2), coded_h),
                Chroma::C444 => (coded_w, coded_h),
            };
            let cb_cr = libheif_plane_alloc_bytes(cw, ch, chroma_bpp).saturating_mul(2);
            y.saturating_add(cb_cr)
        }
        ColorSpace::Rgb(_) => {
            let channels = if has_alpha { 4 } else { 3 };
            rgb_or_interleaved_bytes(coded_w, coded_h, channels, sample_bpp)
        }
        _ => rgb_or_interleaved_bytes(coded_w, coded_h, 3, sample_bpp),
    };
    let transform_phase_bytes = match color_space {
        ColorSpace::Monochrome => primary_coded_bytes.saturating_add(plane_pre_or_post(luma_bpp)),
        ColorSpace::YCbCr(Chroma::C420 | Chroma::C422) => {
            // `libheif` converts subsampled YCbCr to `4:4:4` at pre-crop dimensions before
            // `irot`/`imir`/`clap`, keeping the source, `4:4:4` copy, and transformed `4:4:4`
            // output live simultaneously.
            let converted_444 =
                libheif_plane_alloc_bytes(coded_w, coded_h, sample_bpp).saturating_mul(3);
            let transformed_444 = plane_pre_or_post(sample_bpp).saturating_mul(3);
            primary_coded_bytes
                .saturating_add(converted_444)
                .saturating_add(transformed_444)
        }
        ColorSpace::YCbCr(Chroma::C444) => primary_coded_bytes
            .saturating_add(plane_pre_or_post(luma_bpp))
            .saturating_add(plane_pre_or_post(chroma_bpp).saturating_mul(2)),
        ColorSpace::Rgb(_) => {
            let channels = if has_alpha { 4 } else { 3 };
            let second = plane_pre_or_post(sample_bpp)
                .saturating_mul(channels)
                .max(plane_pre_or_post(sample_bpp.saturating_mul(channels)));
            primary_coded_bytes.saturating_add(second)
        }
        _ => {
            let converted_444 =
                libheif_plane_alloc_bytes(coded_w, coded_h, sample_bpp).saturating_mul(3);
            let transformed_444 = plane_pre_or_post(sample_bpp)
                .saturating_mul(3)
                .max(plane_pre_or_post(sample_bpp.saturating_mul(3)));
            primary_coded_bytes
                .saturating_add(converted_444)
                .saturating_add(transformed_444)
        }
    };

    // Phase 2: alpha auxiliary image decode/transform/scale alongside post-transform primary.
    let post_transform_primary_bytes = match color_space {
        ColorSpace::Monochrome => libheif_plane_alloc_bytes(out_w, out_h, luma_bpp),
        ColorSpace::Rgb(_) => rgb_or_interleaved_bytes(out_w, out_h, 3, sample_bpp),
        _ => libheif_plane_alloc_bytes(out_w, out_h, sample_bpp).saturating_mul(3),
    };
    let alpha_phase_bytes = if has_alpha {
        let alpha_coded = libheif_plane_alloc_bytes(coded_w, coded_h, sample_bpp);
        let alpha_second = plane_pre_or_post(sample_bpp);
        post_transform_primary_bytes
            .saturating_add(alpha_coded)
            .saturating_add(alpha_second)
    } else {
        0
    };

    // Phase 3: `ColorConversionPipeline::convert_image` keeps `input` (post-transform primary +
    // alpha) live while each step holds both its `in` and `out` images simultaneously.
    let post_transform_input_bytes = if has_alpha {
        match color_space {
            ColorSpace::Rgb(_) => rgb_or_interleaved_bytes(out_w, out_h, 4, sample_bpp),
            _ => post_transform_primary_bytes
                .saturating_add(libheif_plane_alloc_bytes(out_w, out_h, sample_bpp)),
        }
    } else {
        post_transform_primary_bytes
    };
    let conversion_phase_bytes = if sample_bpp > 1 {
        let hdr_planar =
            libheif_plane_alloc_bytes(out_w, out_h, sample_bpp).saturating_mul(out_bpp);
        post_transform_input_bytes
            .saturating_add(hdr_planar)
            .saturating_add(hdr_planar.max(libheif_output_bytes))
    } else if matches!(color_space, ColorSpace::Monochrome) && !has_alpha {
        post_transform_input_bytes.saturating_add(libheif_output_bytes)
    } else {
        let sdr_planar = libheif_plane_alloc_bytes(out_w, out_h, 1).saturating_mul(out_bpp);
        post_transform_input_bytes
            .saturating_add(sdr_planar)
            .saturating_add(sdr_planar.max(libheif_output_bytes))
    };

    // Phase 4: pooled row copy after `LibHeif::decode` drops source and intermediate planes.
    let copy_phase_bytes = libheif_output_bytes.saturating_add(destination_bytes);

    transform_phase_bytes
        .max(alpha_phase_bytes)
        .max(conversion_phase_bytes)
        .max(copy_phase_bytes)
}

/// Estimates peak live pixel-buffer bytes during [`decode_into_pool`] from an [`ImageHandle`].
fn estimate_peak_decode_bytes(
    image_handle: &ImageHandle,
    color_space: ColorSpace,
    color_type: ColorType,
) -> usize {
    let out_w = image_handle.width();
    let out_h = image_handle.height();
    let coded_dims = match (
        u32::try_from(image_handle.ispe_width())
            .ok()
            .filter(|&w| w > 0),
        u32::try_from(image_handle.ispe_height())
            .ok()
            .filter(|&h| h > 0),
    ) {
        (Some(iw), Some(ih))
            if u64::from(iw).saturating_mul(u64::from(ih))
                >= u64::from(out_w).saturating_mul(u64::from(out_h)) =>
        {
            (iw, ih)
        }
        _ => (out_w, out_h),
    };
    let sample_bytes = |bits: u8| usize::from(bits.max(8)).div_ceil(8);
    estimate_peak_decode_bytes_for_layout(HeifPeakLayout {
        coded_dims,
        out_dims: (out_w, out_h),
        color_space,
        color_type,
        luma_bpp: sample_bytes(image_handle.luma_bits_per_pixel()),
        chroma_bpp: sample_bytes(image_handle.chroma_bits_per_pixel()),
        has_alpha: image_handle.has_alpha_channel(),
    })
}

/// Chooses the 8-bit [`ColorType`] and preferred [`ColorSpace`] for `image_handle`.
///
/// Monochrome images with alpha are promoted to [`ColorType::Rgba8`] so `libheif` handles
/// alpha depth matching and interleaving in one conversion pass.
fn select_color_info(image_handle: &ImageHandle) -> ImageResult<(ColorSpace, ColorType)> {
    let has_alpha = image_handle.has_alpha_channel();
    let color_space = image_handle
        .preferred_decoding_colorspace()
        .map_err(heif_error)?;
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
    let color_type = match (is_monochrome, has_alpha) {
        (true, false) => ColorType::L8,
        (false, false) => ColorType::Rgb8,
        (_, true) => ColorType::Rgba8,
    };
    Ok((color_space, color_type))
}

/// Parses `bytes` under `limits` and returns its primary image handle,
/// preferred [`ColorSpace`], and 8-bit [`ColorType`].
fn open_heif_bytes<'a>(
    bytes: &'a [u8],
    limits: &Limits,
) -> ImageResult<(HeifContext<'a>, ImageHandle, ColorSpace, ColorType)> {
    let mut context = HeifContext::new().map_err(heif_error)?;
    apply_security_limits(&mut context, limits)?;
    let total_size = u64::try_from(bytes.len()).map_err(decoding_error)?;
    context
        .read_reader(Box::new(StreamReader::new(Cursor::new(bytes), total_size)))
        .map_err(heif_error)?;
    let image_handle = context.primary_image_handle().map_err(heif_error)?;
    let (color_space, color_type) = select_color_info(&image_handle)?;
    Ok((context, image_handle, color_space, color_type))
}

/// Reads header metadata and peak pixel-buffer requirements for a HEIF/HEIC/AVIF container.
pub(super) fn read_header_info(bytes: &[u8]) -> ImageResult<HeifHeaderInfo> {
    let (_context, image_handle, color_space, color_type) =
        open_heif_bytes(bytes, &Limits::default())?;
    let dimensions = (image_handle.width(), image_handle.height());
    let peak_decode_bytes = estimate_peak_decode_bytes(&image_handle, color_space, color_type);
    Ok(HeifHeaderInfo {
        dimensions,
        color_type,
        peak_decode_bytes,
    })
}

/// Validates dimensions and computes `(row_size, expected_bytes)` for a packed 8-bit output.
fn checked_output_layout(
    width: u32,
    height: u32,
    color_type: ColorType,
) -> ImageResult<(usize, usize)> {
    if width == 0 || height == 0 {
        return Err(decoding_error("image has zero width or height"));
    }
    let bytes_per_pixel = usize::from(color_type.bytes_per_pixel());
    let row_size = usize::try_from(width)
        .ok()
        .and_then(|w| w.checked_mul(bytes_per_pixel))
        .ok_or_else(|| decoding_error("image row size overflows usize"))?;
    let expected_bytes = usize::try_from(height)
        .ok()
        .and_then(|h| h.checked_mul(row_size))
        .ok_or_else(|| decoding_error("image buffer size overflows usize"))?;
    Ok((row_size, expected_bytes))
}

/// Decodes `image_handle` into a `libheif` [`Image`] in the 8-bit target color space.
fn decode_heif_image(image_handle: &ImageHandle, color_type: ColorType) -> ImageResult<Image> {
    let mut options = DecodingOptions::new().ok_or_else(|| {
        ImageError::Limits(LimitError::from_kind(LimitErrorKind::InsufficientMemory))
    })?;
    options.set_convert_hdr_to_8bit(true);
    // Non-strict mode silently skips broken/missing grid tiles leaving black blocks and
    // only attaches a warning; fail cleanly on malformed inputs instead.
    options.set_strict_decoding(true);

    let target_color_space = match color_type {
        ColorType::L8 => ColorSpace::Monochrome,
        ColorType::Rgb8 => ColorSpace::Rgb(RgbChroma::Rgb),
        ColorType::Rgba8 => ColorSpace::Rgb(RgbChroma::Rgba),
        _ => return Err(decoding_error("unsupported HEIF target color type")),
    };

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

/// Validates `img`'s plane layout and copies all `height` rows into `buf`.
fn copy_decoded_plane(
    img: &Image,
    width: u32,
    height: u32,
    color_type: ColorType,
    row_size: usize,
    buf: &mut [u8],
) -> ImageResult<()> {
    let planes = img.planes();
    let plane = match color_type {
        ColorType::L8 => planes
            .y
            .ok_or_else(|| decoding_error("monochrome image is missing Y plane"))?,
        ColorType::Rgb8 | ColorType::Rgba8 => planes
            .interleaved
            .ok_or_else(|| decoding_error("RGB/RGBA image is missing interleaved plane"))?,
        _ => return Err(decoding_error("unsupported HEIF target color type")),
    };

    if plane.width != width || plane.height != height {
        return Err(decoding_error(format!(
            "decoded plane dimensions {}x{} do not match header {}x{}",
            plane.width, plane.height, width, height
        )));
    }
    let expected_storage_bits = u8::try_from(usize::from(color_type.bytes_per_pixel()) * 8)
        .map_err(|_| decoding_error("unsupported pixel width"))?;
    if plane.storage_bits_per_pixel != expected_storage_bits {
        return Err(decoding_error(format!(
            "unexpected plane storage depth: expected {expected_storage_bits} bpp, got {}",
            plane.storage_bits_per_pixel
        )));
    }
    if plane.stride < row_size {
        return Err(decoding_error(format!(
            "plane stride {} is smaller than row size {row_size}",
            plane.stride
        )));
    }
    let required_src_bytes = usize::try_from(height)
        .ok()
        .and_then(|h| h.checked_mul(plane.stride))
        .ok_or_else(|| decoding_error("source plane byte length overflows usize"))?;
    if plane.data.len() < required_src_bytes {
        return Err(decoding_error(format!(
            "plane buffer too short: expected at least {required_src_bytes} bytes, got {}",
            plane.data.len()
        )));
    }

    for (dst_row, src_row) in buf
        .chunks_exact_mut(row_size)
        .zip(plane.data.chunks_exact(plane.stride).take(height as usize))
    {
        dst_row.copy_from_slice(&src_row[..row_size]);
    }
    Ok(())
}

/// Decodes a HEIF/HEIC/AVIF container into a pooled buffer under [`Limits::default`], allocating
/// the pooled destination only after `libheif` frees its source/intermediate planes.
pub(super) fn decode_into_pool(bytes: &[u8]) -> ImageResult<DynamicImage> {
    decode_into_pool_with_limits(bytes, Limits::default())
}

/// Decodes a HEIF/HEIC/AVIF container into a pooled buffer under explicit `limits`, allocating
/// the pooled destination only after `libheif` frees its source/intermediate planes.
pub(super) fn decode_into_pool_with_limits(
    bytes: &[u8],
    mut limits: Limits,
) -> ImageResult<DynamicImage> {
    limits.check_support(&LimitSupport::default())?;
    let (mut context, image_handle, _color_space, color_type) = open_heif_bytes(bytes, &limits)?;
    let (width, height) = (image_handle.width(), image_handle.height());
    let (row_size, expected_bytes) = checked_output_layout(width, height, color_type)?;

    limits.check_dimensions(width, height)?;
    let total_bytes = u64::from(width)
        .saturating_mul(u64::from(height))
        .saturating_mul(u64::from(color_type.bytes_per_pixel()));
    limits.reserve(total_bytes)?;
    apply_security_limits(&mut context, &limits)?;

    // Run libheif decode before taking the pooled destination buffer so source YCbCr and
    // color-conversion intermediates are already freed before the destination is allocated.
    let img = decode_heif_image(&image_handle, color_type)?;
    let mut pixels = super::buffer_pool::take(expected_bytes);
    if let Err(err) = copy_decoded_plane(&img, width, height, color_type, row_size, &mut pixels) {
        super::buffer_pool::recycle(pixels);
        return Err(err);
    }
    drop(img);

    let image = match color_type {
        ColorType::L8 => GrayImage::from_raw(width, height, pixels).map(DynamicImage::ImageLuma8),
        ColorType::Rgb8 => RgbImage::from_raw(width, height, pixels).map(DynamicImage::ImageRgb8),
        ColorType::Rgba8 => {
            RgbaImage::from_raw(width, height, pixels).map(DynamicImage::ImageRgba8)
        }
        _ => None,
    };
    image.ok_or_else(|| {
        ImageError::Parameter(image::error::ParameterError::from_kind(
            image::error::ParameterErrorKind::DimensionMismatch,
        ))
    })
}
