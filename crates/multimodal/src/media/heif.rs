//! Custom `image::ImageDecoder` implementation backed by `libheif-rs`.
//!
//! Replaces `libheif-rs`'s built-in `image` integration to fix three issues:
//! - Always converts >8-bit (10/12-bit) HEIF/HEIC/AVIF samples to full-range 8-bit via
//!   `DecodingOptions::set_convert_hdr_to_8bit(true)` instead of returning unscaled `Rgb16`/`Rgba16`.
//! - Copies planar `planes.y` for monochrome (`L8`) images instead of requiring `planes.interleaved`.
//! - Applies `image::Limits` to `HeifContext`'s `SecurityLimits` both before container parsing
//!   and in [`image::ImageDecoder::set_limits`].

use std::{
    error::Error,
    io::{Seek as _, SeekFrom},
};

use image::{
    error::{DecodingError, ImageFormatHint, LimitError, LimitErrorKind},
    hooks::{register_decoding_hook, register_format_detection_hook, GenericReader},
    ColorType, ImageDecoder, ImageError, ImageResult, LimitSupport, Limits,
};
use libheif_rs::{
    ColorSpace, DecodingOptions, HeifContext, HeifError, HeifErrorCode, HeifErrorSubCode,
    ImageHandle, LibHeif, RgbChroma, SecurityLimits, StreamReader,
};

/// 16-byte mask matching ISOBMFF `ftyp` box type (bytes 4..8) and major brand (bytes 8..12)
/// while ignoring the box size (bytes 0..4) and minor version (bytes 12..16).
const FTYP_MAJOR_BRAND_MASK: &[u8] = &[
    0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00,
];

/// Builds a 16-byte ISOBMFF `ftyp` major-brand signature for [`register_format_detection_hook`].
const fn ftyp_major_brand(brand: [u8; 4]) -> [u8; 16] {
    [
        0, 0, 0, 0, b'f', b't', b'y', b'p', brand[0], brand[1], brand[2], brand[3], 0, 0, 0, 0,
    ]
}

const HEIF_SIGNATURES: &[[u8; 16]] = &[
    ftyp_major_brand(*b"mif1"),
    ftyp_major_brand(*b"mif2"),
    ftyp_major_brand(*b"msf1"),
    ftyp_major_brand(*b"jpgs"),
    ftyp_major_brand(*b"j2ki"),
];

const HEIC_SIGNATURES: &[[u8; 16]] = &[
    ftyp_major_brand(*b"heic"),
    ftyp_major_brand(*b"heix"),
    ftyp_major_brand(*b"hevc"),
    ftyp_major_brand(*b"hevx"),
];

const AVIF_SIGNATURES: &[[u8; 16]] = &[ftyp_major_brand(*b"avif"), ftyp_major_brand(*b"avis")];

/// Returns whether `bytes` matches one of the ISOBMFF `ftyp` signatures handled by
/// [`HeifDecoder`].
pub(super) fn is_heif_container(bytes: &[u8]) -> bool {
    if bytes.len() < FTYP_MAJOR_BRAND_MASK.len() {
        return false;
    }
    HEIF_SIGNATURES
        .iter()
        .chain(HEIC_SIGNATURES)
        .chain(AVIF_SIGNATURES)
        .any(|sig| bytes[4..12] == sig[4..12])
}

/// Registers HEIF, HEIC, and AVIF decoding and format-detection hooks with the `image` crate.
pub(super) fn register_decoding_hooks() {
    register_extension_hooks("heif", HEIF_SIGNATURES);
    register_extension_hooks("heic", HEIC_SIGNATURES);
    register_extension_hooks("avif", AVIF_SIGNATURES);
}

/// Registers a decoding hook for `extension` and, if newly inserted, its `ftyp` detection hooks.
fn register_extension_hooks(extension: &'static str, signatures: &'static [[u8; 16]]) {
    let registered = register_decoding_hook(
        extension.into(),
        Box::new(|reader| Ok(Box::new(HeifDecoder::new(reader)?))),
    );
    if registered {
        for signature in signatures {
            register_format_detection_hook(
                extension.into(),
                signature.as_slice(),
                Some(FTYP_MAJOR_BRAND_MASK),
            );
        }
    }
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

/// Chooses the 8-bit [`ColorType`] reported by [`HeifDecoder`] for `image_handle`.
///
/// Monochrome images with alpha are promoted to [`ColorType::Rgba8`] so `libheif` handles
/// alpha depth matching and interleaving in one conversion pass.
fn select_color_type(image_handle: &ImageHandle) -> ImageResult<ColorType> {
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
    Ok(match (is_monochrome, has_alpha) {
        (true, false) => ColorType::L8,
        (false, false) => ColorType::Rgb8,
        (_, true) => ColorType::Rgba8,
    })
}

/// `image::ImageDecoder` over a parsed [`HeifContext`] and its primary [`ImageHandle`].
struct HeifDecoder<'a> {
    context: HeifContext<'a>,
    image_handle: ImageHandle,
    color_type: ColorType,
}

impl<'a> HeifDecoder<'a> {
    /// Parses a HEIF/HEIC/AVIF stream under default security limits matching [`Limits::default`].
    fn new(mut reader: GenericReader<'a>) -> ImageResult<Self> {
        reader.seek(SeekFrom::End(0))?;
        let total_size = reader.stream_position()?;
        reader.seek(SeekFrom::Start(0))?;

        let mut context = HeifContext::new().map_err(heif_error)?;
        apply_security_limits(&mut context, &Limits::default())?;
        context
            .read_reader(Box::new(StreamReader::new(reader, total_size)))
            .map_err(heif_error)?;

        let image_handle = context.primary_image_handle().map_err(heif_error)?;
        let color_type = select_color_type(&image_handle)?;

        Ok(Self {
            context,
            image_handle,
            color_type,
        })
    }
}

impl ImageDecoder for HeifDecoder<'_> {
    fn dimensions(&self) -> (u32, u32) {
        (self.image_handle.width(), self.image_handle.height())
    }

    fn color_type(&self) -> ColorType {
        self.color_type
    }

    fn set_limits(&mut self, limits: Limits) -> ImageResult<()> {
        limits.check_support(&LimitSupport::default())?;
        let (width, height) = self.dimensions();
        limits.check_dimensions(width, height)?;
        apply_security_limits(&mut self.context, &limits)
    }

    fn read_image(self, buf: &mut [u8]) -> ImageResult<()>
    where
        Self: Sized,
    {
        let (width, height) = self.dimensions();
        if width == 0 || height == 0 {
            return Err(decoding_error("image has zero width or height"));
        }

        let bytes_per_pixel = usize::from(self.color_type.bytes_per_pixel());
        let row_size = usize::try_from(width)
            .ok()
            .and_then(|w| w.checked_mul(bytes_per_pixel))
            .ok_or_else(|| decoding_error("image row size overflows usize"))?;
        let expected_bytes = usize::try_from(height)
            .ok()
            .and_then(|h| h.checked_mul(row_size))
            .ok_or_else(|| decoding_error("image buffer size overflows usize"))?;
        if buf.len() != expected_bytes {
            return Err(decoding_error(format!(
                "output buffer size mismatch: expected {expected_bytes} bytes, got {}",
                buf.len()
            )));
        }

        let mut options = DecodingOptions::new().ok_or_else(|| {
            ImageError::Limits(LimitError::from_kind(LimitErrorKind::InsufficientMemory))
        })?;
        options.set_convert_hdr_to_8bit(true);
        // Non-strict mode silently skips broken/missing grid tiles leaving black blocks and
        // only attaches a warning; fail cleanly on malformed inputs instead.
        options.set_strict_decoding(true);

        let target_color_space = match self.color_type {
            ColorType::L8 => ColorSpace::Monochrome,
            ColorType::Rgb8 => ColorSpace::Rgb(RgbChroma::Rgb),
            ColorType::Rgba8 => ColorSpace::Rgb(RgbChroma::Rgba),
            _ => return Err(decoding_error("unsupported HEIF target color type")),
        };

        let img = LibHeif::new()
            .decode(&self.image_handle, target_color_space, Some(options))
            .map_err(heif_error)?;
        if img.color_space() != Some(target_color_space) {
            return Err(decoding_error(format!(
                "decoded color space mismatch: expected {target_color_space:?}, got {:?}",
                img.color_space()
            )));
        }

        let planes = img.planes();
        let plane = match self.color_type {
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
        let expected_storage_bits = u8::try_from(bytes_per_pixel * 8)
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

    fn read_image_boxed(self: Box<Self>, buf: &mut [u8]) -> ImageResult<()> {
        (*self).read_image(buf)
    }
}
