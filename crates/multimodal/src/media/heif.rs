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
    AuxiliaryImagesFilter, Chroma, ColorSpace, DecodingOptions, HeifContext, HeifError,
    HeifErrorCode, HeifErrorSubCode, Image, ImageHandle, LibHeif, RgbChroma, SecurityLimits,
    StreamReader,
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

/// Decode-time `libheif` [`SecurityLimits`] caps derived from the header peak estimate.
#[derive(Clone, Copy)]
struct DecodeBudgetCap {
    /// Caps `SecurityLimits::max_total_memory` (tracked `DataExtent` buffers + pixel planes).
    max_total_memory: u64,
    /// Caps `SecurityLimits::max_image_size_pixels` before codec frame allocation.
    max_image_size_pixels: u64,
}

/// Applies `image::Limits` memory caps (and an optional [`DecodeBudgetCap`] backstop) to a
/// [`HeifContext`]'s [`SecurityLimits`].
///
/// Output dimension limits (`max_image_width` / `max_image_height`) are checked separately on
/// post-transformation output dimensions via [`Limits::check_dimensions`]; `libheif`'s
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

/// Geometry and sample layout of a single HEIF image item (primary or auxiliary alpha).
#[derive(Clone, Copy)]
pub(super) struct HeifItemLayout {
    /// Pre-transform coded (`ispe`) dimensions (or output dimensions when `ispe` is absent).
    pub(super) coded_dims: (u32, u32),
    /// Post-transform (`irot`/`imir`/`clap`) output dimensions.
    pub(super) out_dims: (u32, u32),
    pub(super) color_space: ColorSpace,
    pub(super) luma_bpp: usize,
    pub(super) chroma_bpp: usize,
}

/// Primary and optional auxiliary alpha layout for [`estimate_peak_decode_bytes_for_layout`].
#[derive(Clone, Copy)]
pub(super) struct HeifPeakLayout {
    pub(super) primary: HeifItemLayout,
    pub(super) color_type: ColorType,
    pub(super) has_alpha: bool,
    /// Layout of the separate `auxl` alpha item when present; `None` when alpha is absent or
    /// embedded in the primary image.
    pub(super) alpha: Option<HeifItemLayout>,
    /// Upper bound on coded-item `DataExtent` input buffers tracked against `max_total_memory`
    /// while `HeifContext` is live (`codecs/decoder.cc:82`); bounded by the container byte length.
    pub(super) coded_item_bytes: usize,
}

/// Breakdown of peak live memory across native `libheif` decoding and pooled row copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct HeifPeakEstimate {
    /// Peak live pixel-plane bytes inside `LibHeif::decode` (excluding `DataExtent` buffers).
    pub(super) pixel_decode_bytes: usize,
    /// Peak live `libheif`-tracked bytes inside `LibHeif::decode` (`pixel_decode_bytes` plus
    /// `coded_item_bytes`).
    pub(super) native_decode_bytes: usize,
    /// Peak live bytes during the pooled row copy (`libheif` output plane + packed destination +
    /// `coded_item_bytes`, since `HeifContext` stays alive until `img` is dropped).
    pub(super) copy_phase_bytes: usize,
}

impl HeifPeakEstimate {
    /// Overall peak live bytes across native decoding and pooled row copy.
    pub(super) fn peak_bytes(self) -> usize {
        self.native_decode_bytes.max(self.copy_phase_bytes)
    }
}

/// Largest `libheif` plane allocation across both `(w, h)` and swapped `(h, w)` orientations.
fn plane_max_orient(w: u32, h: u32, bpp: usize) -> usize {
    libheif_plane_alloc_bytes(w, h, bpp).max(libheif_plane_alloc_bytes(h, w, bpp))
}

/// Largest `libheif` plane allocation across planar `channels` or a single interleaved plane.
fn rgb_or_interleaved_bytes(w: u32, h: u32, channels: usize, bpp: usize) -> usize {
    libheif_plane_alloc_bytes(w, h, bpp)
        .saturating_mul(channels)
        .max(libheif_plane_alloc_bytes(
            w,
            h,
            bpp.saturating_mul(channels),
        ))
}

/// Returns `(coded_bytes, post_transform_bytes, transform_peak_bytes, post_channels)` for one
/// `ImageItem::decode_image` pass.
///
/// In `libheif 1.23.7` (`image_item.cc:1370-1478`), `decodingResult` keeps the initial coded
/// image alive across the entire transformation loop while `img` and the next transform output
/// (plus any `4:4:4` upsampling copy for subsampled YCbCr) are simultaneously live.
fn item_transform_peak(item: HeifItemLayout, embedded_alpha: bool) -> (usize, usize, usize, usize) {
    let (coded_w, coded_h) = item.coded_dims;
    let (out_w, out_h) = item.out_dims;
    let luma_bpp = item.luma_bpp;
    let chroma_bpp = item.chroma_bpp;
    let sample_bpp = luma_bpp.max(chroma_bpp);

    // Bound both orientations of BOTH coded and output dimensions so `clap` before 90°/270°
    // `irot` (and vice versa) never undercounts a swapped stride bump.
    let pre_or_post = |bpp: usize| {
        plane_max_orient(coded_w, coded_h, bpp).max(plane_max_orient(out_w, out_h, bpp))
    };

    match item.color_space {
        ColorSpace::Monochrome => {
            let coded = libheif_plane_alloc_bytes(coded_w, coded_h, luma_bpp);
            let post = libheif_plane_alloc_bytes(out_w, out_h, luma_bpp);
            let peak = coded.saturating_add(pre_or_post(luma_bpp).saturating_mul(2));
            (coded, post, peak, 1)
        }
        ColorSpace::YCbCr(chroma @ (Chroma::C420 | Chroma::C422)) => {
            let (cw, ch) = match chroma {
                Chroma::C420 => (coded_w.div_ceil(2), coded_h.div_ceil(2)),
                Chroma::C422 => (coded_w.div_ceil(2), coded_h),
                Chroma::C444 => (coded_w, coded_h),
            };
            let coded = libheif_plane_alloc_bytes(coded_w, coded_h, luma_bpp)
                .saturating_add(libheif_plane_alloc_bytes(cw, ch, chroma_bpp).saturating_mul(2));
            let post = libheif_plane_alloc_bytes(out_w, out_h, sample_bpp).saturating_mul(3);
            // If an even-origin `clap` runs before `irot`, `decodingResult` (coded), `img`
            // (subsampled crop), `converted_444`, and `rotated_444` can all be live together.
            let subsampled_chroma = match chroma {
                Chroma::C420 => {
                    plane_max_orient(coded_w.div_ceil(2), coded_h.div_ceil(2), chroma_bpp).max(
                        plane_max_orient(out_w.div_ceil(2), out_h.div_ceil(2), chroma_bpp),
                    )
                }
                Chroma::C422 => plane_max_orient(coded_w.div_ceil(2), coded_h, chroma_bpp)
                    .max(plane_max_orient(coded_w, coded_h.div_ceil(2), chroma_bpp))
                    .max(plane_max_orient(out_w.div_ceil(2), out_h, chroma_bpp))
                    .max(plane_max_orient(out_w, out_h.div_ceil(2), chroma_bpp)),
                Chroma::C444 => pre_or_post(chroma_bpp),
            };
            let subsampled_pre_or_post =
                pre_or_post(luma_bpp).saturating_add(subsampled_chroma.saturating_mul(2));
            let full_444 = pre_or_post(sample_bpp).saturating_mul(3);
            let peak = coded
                .saturating_add(subsampled_pre_or_post)
                .saturating_add(full_444.saturating_mul(2));
            (coded, post, peak, 3)
        }
        ColorSpace::YCbCr(Chroma::C444) => {
            let coded = libheif_plane_alloc_bytes(coded_w, coded_h, luma_bpp).saturating_add(
                libheif_plane_alloc_bytes(coded_w, coded_h, chroma_bpp).saturating_mul(2),
            );
            let post = libheif_plane_alloc_bytes(out_w, out_h, luma_bpp).saturating_add(
                libheif_plane_alloc_bytes(out_w, out_h, chroma_bpp).saturating_mul(2),
            );
            let one_copy =
                pre_or_post(luma_bpp).saturating_add(pre_or_post(chroma_bpp).saturating_mul(2));
            let peak = coded.saturating_add(one_copy.saturating_mul(2));
            (coded, post, peak, 3)
        }
        ColorSpace::Rgb(_) => {
            let channels = if embedded_alpha { 4 } else { 3 };
            let coded = rgb_or_interleaved_bytes(coded_w, coded_h, channels, sample_bpp);
            let post = rgb_or_interleaved_bytes(out_w, out_h, channels, sample_bpp);
            let one_copy = pre_or_post(sample_bpp)
                .saturating_mul(channels)
                .max(pre_or_post(sample_bpp.saturating_mul(channels)));
            let peak = coded.saturating_add(one_copy.saturating_mul(2));
            (coded, post, peak, channels)
        }
        _ => {
            let coded = rgb_or_interleaved_bytes(coded_w, coded_h, 3, sample_bpp);
            let post = libheif_plane_alloc_bytes(out_w, out_h, sample_bpp).saturating_mul(3);
            let one_copy = pre_or_post(sample_bpp)
                .saturating_mul(3)
                .max(pre_or_post(sample_bpp.saturating_mul(3)));
            let peak = coded.saturating_add(one_copy.saturating_mul(3));
            (coded, post, peak, 3)
        }
    }
}

/// Estimates peak live pixel-buffer bytes during [`decode_into_pool`] across all four phases:
///
/// 1. Primary image transformations (`irot`/`imir`/`clap` in `ImageItem::decode_image`, before
///    alpha attachment), including `decodingResult` retention and pre-crop `4:4:4` upsampling
///    across both coded and output orientations.
/// 2. Alpha auxiliary image decode/transform/scale using the alpha item's own handle layout
///    alongside the live primary images.
/// 3. Multi-step `ColorConversionPipeline::convert_image` (post-transform input + step `in` +
///    step `out` or final `libheif` output plane).
/// 4. Pooled row copy after `LibHeif::decode` releases its source and intermediate images.
///
/// In addition, [`decode_into_pool_with_limits`] enforces this estimate as a decode-time
/// backstop on both `SecurityLimits::max_image_size_pixels` (from `pixel_decode_bytes`, refusing
/// oversized items or grid tiles at `ispe`/coded-size checks before the codec allocates) and
/// `SecurityLimits::max_total_memory` (from `native_decode_bytes`, capping `libheif`'s own
/// tracked `DataExtent` and pixel-plane allocations).
pub(super) fn estimate_peak_decode_bytes_for_layout(layout: HeifPeakLayout) -> HeifPeakEstimate {
    let primary = layout.primary;
    let (out_w, out_h) = primary.out_dims;
    let primary_sample_bpp = primary.luma_bpp.max(primary.chroma_bpp);
    let out_bpp = usize::from(layout.color_type.bytes_per_pixel());

    let destination_bytes = (out_w as usize)
        .saturating_mul(out_h as usize)
        .saturating_mul(out_bpp);
    let libheif_output_bytes = libheif_plane_alloc_bytes(out_w, out_h, out_bpp);

    // Phase 1: primary image decode and `irot`/`imir`/`clap` transforms (before alpha attachment).
    let embedded_alpha = layout.has_alpha && layout.alpha.is_none();
    let (primary_coded_bytes, post_transform_primary_bytes, transform_phase_bytes, _) =
        item_transform_peak(primary, embedded_alpha);

    // Phase 2: alpha auxiliary image decode/transform/scale while primary's `decodingResult` and
    // post-transform `img` are still live (`image_item.cc:1488-1555`).
    let (alpha_phase_bytes, alpha_bpp) = if layout.has_alpha {
        let alpha_item = layout.alpha.unwrap_or(HeifItemLayout {
            color_space: ColorSpace::Monochrome,
            ..primary
        });
        let alpha_sample_bpp = alpha_item.luma_bpp.max(alpha_item.chroma_bpp);
        let (_, alpha_post, alpha_transform_peak, alpha_channels) =
            item_transform_peak(alpha_item, false);
        let scaled_alpha = match alpha_item.color_space {
            ColorSpace::Rgb(_) => {
                rgb_or_interleaved_bytes(out_w, out_h, alpha_channels, alpha_sample_bpp)
            }
            _ => libheif_plane_alloc_bytes(out_w, out_h, alpha_sample_bpp)
                .saturating_mul(alpha_channels),
        };
        let alpha_scale_peak = alpha_post.saturating_add(scaled_alpha);
        let phase_peak = primary_coded_bytes
            .saturating_add(post_transform_primary_bytes)
            .saturating_add(alpha_transform_peak.max(alpha_scale_peak));
        (phase_peak, alpha_sample_bpp)
    } else {
        (0, 0)
    };

    // Phase 3: `ColorConversionPipeline::convert_image` keeps `input` (post-transform primary +
    // alpha) live while each step holds both its `in` and `out` images simultaneously.
    let pipeline_bpp = primary_sample_bpp.max(alpha_bpp);
    let post_transform_input_bytes = if layout.has_alpha {
        match primary.color_space {
            ColorSpace::Rgb(_) => rgb_or_interleaved_bytes(out_w, out_h, 4, pipeline_bpp),
            _ => post_transform_primary_bytes
                .saturating_add(libheif_plane_alloc_bytes(out_w, out_h, alpha_bpp)),
        }
    } else {
        post_transform_primary_bytes
    };
    let conversion_phase_bytes = if pipeline_bpp > 1 {
        let hdr_planar =
            libheif_plane_alloc_bytes(out_w, out_h, pipeline_bpp).saturating_mul(out_bpp);
        post_transform_input_bytes
            .saturating_add(hdr_planar)
            .saturating_add(hdr_planar.max(libheif_output_bytes))
    } else if matches!(primary.color_space, ColorSpace::Monochrome) && !layout.has_alpha {
        post_transform_input_bytes.saturating_add(libheif_output_bytes)
    } else {
        let sdr_planar = libheif_plane_alloc_bytes(out_w, out_h, 1).saturating_mul(out_bpp);
        post_transform_input_bytes
            .saturating_add(sdr_planar)
            .saturating_add(sdr_planar.max(libheif_output_bytes))
    };

    // Phase 4: pooled row copy after `LibHeif::decode` drops source and intermediate planes;
    // `HeifContext` (and its cached `DataExtent` input buffer) stays alive until `img` is dropped.
    let copy_phase_bytes = libheif_output_bytes
        .saturating_add(destination_bytes)
        .saturating_add(layout.coded_item_bytes);

    let pixel_decode_bytes = transform_phase_bytes
        .max(alpha_phase_bytes)
        .max(conversion_phase_bytes);
    let native_decode_bytes = pixel_decode_bytes.saturating_add(layout.coded_item_bytes);
    HeifPeakEstimate {
        pixel_decode_bytes,
        native_decode_bytes,
        copy_phase_bytes,
    }
}

/// Extracts pre/post-transform dimensions and sample depths from an [`ImageHandle`].
fn item_layout_from_handle(handle: &ImageHandle, color_space: ColorSpace) -> HeifItemLayout {
    let out_w = handle.width();
    let out_h = handle.height();
    let coded_dims = match (
        u32::try_from(handle.ispe_width()).ok().filter(|&w| w > 0),
        u32::try_from(handle.ispe_height()).ok().filter(|&h| h > 0),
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
    HeifItemLayout {
        coded_dims,
        out_dims: (out_w, out_h),
        color_space,
        luma_bpp: sample_bytes(handle.luma_bits_per_pixel()),
        chroma_bpp: sample_bytes(handle.chroma_bits_per_pixel()),
    }
}

/// Finds the auxiliary alpha [`ImageHandle`] attached to `image_handle`, if any.
fn find_alpha_handle(image_handle: &ImageHandle) -> Option<ImageHandle> {
    if !image_handle.has_alpha_channel() {
        return None;
    }
    let non_alpha_ids: Vec<_> = image_handle
        .auxiliary_images(AuxiliaryImagesFilter::OMIT_ALPHA)
        .into_iter()
        .map(|h| h.item_id())
        .collect();
    // `libheif/context.cc:955` overwrites `m_alpha_channel` with the last matching alpha aux item.
    image_handle
        .auxiliary_images(None)
        .into_iter()
        .filter(|h| !non_alpha_ids.contains(&h.item_id()))
        .next_back()
}

/// Estimates peak live memory during [`decode_into_pool`] from an [`ImageHandle`] and container
/// length.
fn estimate_peak_decode_bytes(
    image_handle: &ImageHandle,
    color_space: ColorSpace,
    color_type: ColorType,
    coded_item_bytes: usize,
) -> HeifPeakEstimate {
    let has_alpha = image_handle.has_alpha_channel();
    let alpha = find_alpha_handle(image_handle).map(|handle| {
        let alpha_cs = handle
            .preferred_decoding_colorspace()
            .unwrap_or(ColorSpace::Undefined);
        item_layout_from_handle(&handle, alpha_cs)
    });
    estimate_peak_decode_bytes_for_layout(HeifPeakLayout {
        primary: item_layout_from_handle(image_handle, color_space),
        color_type,
        has_alpha,
        alpha,
        coded_item_bytes,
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
    apply_security_limits(&mut context, limits, None)?;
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
    let peak_decode_bytes =
        estimate_peak_decode_bytes(&image_handle, color_space, color_type, bytes.len())
            .peak_bytes();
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
    let (mut context, image_handle, color_space, color_type) = open_heif_bytes(bytes, &limits)?;
    let (width, height) = (image_handle.width(), image_handle.height());
    let (row_size, expected_bytes) = checked_output_layout(width, height, color_type)?;

    limits.check_dimensions(width, height)?;
    let estimate = estimate_peak_decode_bytes(&image_handle, color_space, color_type, bytes.len());
    let copy_bytes = u64::try_from(estimate.copy_phase_bytes).unwrap_or(u64::MAX);
    // Verify the caller's budget can cover the copy phase (output plane + packed destination +
    // cached `DataExtent` bytes) without subtracting it from `limits` while `LibHeif::decode`
    // runs — the destination buffer is allocated only after `LibHeif::decode` frees its source
    // and intermediate planes, so a caller passing `max_alloc = Some(header.peak_decode_bytes)`
    // keeps the full native decode budget.
    limits.clone().reserve(copy_bytes)?;
    apply_security_limits(
        &mut context,
        &limits,
        Some(DecodeBudgetCap {
            max_total_memory: u64::try_from(estimate.native_decode_bytes).unwrap_or(u64::MAX),
            max_image_size_pixels: u64::try_from(estimate.pixel_decode_bytes).unwrap_or(u64::MAX),
        }),
    )?;

    // Run libheif decode before taking the pooled destination buffer so source planes and
    // color-conversion intermediates are freed before the destination is allocated. Keep
    // `HeifContext` alive until `img` is released: libheif accounts `img`'s planes under the
    // context's address (`sMemoryUsage`), so releasing them after the context is destroyed can
    // debit an unrelated concurrent context allocated at the same address.
    let img = decode_heif_image(&image_handle, color_type)?;

    limits.reserve(copy_bytes)?;
    let mut pixels = super::buffer_pool::take(expected_bytes);
    if let Err(err) = copy_decoded_plane(&img, width, height, color_type, row_size, &mut pixels) {
        super::buffer_pool::recycle(pixels);
        return Err(err);
    }
    drop(img);
    drop(image_handle);
    drop(context);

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
