//! Peak live memory model for `libheif 1.23.7` image decoding and pooled row copy.
//!
//! `libheif` pads every plane to at least 64×64 pixels, aligns strides to 16 bytes, adds a
//! 64-byte cache-set offset on 512-byte stride multiples, and keeps multiple intermediate images
//! live across transformations (`irot`/`imir`/`clap`), auxiliary alpha scaling, and multi-step
//! color conversion. This module computes a tight upper bound across all four decode phases so
//! `media`'s request budget and `libheif`'s `SecurityLimits` enforce the same cap.

use image::ColorType;
use libheif_rs::{AuxiliaryImagesFilter, Chroma, ColorSpace, ImageHandle};

/// Geometry and sample layout of a single HEIF image item (primary or auxiliary alpha).
#[derive(Clone, Copy)]
pub(in super::super) struct HeifItemLayout {
    /// Pre-transform coded (`ispe`) dimensions (or output dimensions when `ispe` is absent).
    pub(in super::super) coded_dims: (u32, u32),
    /// Post-transform (`irot`/`imir`/`clap`) output dimensions.
    pub(in super::super) out_dims: (u32, u32),
    pub(in super::super) color_space: ColorSpace,
    pub(in super::super) luma_bpp: usize,
    pub(in super::super) chroma_bpp: usize,
}

impl HeifItemLayout {
    /// Largest per-component sample storage size in bytes (1 for 8-bit, 2 for 10/12-bit).
    fn sample_bpp(self) -> usize {
        self.luma_bpp.max(self.chroma_bpp)
    }

    /// Largest `libheif` plane allocation across both orientations of coded and output sizes, so
    /// `clap` before 90°/270° `irot` (and vice versa) never undercounts a swapped stride bump.
    fn max_oriented_plane_bytes(self, bpp: usize) -> usize {
        plane_max_orient(self.coded_dims.0, self.coded_dims.1, bpp).max(plane_max_orient(
            self.out_dims.0,
            self.out_dims.1,
            bpp,
        ))
    }
}

/// Primary and optional auxiliary alpha layout for `estimate_peak_decode_bytes_for_layout`.
#[derive(Clone, Copy)]
pub(in super::super) struct HeifPeakLayout {
    pub(in super::super) primary: HeifItemLayout,
    pub(in super::super) color_type: ColorType,
    pub(in super::super) has_alpha: bool,
    /// Layout of the separate `auxl` alpha item when present; `None` when alpha is absent or
    /// embedded in the primary image.
    pub(in super::super) alpha: Option<HeifItemLayout>,
    /// Upper bound on coded-item `DataExtent` input buffers tracked against `max_total_memory`
    /// while `HeifContext` is live (`codecs/decoder.cc:82`); bounded by the container byte length.
    pub(in super::super) coded_item_bytes: usize,
}

/// Breakdown of peak live memory across native `libheif` decoding and pooled row copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) struct HeifPeakEstimate {
    /// Peak live pixel-plane bytes inside `LibHeif::decode` (excluding `DataExtent` buffers).
    pub(super) pixel_decode_bytes: usize,
    /// Peak live `libheif`-tracked bytes inside `LibHeif::decode` (`pixel_decode_bytes` plus
    /// `coded_item_bytes`).
    pub(super) native_decode_bytes: usize,
    /// Peak live bytes during the pooled row copy (`libheif` output plane + packed destination +
    /// `coded_item_bytes`, since `HeifContext` stays alive until `img` is dropped).
    pub(in super::super) copy_phase_bytes: usize,
}

impl HeifPeakEstimate {
    /// Overall peak live bytes across native decoding and pooled row copy.
    pub(in super::super) fn peak_bytes(self) -> usize {
        self.native_decode_bytes.max(self.copy_phase_bytes)
    }
}

/// Result of one `ImageItem::decode_image` pass (primary or auxiliary alpha).
#[derive(Clone, Copy)]
struct ItemTransformPeak {
    coded_bytes: usize,
    post_transform_bytes: usize,
    peak_bytes: usize,
    post_channels: usize,
}

/// Exact byte allocation of a single `libheif` `ComponentStorage` plane
/// (`libheif/image/pixelimage.cc`: `rounded_size`, 16-byte stride alignment,
/// 512-byte stride cache-set offset, and 15-byte alignment slack).
pub(in super::super) fn libheif_plane_alloc_bytes(
    width: u32,
    height: u32,
    bytes_per_pixel: usize,
) -> usize {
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

/// Computes transform peak for subsampled YCbCr (`4:2:0` or `4:2:2`), where an even-origin
/// `clap` before `irot` can hold `decodingResult` (coded), a subsampled crop, `converted_444`,
/// and `rotated_444` simultaneously.
fn subsampled_ycbcr_transform_peak(
    item: HeifItemLayout,
    coded_chroma_dims: (u32, u32),
    subsampled_chroma: usize,
) -> ItemTransformPeak {
    let (coded_w, coded_h) = item.coded_dims;
    let (out_w, out_h) = item.out_dims;
    let sample_bpp = item.sample_bpp();

    let coded_bytes = libheif_plane_alloc_bytes(coded_w, coded_h, item.luma_bpp).saturating_add(
        libheif_plane_alloc_bytes(coded_chroma_dims.0, coded_chroma_dims.1, item.chroma_bpp)
            .saturating_mul(2),
    );
    let post_transform_bytes =
        libheif_plane_alloc_bytes(out_w, out_h, sample_bpp).saturating_mul(3);
    let subsampled_pre_or_post = item
        .max_oriented_plane_bytes(item.luma_bpp)
        .saturating_add(subsampled_chroma.saturating_mul(2));
    let full_444 = item.max_oriented_plane_bytes(sample_bpp).saturating_mul(3);
    let peak_bytes = coded_bytes
        .saturating_add(subsampled_pre_or_post)
        .saturating_add(full_444.saturating_mul(2));
    ItemTransformPeak {
        coded_bytes,
        post_transform_bytes,
        peak_bytes,
        post_channels: 3,
    }
}

/// Computes peak live pixel bytes for one `ImageItem::decode_image` pass.
///
/// In `libheif 1.23.7` (`image_item.cc:1370-1478`), `decodingResult` keeps the initial coded
/// image alive across the entire transformation loop while `img` and the next transform output
/// (plus any `4:4:4` upsampling copy for subsampled YCbCr) are simultaneously live.
fn item_transform_peak(item: HeifItemLayout, embedded_alpha: bool) -> ItemTransformPeak {
    let (coded_w, coded_h) = item.coded_dims;
    let (out_w, out_h) = item.out_dims;
    let sample_bpp = item.sample_bpp();

    match item.color_space {
        ColorSpace::Monochrome => {
            let coded_bytes = libheif_plane_alloc_bytes(coded_w, coded_h, item.luma_bpp);
            let post_transform_bytes = libheif_plane_alloc_bytes(out_w, out_h, item.luma_bpp);
            let peak_bytes = coded_bytes.saturating_add(
                item.max_oriented_plane_bytes(item.luma_bpp)
                    .saturating_mul(2),
            );
            ItemTransformPeak {
                coded_bytes,
                post_transform_bytes,
                peak_bytes,
                post_channels: 1,
            }
        }
        ColorSpace::YCbCr(Chroma::C420) => {
            let coded_chroma = (coded_w.div_ceil(2), coded_h.div_ceil(2));
            let subsampled_chroma =
                plane_max_orient(coded_chroma.0, coded_chroma.1, item.chroma_bpp).max(
                    plane_max_orient(out_w.div_ceil(2), out_h.div_ceil(2), item.chroma_bpp),
                );
            subsampled_ycbcr_transform_peak(item, coded_chroma, subsampled_chroma)
        }
        ColorSpace::YCbCr(Chroma::C422) => {
            let coded_chroma = (coded_w.div_ceil(2), coded_h);
            let subsampled_chroma = plane_max_orient(coded_w.div_ceil(2), coded_h, item.chroma_bpp)
                .max(plane_max_orient(
                    coded_w,
                    coded_h.div_ceil(2),
                    item.chroma_bpp,
                ))
                .max(plane_max_orient(out_w.div_ceil(2), out_h, item.chroma_bpp))
                .max(plane_max_orient(out_w, out_h.div_ceil(2), item.chroma_bpp));
            subsampled_ycbcr_transform_peak(item, coded_chroma, subsampled_chroma)
        }
        ColorSpace::YCbCr(Chroma::C444) => {
            let coded_bytes = libheif_plane_alloc_bytes(coded_w, coded_h, item.luma_bpp)
                .saturating_add(
                    libheif_plane_alloc_bytes(coded_w, coded_h, item.chroma_bpp).saturating_mul(2),
                );
            let post_transform_bytes = libheif_plane_alloc_bytes(out_w, out_h, item.luma_bpp)
                .saturating_add(
                    libheif_plane_alloc_bytes(out_w, out_h, item.chroma_bpp).saturating_mul(2),
                );
            let one_copy = item.max_oriented_plane_bytes(item.luma_bpp).saturating_add(
                item.max_oriented_plane_bytes(item.chroma_bpp)
                    .saturating_mul(2),
            );
            let peak_bytes = coded_bytes.saturating_add(one_copy.saturating_mul(2));
            ItemTransformPeak {
                coded_bytes,
                post_transform_bytes,
                peak_bytes,
                post_channels: 3,
            }
        }
        ColorSpace::Rgb(_) => {
            let channels = if embedded_alpha { 4 } else { 3 };
            let coded_bytes = rgb_or_interleaved_bytes(coded_w, coded_h, channels, sample_bpp);
            let post_transform_bytes = rgb_or_interleaved_bytes(out_w, out_h, channels, sample_bpp);
            let one_copy = item
                .max_oriented_plane_bytes(sample_bpp)
                .saturating_mul(channels)
                .max(item.max_oriented_plane_bytes(sample_bpp.saturating_mul(channels)));
            let peak_bytes = coded_bytes.saturating_add(one_copy.saturating_mul(2));
            ItemTransformPeak {
                coded_bytes,
                post_transform_bytes,
                peak_bytes,
                post_channels: channels,
            }
        }
        _ => {
            let coded_bytes = rgb_or_interleaved_bytes(coded_w, coded_h, 3, sample_bpp);
            let post_transform_bytes =
                libheif_plane_alloc_bytes(out_w, out_h, sample_bpp).saturating_mul(3);
            let one_copy = item
                .max_oriented_plane_bytes(sample_bpp)
                .saturating_mul(3)
                .max(item.max_oriented_plane_bytes(sample_bpp.saturating_mul(3)));
            let peak_bytes = coded_bytes.saturating_add(one_copy.saturating_mul(3));
            ItemTransformPeak {
                coded_bytes,
                post_transform_bytes,
                peak_bytes,
                post_channels: 3,
            }
        }
    }
}

/// Phase 2: auxiliary alpha decode/transform/scale while primary's `decodingResult` and
/// post-transform `img` remain live (`image_item.cc:1488-1555`).
fn alpha_phase_peak(layout: HeifPeakLayout, primary_peak: ItemTransformPeak) -> (usize, usize) {
    if !layout.has_alpha {
        return (0, 0);
    }
    let (out_w, out_h) = layout.primary.out_dims;
    let alpha_item = layout.alpha.unwrap_or(HeifItemLayout {
        color_space: ColorSpace::Monochrome,
        ..layout.primary
    });
    let alpha_bpp = alpha_item.sample_bpp();
    let alpha_transform = item_transform_peak(alpha_item, false);
    let scaled_alpha = match alpha_item.color_space {
        ColorSpace::Rgb(_) => {
            rgb_or_interleaved_bytes(out_w, out_h, alpha_transform.post_channels, alpha_bpp)
        }
        _ => libheif_plane_alloc_bytes(out_w, out_h, alpha_bpp)
            .saturating_mul(alpha_transform.post_channels),
    };
    let alpha_scale_peak = alpha_transform
        .post_transform_bytes
        .saturating_add(scaled_alpha);
    let phase_peak = primary_peak
        .coded_bytes
        .saturating_add(primary_peak.post_transform_bytes)
        .saturating_add(alpha_transform.peak_bytes.max(alpha_scale_peak));
    (phase_peak, alpha_bpp)
}

/// Phase 3: `ColorConversionPipeline::convert_image` keeps its post-transform input live while
/// each pipeline step holds both its `in` and `out` images simultaneously.
fn conversion_phase_peak(
    layout: HeifPeakLayout,
    primary_post_bytes: usize,
    alpha_bpp: usize,
    out_bpp: usize,
    libheif_output_bytes: usize,
) -> usize {
    let primary = layout.primary;
    let (out_w, out_h) = primary.out_dims;
    let pipeline_bpp = primary.sample_bpp().max(alpha_bpp);
    let post_transform_input_bytes = if layout.has_alpha {
        match primary.color_space {
            ColorSpace::Rgb(_) => rgb_or_interleaved_bytes(out_w, out_h, 4, pipeline_bpp),
            _ => primary_post_bytes
                .saturating_add(libheif_plane_alloc_bytes(out_w, out_h, alpha_bpp)),
        }
    } else {
        primary_post_bytes
    };

    if pipeline_bpp > 1 {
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
    }
}

/// Estimates peak live pixel-buffer bytes during `decode_into_pool` across all four phases:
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
/// `decode_into_pool_with_limits` enforces this estimate as a decode-time backstop on both
/// `SecurityLimits::max_image_size_pixels` (from `pixel_decode_bytes`, refusing oversized items
/// or grid tiles at `ispe`/coded-size checks before the codec allocates) and
/// `SecurityLimits::max_total_memory` (from `native_decode_bytes`, capping `libheif`'s own
/// tracked `DataExtent` and pixel-plane allocations).
pub(in super::super) fn estimate_peak_decode_bytes_for_layout(
    layout: HeifPeakLayout,
) -> HeifPeakEstimate {
    let (out_w, out_h) = layout.primary.out_dims;
    let out_bpp = usize::from(layout.color_type.bytes_per_pixel());

    let destination_bytes = (out_w as usize)
        .saturating_mul(out_h as usize)
        .saturating_mul(out_bpp);
    let destination_bytes = pooled_destination_charge(destination_bytes);
    let libheif_output_bytes = libheif_plane_alloc_bytes(out_w, out_h, out_bpp);

    let embedded_alpha = layout.has_alpha && layout.alpha.is_none();
    let primary_peak = item_transform_peak(layout.primary, embedded_alpha);
    let (alpha_bytes, alpha_bpp) = alpha_phase_peak(layout, primary_peak);
    let conversion_bytes = conversion_phase_peak(
        layout,
        primary_peak.post_transform_bytes,
        alpha_bpp,
        out_bpp,
        libheif_output_bytes,
    );

    // Phase 4: pooled row copy after `LibHeif::decode` drops source and intermediate planes;
    // `HeifContext` (and its cached `DataExtent` input buffer) stays alive until `img` is dropped.
    let copy_phase_bytes = libheif_output_bytes
        .saturating_add(destination_bytes)
        .saturating_add(layout.coded_item_bytes);

    let pixel_decode_bytes = primary_peak
        .peak_bytes
        .max(alpha_bytes)
        .max(conversion_bytes);
    let native_decode_bytes = pixel_decode_bytes.saturating_add(layout.coded_item_bytes);
    HeifPeakEstimate {
        pixel_decode_bytes,
        native_decode_bytes,
        copy_phase_bytes,
    }
}

/// Bytes the pooled destination can hold while the row copy runs: the pool rounds a take up to
/// its size class, and above the top class it may hand out the waiting buffer (up to `BOUND`),
/// whose capacity `take_over` has already subtracted from the pool's idle accounting.
fn pooled_destination_charge(len: usize) -> usize {
    if len > crate::buffer_pool::LARGEST {
        len.max(crate::buffer_pool::BOUND)
    } else {
        crate::buffer_pool::allocation_capacity(len)
    }
}

/// Extracts pre/post-transform dimensions and sample depths from an `ImageHandle`.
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

/// Finds the auxiliary alpha `ImageHandle` attached to `image_handle`, if any.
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
        .rfind(|h| !non_alpha_ids.contains(&h.item_id()))
}

/// Estimates peak live memory during `decode_into_pool` from an `ImageHandle` and container
/// length.
pub(super) fn estimate_peak_decode_bytes(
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
