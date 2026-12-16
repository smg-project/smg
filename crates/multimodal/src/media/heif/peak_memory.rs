//! Peak live memory model for `libheif 1.23.7` image decoding and pooled row copy.
//!
//! `libheif` pads every plane to at least 64×64 pixels, aligns strides to 16 bytes, adds a
//! 64-byte cache-set offset on 512-byte stride multiples, and keeps multiple intermediate images
//! live across transformations (`irot`/`imir`/`clap`), auxiliary alpha scaling, and multi-step
//! color conversion. This module computes an upper bound across all four decode phases so
//! `media`'s request budget and `libheif`'s `SecurityLimits` enforce the same cap.

use std::ops::{Deref, DerefMut};

use image::{ColorType, ImageResult};
use libheif_rs::{AuxiliaryImagesFilter, Chroma, ColorSpace, HeifContext, ImageHandle};

/// Tile-decoding thread cap configured on `HeifContext` and assumed by grid peak modeling.
pub(super) const MAX_GRID_DECODING_THREADS: usize = 4;

/// Maximum nesting depth when resolving derived `dimg` item chains (`grid`/`iovl`/`iden`).
const MAX_DERIVED_DEPTH: usize = 16;

/// Stack capacity for derived-type and `dimg` reference metadata before spilling to the heap.
const INLINE_DERIVED_ITEMS: usize = 8;

/// Stack capacity for `iinf` item IDs and resolver cache entries before spilling to the heap.
const INLINE_META_ITEMS: usize = 16;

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
    /// while `HeifContext` is live (`codecs/decoder.cc:82`); bounded by container length.
    pub(in super::super) coded_item_bytes: usize,
}

/// Breakdown of peak live memory across native `libheif` decoding and pooled row copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) struct HeifPeakEstimate {
    /// Peak live pixel-plane bytes inside `LibHeif::decode` (excluding `DataExtent` buffers).
    #[cfg(test)]
    pub(in super::super) pixel_decode_bytes: usize,
    /// Peak live `libheif` `MemoryHandle`-tracked bytes inside `LibHeif::decode`
    /// (`pixel_decode_bytes` + cached `DataExtent` `m_raw` buffer).
    pub(in super::super) tracked_native_decode_bytes: usize,
    /// Process peak during native `LibHeif::decode` (tracked peak plus untracked
    /// compressed-data / codec packet copies and retained header box payloads).
    pub(in super::super) native_decode_bytes: usize,
    /// Peak live bytes during pooled row copy (`libheif` output plane + pooled destination
    /// capacity + cached `DataExtent` `m_raw` + retained header box payloads).
    pub(in super::super) copy_phase_bytes: usize,
    /// `SecurityLimits::max_image_size_pixels` cap for `LibHeif::decode`.
    pub(in super::super) max_image_size_pixels: u64,
    /// Distinct coded pixels across derived child items (`None` for non-derived containers).
    #[cfg(test)]
    pub(in super::super) derived_distinct_pixels: Option<u64>,
}

impl HeifPeakEstimate {
    /// Overall peak live bytes across native decoding and pooled row copy.
    pub(in super::super) fn peak_bytes(self) -> usize {
        self.native_decode_bytes.max(self.copy_phase_bytes)
    }
}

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

fn plane_max_orient(w: u32, h: u32, bpp: usize) -> usize {
    libheif_plane_alloc_bytes(w, h, bpp).max(libheif_plane_alloc_bytes(h, w, bpp))
}

fn rgb_or_interleaved_bytes(w: u32, h: u32, channels: usize, bpp: usize) -> usize {
    libheif_plane_alloc_bytes(w, h, bpp)
        .saturating_mul(channels)
        .max(libheif_plane_alloc_bytes(
            w,
            h,
            bpp.saturating_mul(channels),
        ))
}

/// Transform peak for subsampled YCbCr (`4:2:0` or `4:2:2`), where an even-origin `clap` before
/// `irot` can hold `decodingResult`, a subsampled crop, `converted_444`, and `rotated_444` at once.
fn subsampled_ycbcr_transform_peak(
    item: HeifItemLayout,
    coded_chroma: (u32, u32),
    subsampled_chroma: usize,
) -> ItemTransformPeak {
    let (cw, ch) = item.coded_dims;
    let (ow, oh) = item.out_dims;
    let bpp = item.sample_bpp();
    let coded_bytes = libheif_plane_alloc_bytes(cw, ch, item.luma_bpp).saturating_add(
        libheif_plane_alloc_bytes(coded_chroma.0, coded_chroma.1, item.chroma_bpp)
            .saturating_mul(2),
    );
    let post_transform_bytes = libheif_plane_alloc_bytes(ow, oh, bpp).saturating_mul(3);
    let subsampled = item
        .max_oriented_plane_bytes(item.luma_bpp)
        .saturating_add(subsampled_chroma.saturating_mul(2));
    let full_444 = item.max_oriented_plane_bytes(bpp).saturating_mul(3);
    ItemTransformPeak {
        coded_bytes,
        post_transform_bytes,
        peak_bytes: coded_bytes
            .saturating_add(subsampled)
            .saturating_add(full_444.saturating_mul(2)),
        post_channels: 3,
    }
}

/// Peak live pixel bytes for one `ImageItem::decode_image` pass (`image_item.cc:1370-1478`).
fn item_transform_peak(item: HeifItemLayout, embedded_alpha: bool) -> ItemTransformPeak {
    let (cw, ch) = item.coded_dims;
    let (ow, oh) = item.out_dims;
    let bpp = item.sample_bpp();
    let non_subsampled =
        |coded_bytes, post_transform_bytes, one_copy: usize, copies: usize, post_channels| {
            ItemTransformPeak {
                coded_bytes,
                post_transform_bytes,
                peak_bytes: coded_bytes.saturating_add(one_copy.saturating_mul(copies)),
                post_channels,
            }
        };
    let rgb_copy = |channels: usize| {
        item.max_oriented_plane_bytes(bpp)
            .saturating_mul(channels)
            .max(item.max_oriented_plane_bytes(bpp.saturating_mul(channels)))
    };

    match item.color_space {
        ColorSpace::Monochrome => non_subsampled(
            libheif_plane_alloc_bytes(cw, ch, item.luma_bpp),
            libheif_plane_alloc_bytes(ow, oh, item.luma_bpp),
            item.max_oriented_plane_bytes(item.luma_bpp),
            2,
            1,
        ),
        ColorSpace::YCbCr(Chroma::C420) => {
            let coded_chroma = (cw.div_ceil(2), ch.div_ceil(2));
            let subsampled_chroma =
                plane_max_orient(coded_chroma.0, coded_chroma.1, item.chroma_bpp).max(
                    plane_max_orient(ow.div_ceil(2), oh.div_ceil(2), item.chroma_bpp),
                );
            subsampled_ycbcr_transform_peak(item, coded_chroma, subsampled_chroma)
        }
        ColorSpace::YCbCr(Chroma::C422) => {
            let coded_chroma = (cw.div_ceil(2), ch);
            let subsampled_chroma = [
                coded_chroma,
                (cw, ch.div_ceil(2)),
                (ow.div_ceil(2), oh),
                (ow, oh.div_ceil(2)),
            ]
            .into_iter()
            .fold(0, |acc, (w, h)| {
                acc.max(plane_max_orient(w, h, item.chroma_bpp))
            });
            subsampled_ycbcr_transform_peak(item, coded_chroma, subsampled_chroma)
        }
        ColorSpace::YCbCr(Chroma::C444) => {
            let plane_sum = |w, h| {
                libheif_plane_alloc_bytes(w, h, item.luma_bpp).saturating_add(
                    libheif_plane_alloc_bytes(w, h, item.chroma_bpp).saturating_mul(2),
                )
            };
            let one_copy = item.max_oriented_plane_bytes(item.luma_bpp).saturating_add(
                item.max_oriented_plane_bytes(item.chroma_bpp)
                    .saturating_mul(2),
            );
            non_subsampled(plane_sum(cw, ch), plane_sum(ow, oh), one_copy, 2, 3)
        }
        ColorSpace::Rgb(_) => {
            let channels = if embedded_alpha { 4 } else { 3 };
            non_subsampled(
                rgb_or_interleaved_bytes(cw, ch, channels, bpp),
                rgb_or_interleaved_bytes(ow, oh, channels, bpp),
                rgb_copy(channels),
                2,
                channels,
            )
        }
        _ => non_subsampled(
            rgb_or_interleaved_bytes(cw, ch, 3, bpp),
            libheif_plane_alloc_bytes(ow, oh, bpp).saturating_mul(3),
            rgb_copy(3),
            3,
            3,
        ),
    }
}

/// Phase 2: auxiliary alpha decode/transform/scale while primary's `decodingResult` and
/// post-transform `img` remain live (`image_item.cc:1488-1555`).
fn alpha_phase_peak(
    primary: HeifItemLayout,
    primary_peak: ItemTransformPeak,
    has_alpha: bool,
    alpha: Option<HeifItemLayout>,
    alpha_derived_peak: Option<usize>,
) -> (usize, usize) {
    if !has_alpha {
        return (0, 0);
    }
    let (ow, oh) = primary.out_dims;
    let alpha_item = alpha.unwrap_or(HeifItemLayout {
        color_space: ColorSpace::Monochrome,
        ..primary
    });
    let alpha_bpp = alpha_item.sample_bpp();
    let alpha_transform = item_transform_peak(alpha_item, false);
    let scaled_alpha = match alpha_item.color_space {
        ColorSpace::Rgb(_) => {
            rgb_or_interleaved_bytes(ow, oh, alpha_transform.post_channels, alpha_bpp)
        }
        _ => libheif_plane_alloc_bytes(ow, oh, alpha_bpp)
            .saturating_mul(alpha_transform.post_channels),
    };
    let alpha_decode_peak = alpha_transform
        .peak_bytes
        .max(
            alpha_transform
                .post_transform_bytes
                .saturating_add(scaled_alpha),
        )
        .max(alpha_derived_peak.unwrap_or(0));
    let phase_peak = primary_peak
        .coded_bytes
        .saturating_add(primary_peak.post_transform_bytes)
        .saturating_add(alpha_decode_peak);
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
    let (ow, oh) = primary.out_dims;
    let pipeline_bpp = primary.sample_bpp().max(alpha_bpp);
    let post_input = if layout.has_alpha {
        match primary.color_space {
            ColorSpace::Rgb(_) => rgb_or_interleaved_bytes(ow, oh, 4, pipeline_bpp),
            _ => primary_post_bytes.saturating_add(libheif_plane_alloc_bytes(ow, oh, alpha_bpp)),
        }
    } else {
        primary_post_bytes
    };

    if matches!(primary.color_space, ColorSpace::Monochrome)
        && !layout.has_alpha
        && pipeline_bpp <= 1
    {
        return post_input.saturating_add(libheif_output_bytes);
    }
    let planar = libheif_plane_alloc_bytes(ow, oh, pipeline_bpp).saturating_mul(out_bpp);
    post_input
        .saturating_add(planar)
        .saturating_add(planar.max(libheif_output_bytes))
}

fn build_peak_estimate(
    layout: HeifPeakLayout,
    primary_derived: Option<usize>,
    alpha_derived: Option<usize>,
    derived_distinct_pixels: Option<u64>,
    retained_header_bytes: usize,
) -> HeifPeakEstimate {
    let (ow, oh) = layout.primary.out_dims;
    let out_bpp = usize::from(layout.color_type.bytes_per_pixel());
    let destination_bytes = pooled_destination_charge(
        (ow as usize)
            .saturating_mul(oh as usize)
            .saturating_mul(out_bpp),
    );
    let libheif_output_bytes = libheif_plane_alloc_bytes(ow, oh, out_bpp);

    let embedded_alpha = layout.has_alpha && layout.alpha.is_none();
    let primary_peak = item_transform_peak(layout.primary, embedded_alpha);
    let (alpha_bytes, alpha_bpp) = alpha_phase_peak(
        layout.primary,
        primary_peak,
        layout.has_alpha,
        layout.alpha,
        alpha_derived,
    );
    let conversion_bytes = conversion_phase_peak(
        layout,
        primary_peak.post_transform_bytes,
        alpha_bpp,
        out_bpp,
        libheif_output_bytes,
    );
    // Phase 4: pooled row copy after `LibHeif::decode` drops source and intermediate planes;
    // `HeifContext` (and its cached `DataExtent` and retained header box trees) stays alive until drop.
    let copy_phase_bytes = libheif_output_bytes
        .saturating_add(destination_bytes)
        .saturating_add(layout.coded_item_bytes)
        .saturating_add(retained_header_bytes);

    let pixel_decode_bytes = primary_peak
        .peak_bytes
        .max(alpha_bytes)
        .max(conversion_bytes)
        .max(primary_derived.unwrap_or(0));
    let tracked_native_decode_bytes = pixel_decode_bytes.saturating_add(layout.coded_item_bytes);
    // `Decoder::get_compressed_data` (`codecs/decoder.cc:324`) and codec packet queues
    // (e.g. `dav1d_data_create` in `plugins/decoder_dav1d.cc:210-215`) can hold two untracked
    // compressed-data copies simultaneously alongside cached `DataExtent::m_raw`.
    let native_decode_bytes = tracked_native_decode_bytes
        .saturating_add(layout.coded_item_bytes.saturating_mul(2))
        .saturating_add(retained_header_bytes);
    let mut max_image_size_pixels = u64::try_from(pixel_decode_bytes).unwrap_or(u64::MAX);
    if let Some(extra_pixels) = derived_distinct_pixels {
        let primary_pixels = layout_coded_pixels(layout.primary)
            .saturating_add(layout.alpha.map_or(0, layout_coded_pixels));
        max_image_size_pixels =
            max_image_size_pixels.max(primary_pixels.saturating_add(extra_pixels));
    }
    HeifPeakEstimate {
        #[cfg(test)]
        pixel_decode_bytes,
        tracked_native_decode_bytes,
        native_decode_bytes,
        copy_phase_bytes,
        max_image_size_pixels,
        #[cfg(test)]
        derived_distinct_pixels,
    }
}

/// Estimates peak live pixel-buffer bytes during `decode_into_pool` across all four phases.
#[cfg(test)]
pub(in super::super) fn estimate_peak_decode_bytes_for_layout(
    layout: HeifPeakLayout,
) -> HeifPeakEstimate {
    build_peak_estimate(layout, None, None, None, 0)
}

/// Bytes the pooled destination can hold while the row copy runs: the pool rounds a take up to
/// its size class, and above the top class it may hand out the waiting buffer (up to `BOUND`).
pub(in super::super) fn pooled_destination_charge(len: usize) -> usize {
    if len > crate::buffer_pool::LARGEST {
        len.max(crate::buffer_pool::BOUND)
    } else {
        crate::buffer_pool::allocation_capacity(len)
    }
}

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

fn alpha_item_and_layout(
    image_handle: &ImageHandle,
) -> (Option<ImageHandle>, Option<HeifItemLayout>) {
    if !image_handle.has_alpha_channel() {
        return (None, None);
    }
    let non_alpha = image_handle.auxiliary_images(AuxiliaryImagesFilter::OMIT_ALPHA);
    // `libheif/context.cc:955` overwrites `m_alpha_channel` with the last matching alpha aux item.
    let alpha_handle = image_handle
        .auxiliary_images(None)
        .into_iter()
        .rfind(|h| non_alpha.iter().all(|other| other.item_id() != h.item_id()));
    let layout = alpha_handle.as_ref().map(|ah| {
        let cs = ah
            .preferred_decoding_colorspace()
            .unwrap_or(ColorSpace::Undefined);
        item_layout_from_handle(ah, cs)
    });
    (alpha_handle, layout)
}

fn layout_coded_pixels(layout: HeifItemLayout) -> u64 {
    let coded = u64::from(layout.coded_dims.0).saturating_mul(u64::from(layout.coded_dims.1));
    let out = u64::from(layout.out_dims.0).saturating_mul(u64::from(layout.out_dims.1));
    coded.max(out)
}

fn parse_box_header(input: &[u8]) -> Option<([u8; 4], usize, usize)> {
    if input.len() < 8 {
        return None;
    }
    let raw_size = u32::from_be_bytes([input[0], input[1], input[2], input[3]]);
    let box_type = [input[4], input[5], input[6], input[7]];
    let (mut header_len, total_len) = match raw_size {
        0 => (8usize, input.len()),
        1 => {
            let large_size = u64::from_be_bytes(input.get(8..16)?.try_into().ok()?);
            // `libheif/box.cc:260-282` treats `size == 1, large_size == 0` as extending to EOF.
            let total = if large_size == 0 {
                input.len()
            } else {
                usize::try_from(large_size).ok()?
            };
            (16usize, total)
        }
        size => (8usize, size as usize),
    };
    if box_type == *b"uuid" {
        header_len += 16;
        if input.len() < header_len {
            return None;
        }
    }
    Some((box_type, header_len, total_len))
}

fn next_isobmff_box(input: &[u8]) -> Option<([u8; 4], &[u8], &[u8])> {
    let (box_type, header_len, total_len) = parse_box_header(input)?;
    if total_len < header_len || total_len > input.len() {
        return None;
    }
    Some((box_type, &input[header_len..total_len], &input[total_len..]))
}

/// Matches `libheif`'s `FileLayout::MAXIMUM_BOX_HEADER_SIZE` (`file_layout.h:88`).
const MAXIMUM_BOX_HEADER_SIZE: usize = 32;

/// Steps top-level boxes matching `FileLayout::read` (`file_layout.cc:66-295`), including skipped
/// boxes whose declared `1 <= size < header_len` advances `next_box_start` via `parse_header`.
fn visit_top_level_boxes<'a>(bytes: &'a [u8], mut on_box: impl FnMut([u8; 4], &'a [u8])) {
    let Some((ftyp_type, _, mut cursor)) = next_isobmff_box(bytes) else {
        return;
    };
    if ftyp_type != *b"ftyp" || cursor.is_empty() {
        return;
    }
    // `FileLayout::read` stops before reading any header starting within
    // `MAXIMUM_BOX_HEADER_SIZE` bytes of EOF (`file_layout.cc:109-123`).
    while cursor.len() >= MAXIMUM_BOX_HEADER_SIZE {
        let Some((box_type, header_len, total_len)) = parse_box_header(cursor) else {
            return;
        };
        if total_len > cursor.len() {
            return;
        }
        if matches!(&box_type, b"meta" | b"mini" | b"moov") {
            if total_len < header_len {
                return;
            }
            on_box(box_type, &cursor[header_len..total_len]);
        }
        if total_len == 0 {
            return;
        }
        cursor = &cursor[total_len..];
    }
}

fn read_be_u16(bytes: &[u8], offset: usize) -> Option<u16> {
    Some(u16::from_be_bytes(
        bytes.get(offset..offset + 2)?.try_into().ok()?,
    ))
}

fn read_item_id(bytes: &[u8], offset: usize, id_size: usize) -> Option<u32> {
    match id_size {
        2 => read_be_u16(bytes, offset).map(u32::from),
        4 => Some(u32::from_be_bytes(
            bytes.get(offset..offset + 4)?.try_into().ok()?,
        )),
        _ => None,
    }
}

/// Inline-first buffer that avoids heap allocations for typical containers while using an exact
/// pre-accounted `Vec` when metadata counts exceed `N`.
enum ScratchList<T: Copy + Default, const N: usize> {
    Inline { len: usize, buf: [T; N] },
    Heap(Vec<T>),
}

impl<T: Copy + Default, const N: usize> ScratchList<T, N> {
    fn with_capacity(cap: usize) -> Self {
        if cap <= N {
            Self::Inline {
                len: 0,
                buf: [T::default(); N],
            }
        } else {
            Self::Heap(Vec::with_capacity(cap))
        }
    }

    fn filled(len: usize) -> Self {
        if len <= N {
            Self::Inline {
                len,
                buf: [T::default(); N],
            }
        } else {
            Self::Heap(vec![T::default(); len])
        }
    }

    fn push(&mut self, value: T) {
        match self {
            Self::Inline { len, buf } if *len < N => {
                buf[*len] = value;
                *len += 1;
            }
            Self::Inline { len, buf } => {
                let mut vec = Vec::with_capacity(N + 1);
                vec.extend_from_slice(&buf[..*len]);
                vec.push(value);
                *self = Self::Heap(vec);
            }
            Self::Heap(vec) => vec.push(value),
        }
    }

    fn truncate(&mut self, new_len: usize) {
        match self {
            Self::Inline { len, .. } => *len = (*len).min(new_len),
            Self::Heap(vec) => vec.truncate(new_len),
        }
    }
}

impl<T: Copy + Default, const N: usize> Deref for ScratchList<T, N> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        match self {
            Self::Inline { len, buf } => &buf[..*len],
            Self::Heap(vec) => vec,
        }
    }
}

impl<T: Copy + Default, const N: usize> DerefMut for ScratchList<T, N> {
    fn deref_mut(&mut self) -> &mut [T] {
        match self {
            Self::Inline { len, buf } => &mut buf[..*len],
            Self::Heap(vec) => vec,
        }
    }
}

#[derive(Clone, Copy, Default)]
enum DerivedKind {
    #[default]
    Grid,
    Iovl,
    Iden,
}

impl DerivedKind {
    fn from_fourcc(fourcc: [u8; 4]) -> Option<Self> {
        match &fourcc {
            b"grid" => Some(Self::Grid),
            b"iovl" => Some(Self::Iovl),
            b"iden" => Some(Self::Iden),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct DerivedTypeEntry {
    item_id: u32,
    kind: DerivedKind,
}

#[derive(Clone, Copy, Default)]
struct DimgRefSlice<'a> {
    from_id: u32,
    id_size: u8,
    raw_ids: &'a [u8],
}

/// Matches `libheif/security_limits.h` (`MAX_BOX_NESTING_LEVEL = 20`).
const MAX_BOX_NESTING_LEVEL: usize = 20;

#[derive(Default)]
struct MetaCounts {
    infe_items: usize,
    derived_types: usize,
    dimg_boxes: usize,
    icc_profile_bytes: usize,
    mini_box_bytes: usize,
    retained_box_bytes: usize,
    desynced: bool,
}

/// Scans top-level ISOBMFF boxes to locate the active (`last`) `meta` container's child slice,
/// matching `FileLayout::read` (`file_layout.cc:175`).
fn meta_children_slice(bytes: &[u8]) -> Option<&[u8]> {
    let mut last = None;
    visit_top_level_boxes(bytes, |box_type, payload| {
        if box_type == *b"meta" {
            last = (payload.len() >= 4 && payload[0] == 0).then(|| &payload[4..]);
        }
    });
    last
}

fn parse_infe(payload: &[u8]) -> Option<(u32, Option<DerivedKind>)> {
    match *payload.first()? {
        0 | 1 if payload.len() >= 8 => read_be_u16(payload, 4).map(|id| (u32::from(id), None)),
        v @ (2 | 3) => {
            let id_size = if v == 2 { 2 } else { 4 };
            let id = read_item_id(payload, 4, id_size)?;
            let fourcc: [u8; 4] = payload
                .get(4 + id_size + 2..4 + id_size + 6)?
                .try_into()
                .ok()?;
            Some((id, DerivedKind::from_fourcc(fourcc)))
        }
        _ => None,
    }
}

fn visit_iinf_box(payload: &[u8], on_infe: &mut impl FnMut(u32, Option<DerivedKind>)) {
    let Some(&version) = payload.first().filter(|_| payload.len() >= 6) else {
        return;
    };
    let (count, mut entries) = if version == 0 {
        let Some(c) = read_be_u16(payload, 4) else {
            return;
        };
        (usize::from(c), &payload[6..])
    } else {
        let Some(c) = read_item_id(payload, 4, 4) else {
            return;
        };
        (c as usize, &payload[8..])
    };
    for _ in 0..count.min(entries.len()) {
        let Some((entry_type, entry_payload, next_entries)) = next_isobmff_box(entries) else {
            break;
        };
        if entry_type == *b"infe" {
            if let Some((id, kind)) = parse_infe(entry_payload) {
                on_infe(id, kind);
            }
        }
        entries = next_entries;
    }
}

fn visit_iref_dimg<'a>(payload: &'a [u8], on_dimg: &mut impl FnMut(DimgRefSlice<'a>)) -> bool {
    let Some(&version) = payload.first().filter(|_| payload.len() >= 4) else {
        return true;
    };
    let id_size = match version {
        0 => 2usize,
        1 => 4usize,
        _ => return false,
    };
    let mut ref_cursor = &payload[4..];
    while let Some((ref_type, ref_payload, next_refs)) = next_isobmff_box(ref_cursor) {
        if ref_type == *b"dimg" {
            if let (Some(from_id), Some(ref_count)) = (
                read_item_id(ref_payload, 0, id_size),
                read_be_u16(ref_payload, id_size),
            ) {
                let ref_count = usize::from(ref_count);
                let list_offset = id_size + 2;
                let end = ref_count
                    .checked_mul(id_size)
                    .and_then(|n| list_offset.checked_add(n));
                if ref_count > 0 {
                    if let Some(raw_ids) = end.and_then(|e| ref_payload.get(list_offset..e)) {
                        on_dimg(DimgRefSlice {
                            from_id,
                            id_size: id_size as u8,
                            raw_ids,
                        });
                    }
                }
            }
        }
        ref_cursor = next_refs;
    }
    true
}

/// Walks ISOBMFF `meta` -> (`iinf`, `iref` `dimg`) without allocating.
fn visit_derived_meta_boxes<'a>(
    bytes: &'a [u8],
    mut on_infe: impl FnMut(u32, Option<DerivedKind>),
    mut on_dimg: impl FnMut(DimgRefSlice<'a>),
) {
    let Some(mut meta_cursor) = meta_children_slice(bytes) else {
        return;
    };
    while let Some((box_type, payload, rest)) = next_isobmff_box(meta_cursor) {
        if box_type == *b"iinf" {
            visit_iinf_box(payload, &mut on_infe);
        } else if box_type == *b"iref" && !visit_iref_dimg(payload, &mut on_dimg) {
            return;
        }
        meta_cursor = rest;
    }
}

/// Child-box slice for every ISOBMFF box whose `libheif 1.23.7` `parse()` calls `read_children`
/// or `Box::read` (`box.cc`, `sequences/seq_boxes.cc`, `codecs/jpeg2000_boxes.cc`).
fn box_children_slice(box_type: [u8; 4], payload: &[u8]) -> Option<&[u8]> {
    match &box_type {
        b"iprp" | b"ipco" | b"grpl" | b"dinf" | b"j2kH" | b"moov" | b"trak" | b"mdia" | b"minf"
        | b"stbl" | b"edts" => Some(payload),
        b"meta" => (payload.len() >= 4 && payload[0] == 0).then(|| &payload[4..]),
        b"iinf" => match *payload.first()? {
            0 => payload.get(6..),
            _ => payload.get(8..),
        },
        b"dref" | b"stsd" => (payload.len() >= 8 && payload[0] == 0).then(|| &payload[8..]),
        b"urim" => payload.get(8..),
        b"av01" | b"hvc1" | b"vvc1" | b"avc1" | b"j2ki" | b"mjpg" | b"uncv" => payload.get(78..),
        _ => None,
    }
}

fn scan_header_box(
    box_type: [u8; 4],
    payload: &[u8],
    depth: usize,
    icc_profile_bytes: &mut usize,
    mini_box_bytes: &mut usize,
    desynced: &mut bool,
) {
    if depth > MAX_BOX_NESTING_LEVEL || *desynced {
        return;
    }
    if box_type == *b"colr" && matches!(payload.get(..4), Some(b"prof" | b"rICC")) {
        *icc_profile_bytes = icc_profile_bytes.saturating_add(payload.len().saturating_sub(4));
        return;
    }
    if box_type == *b"mini" {
        *mini_box_bytes = mini_box_bytes.saturating_add(payload.len());
        return;
    }
    // `VisualSampleEntry::parse` calls `read_fixed_string(32)` at offset 42 (`seq_boxes.cc:1356`,
    // `bitstream.cc:434-448`), leaving the stream cursor 31 bytes early if `compressorname[0] > 31`.
    if matches!(
        &box_type,
        b"av01" | b"hvc1" | b"vvc1" | b"avc1" | b"j2ki" | b"mjpg" | b"uncv"
    ) && payload.len() >= 78
        && payload[42] > 31
    {
        *desynced = true;
        return;
    }
    let Some(mut children) = box_children_slice(box_type, payload) else {
        return;
    };
    while let Some((child_type, child_payload, rest)) = next_isobmff_box(children) {
        scan_header_box(
            child_type,
            child_payload,
            depth + 1,
            icc_profile_bytes,
            mini_box_bytes,
            desynced,
        );
        if *desynced {
            return;
        }
        children = rest;
    }
}

fn scan_meta_counts(bytes: &[u8]) -> MetaCounts {
    let mut counts = MetaCounts::default();
    visit_top_level_boxes(bytes, |box_type, payload| {
        counts.retained_box_bytes = counts.retained_box_bytes.saturating_add(payload.len());
        let (mut icc, mut mini, mut desynced) = (0usize, 0usize, false);
        scan_header_box(box_type, payload, 0, &mut icc, &mut mini, &mut desynced);
        if desynced {
            counts.desynced = true;
            counts.icc_profile_bytes = counts.icc_profile_bytes.saturating_add(payload.len());
        } else {
            counts.icc_profile_bytes = counts.icc_profile_bytes.saturating_add(icc);
            counts.mini_box_bytes = counts.mini_box_bytes.saturating_add(mini);
        }
    });
    visit_derived_meta_boxes(
        bytes,
        |_, kind| {
            counts.infe_items += 1;
            if kind.is_some() {
                counts.derived_types += 1;
            }
        },
        |_| counts.dimg_boxes += 1,
    );
    counts
}

fn spill_bytes<T>(count: usize, inline: usize) -> usize {
    if count > inline {
        count.saturating_mul(size_of::<T>())
    } else {
        0
    }
}

fn derived_scratch_from_counts(counts: &MetaCounts) -> usize {
    if counts.dimg_boxes == 0 {
        return 0;
    }
    spill_bytes::<u32>(counts.infe_items, INLINE_META_ITEMS)
        .saturating_add(spill_bytes::<DerivedTypeEntry>(
            counts.derived_types,
            INLINE_DERIVED_ITEMS,
        ))
        .saturating_add(spill_bytes::<DimgRefSlice<'_>>(
            counts.dimg_boxes,
            INLINE_DERIVED_ITEMS,
        ))
        .saturating_add(spill_bytes::<ChildCacheEntry>(
            counts.infe_items,
            INLINE_META_ITEMS,
        ))
}

/// Exact upper bound on heap scratch memory allocated by derived-image peak estimation for `bytes`,
/// computed without allocating (`0` for non-derived containers and `<= 16` item / `<= 8` `dimg`
/// grids).
pub(in super::super) fn derived_scratch_bytes(bytes: &[u8]) -> usize {
    derived_scratch_from_counts(&scan_meta_counts(bytes))
}

/// Returns `(derived_scratch_bytes, header_scratch_bytes)` required before opening `bytes`.
/// Raw ICC `colr` boxes (`nclx.cc:427-432`) and compact `mini` boxes (`mini.cc:41-56`) each peak
/// at up to 2x their payload size during `FileLayout::read`.
pub(in super::super) fn pre_open_scratch_bytes(bytes: &[u8]) -> (usize, usize) {
    let counts = scan_meta_counts(bytes);
    let header_scratch = counts
        .icc_profile_bytes
        .saturating_add(counts.mini_box_bytes)
        .min(bytes.len())
        .saturating_mul(2);
    (derived_scratch_from_counts(&counts), header_scratch)
}

fn sort_and_dedup_ids(ids: &mut ScratchList<u32, INLINE_META_ITEMS>) {
    ids.sort_unstable();
    let mut unique = 0usize;
    for read in 0..ids.len() {
        if unique == 0 || ids[read] != ids[unique - 1] {
            ids[unique] = ids[read];
            unique += 1;
        }
    }
    ids.truncate(unique);
}

struct DerivedItemMeta<'a> {
    known_ids: ScratchList<u32, INLINE_META_ITEMS>,
    derived_types: ScratchList<DerivedTypeEntry, INLINE_DERIVED_ITEMS>,
    dimg_refs: ScratchList<DimgRefSlice<'a>, INLINE_DERIVED_ITEMS>,
}

impl<'a> DerivedItemMeta<'a> {
    fn known_index(&self, item_id: u32) -> Option<usize> {
        self.known_ids.binary_search(&item_id).ok()
    }

    fn derived_kind(&self, item_id: u32) -> Option<DerivedKind> {
        let idx = self
            .derived_types
            .binary_search_by_key(&item_id, |e| e.item_id)
            .ok()?;
        Some(self.derived_types[idx].kind)
    }

    fn dimg_slices_for(&self, from_id: u32) -> &[DimgRefSlice<'a>] {
        let start = self.dimg_refs.partition_point(|e| e.from_id < from_id);
        let rest = &self.dimg_refs[start..];
        let count = rest.iter().take_while(|e| e.from_id == from_id).count();
        &rest[..count]
    }
}

fn parse_derived_item_meta<'a>(
    bytes: &'a [u8],
    counts: &MetaCounts,
) -> Option<DerivedItemMeta<'a>> {
    if counts.dimg_boxes == 0 {
        return None;
    }

    let mut known_ids = ScratchList::with_capacity(counts.infe_items);
    let mut derived_types = ScratchList::with_capacity(counts.derived_types);
    let mut dimg_refs = ScratchList::with_capacity(counts.dimg_boxes);

    visit_derived_meta_boxes(
        bytes,
        |item_id, kind| {
            known_ids.push(item_id);
            if let Some(kind) = kind {
                derived_types.push(DerivedTypeEntry { item_id, kind });
            }
        },
        |dimg| dimg_refs.push(dimg),
    );

    if dimg_refs.is_empty() {
        return None;
    }
    sort_and_dedup_ids(&mut known_ids);
    derived_types.sort_unstable_by_key(|e| e.item_id);
    dimg_refs.sort_unstable_by_key(|e| e.from_id);

    Some(DerivedItemMeta {
        known_ids,
        derived_types,
        dimg_refs,
    })
}

#[derive(Clone, Copy)]
struct TileFormatSummary {
    color_space: ColorSpace,
    luma_bpp: u8,
    chroma_bpp: u8,
    has_alpha: bool,
    alpha_bpp: u8,
    embedded_alpha: bool,
}

impl TileFormatSummary {
    fn grid_canvas_bytes(self, width: u32, height: u32) -> usize {
        let canvas_layout = HeifItemLayout {
            coded_dims: (width, height),
            out_dims: (width, height),
            color_space: self.color_space,
            luma_bpp: usize::from(self.luma_bpp),
            chroma_bpp: usize::from(self.chroma_bpp),
        };
        let mut bytes = item_transform_peak(canvas_layout, self.embedded_alpha).coded_bytes;
        if self.has_alpha && !self.embedded_alpha {
            bytes = bytes.saturating_add(libheif_plane_alloc_bytes(
                width,
                height,
                usize::from(self.alpha_bpp.max(1)),
            ));
        }
        bytes
    }
}

#[derive(Clone, Copy)]
struct ChildDecodeSummary {
    decode_peak: usize,
    post_transform_bytes: usize,
    out_dims: (u32, u32),
    max_depth: u8,
    format: TileFormatSummary,
}

#[derive(Clone, Copy, Default)]
enum ChildCacheEntry {
    #[default]
    Unvisited,
    Invalid,
    Valid(ChildDecodeSummary),
}

struct VisitingStack {
    ids: [u32; MAX_DERIVED_DEPTH * 2 + 2],
    len: usize,
}

impl VisitingStack {
    fn from_seeds(seeds: [Option<u32>; 2]) -> Self {
        let mut stack = Self {
            ids: [0; MAX_DERIVED_DEPTH * 2 + 2],
            len: 0,
        };
        for id in seeds.into_iter().flatten() {
            let _ = stack.insert(id);
        }
        stack
    }

    fn insert(&mut self, id: u32) -> bool {
        if self.ids[..self.len].contains(&id) || self.len >= self.ids.len() {
            return false;
        }
        self.ids[self.len] = id;
        self.len += 1;
        true
    }

    fn remove(&mut self, id: u32) {
        if let Some(pos) = self.ids[..self.len].iter().position(|&v| v == id) {
            self.len -= 1;
            self.ids[pos] = self.ids[self.len];
        }
    }
}

fn record_top_peak(top: &mut [usize; MAX_GRID_DECODING_THREADS], peak: usize) {
    if peak <= top[MAX_GRID_DECODING_THREADS - 1] {
        return;
    }
    top[MAX_GRID_DECODING_THREADS - 1] = peak;
    top.sort_unstable_by(|a, b| b.cmp(a));
}

fn ensure_derived_depth(depth: usize) -> ImageResult<()> {
    if depth >= MAX_DERIVED_DEPTH {
        return Err(super::decoding_error(
            "HEIF derived image graph exceeds maximum nesting depth",
        ));
    }
    Ok(())
}

struct DerivedResolver<'a> {
    context: &'a HeifContext<'a>,
    meta: &'a DerivedItemMeta<'a>,
    visiting: VisitingStack,
    distinct_pixels: u64,
    cache: ScratchList<ChildCacheEntry, INLINE_META_ITEMS>,
}

impl<'a> DerivedResolver<'a> {
    fn new(
        context: &'a HeifContext<'a>,
        meta: &'a DerivedItemMeta<'a>,
        seeds: [Option<u32>; 2],
    ) -> Self {
        Self {
            context,
            meta,
            visiting: VisitingStack::from_seeds(seeds),
            distinct_pixels: 0,
            cache: ScratchList::filled(meta.known_ids.len()),
        }
    }

    fn summarize_child(
        &mut self,
        child_id: u32,
        fallback_cs: ColorSpace,
        depth: usize,
    ) -> ImageResult<Option<ChildDecodeSummary>> {
        // Fail closed when a derived chain exceeds `MAX_DERIVED_DEPTH` so truncated subtrees
        // can never be omitted or cached as complete summaries, including on cache reuse.
        ensure_derived_depth(depth)?;
        let Some(cache_idx) = self.meta.known_index(child_id) else {
            return Ok(None);
        };
        match self.cache[cache_idx] {
            ChildCacheEntry::Unvisited => {}
            ChildCacheEntry::Invalid => return Ok(None),
            ChildCacheEntry::Valid(summary) => {
                ensure_derived_depth(depth.saturating_add(usize::from(summary.max_depth)))?;
                return Ok(Some(summary));
            }
        }
        if !self.visiting.insert(child_id) {
            return Ok(None);
        }
        let Ok(handle) = self.context.image_handle(child_id) else {
            self.visiting.remove(child_id);
            self.cache[cache_idx] = ChildCacheEntry::Invalid;
            return Ok(None);
        };
        let cs = handle
            .preferred_decoding_colorspace()
            .unwrap_or(fallback_cs);
        let layout = item_layout_from_handle(&handle, cs);
        let has_alpha = handle.has_alpha_channel();
        let (alpha_handle, alpha) = alpha_item_and_layout(&handle);
        let embedded_alpha = has_alpha && alpha.is_none();
        let primary_peak = item_transform_peak(layout, embedded_alpha);
        let child_pixels =
            layout_coded_pixels(layout).saturating_add(alpha.map_or(0, layout_coded_pixels));
        self.distinct_pixels = self.distinct_pixels.saturating_add(child_pixels);

        let (sub_peak, sub_depth) = self
            .estimate_item(child_id, layout, cs, depth + 1)?
            .map_or((None, 0u8), |(peak, d)| (Some(peak), d));
        let (alpha_sub_peak, alpha_sub_depth) = match (alpha_handle, alpha) {
            (Some(ah), Some(ah_layout)) if self.visiting.insert(ah.item_id()) => {
                let ah_id = ah.item_id();
                let res = self.estimate_item(ah_id, ah_layout, ah_layout.color_space, depth + 1)?;
                self.visiting.remove(ah_id);
                res.map_or((None, 0u8), |(peak, d)| (Some(peak), d))
            }
            _ => (None, 0u8),
        };
        self.visiting.remove(child_id);

        let (alpha_peak, alpha_bpp) =
            alpha_phase_peak(layout, primary_peak, has_alpha, alpha, alpha_sub_peak);
        let post_transform_bytes = if has_alpha {
            let (ow, oh) = layout.out_dims;
            match layout.color_space {
                ColorSpace::Rgb(_) => {
                    rgb_or_interleaved_bytes(ow, oh, 4, layout.sample_bpp().max(alpha_bpp))
                }
                _ => primary_peak
                    .post_transform_bytes
                    .saturating_add(libheif_plane_alloc_bytes(ow, oh, alpha_bpp)),
            }
        } else {
            primary_peak.post_transform_bytes
        };
        let summary = ChildDecodeSummary {
            decode_peak: primary_peak
                .peak_bytes
                .max(alpha_peak)
                .max(sub_peak.unwrap_or(0)),
            post_transform_bytes,
            out_dims: layout.out_dims,
            max_depth: sub_depth.max(alpha_sub_depth),
            format: TileFormatSummary {
                color_space: cs,
                luma_bpp: layout.luma_bpp.min(usize::from(u8::MAX)) as u8,
                chroma_bpp: layout.chroma_bpp.min(usize::from(u8::MAX)) as u8,
                has_alpha,
                alpha_bpp: alpha_bpp.min(usize::from(u8::MAX)) as u8,
                embedded_alpha,
            },
        };
        self.cache[cache_idx] = ChildCacheEntry::Valid(summary);
        Ok(Some(summary))
    }

    fn estimate_item(
        &mut self,
        item_id: u32,
        parent_layout: HeifItemLayout,
        fallback_cs: ColorSpace,
        depth: usize,
    ) -> ImageResult<Option<(usize, u8)>> {
        let ref_slices = self.meta.dimg_slices_for(item_id);
        if ref_slices.is_empty() {
            return Ok(None);
        }
        let mut top_peaks = [0usize; MAX_GRID_DECODING_THREADS];
        let mut valid_count = 0usize;
        let mut first_format = None;
        let mut iovl_sample_bpp = 1u8;
        let mut max_sub_depth = 0u8;

        for ref_slice in ref_slices {
            let id_size = usize::from(ref_slice.id_size);
            for chunk in ref_slice.raw_ids.chunks_exact(id_size) {
                if let Some(child_id) = read_item_id(chunk, 0, id_size) {
                    if let Some(summary) = self.summarize_child(child_id, fallback_cs, depth)? {
                        valid_count += 1;
                        record_top_peak(&mut top_peaks, summary.decode_peak);
                        max_sub_depth = max_sub_depth.max(summary.max_depth.saturating_add(1));
                        let fmt = summary.format;
                        if first_format.is_none() {
                            first_format = Some(fmt);
                        }
                        iovl_sample_bpp = iovl_sample_bpp
                            .max(fmt.luma_bpp)
                            .max(fmt.chroma_bpp)
                            .max(fmt.alpha_bpp);
                    }
                }
            }
        }
        if valid_count == 0 {
            return Ok(None);
        }

        let (gw, gh) = parent_layout.coded_dims;
        let (canvas_bytes, concurrency) = match self.meta.derived_kind(item_id) {
            Some(DerivedKind::Iovl) => {
                let sample_bpp = usize::from(iovl_sample_bpp);
                // `ImageItem_Overlay::decode_overlay_image` keeps the 3-plane RGB canvas live while
                // decoding each child and running `convert_colorspace(..., RGB, 444)` (up to 2 steps).
                for ref_slice in ref_slices {
                    let id_size = usize::from(ref_slice.id_size);
                    for chunk in ref_slice.raw_ids.chunks_exact(id_size) {
                        if let Some(summary) = read_item_id(chunk, 0, id_size)
                            .and_then(|id| self.meta.known_index(id))
                            .and_then(|idx| match self.cache[idx] {
                                ChildCacheEntry::Valid(s) => Some(s),
                                _ => None,
                            })
                        {
                            let child_channels = if summary.format.has_alpha { 4 } else { 3 };
                            let conv_target = rgb_or_interleaved_bytes(
                                summary.out_dims.0,
                                summary.out_dims.1,
                                child_channels,
                                sample_bpp,
                            );
                            // `overlay.cc:397` retains the decoded child (`post_transform_bytes`)
                            // across `convert_colorspace(..., RGB, 444)` while a 2-step pipeline
                            // (e.g. mono/420 -> YCbCr420/444/interleaved -> RGB 444) holds both the
                            // intermediate and output buffers simultaneously (`colorconversion.cc`).
                            let conv_peak = summary
                                .post_transform_bytes
                                .saturating_add(conv_target.saturating_mul(2));
                            record_top_peak(&mut top_peaks, conv_peak);
                        }
                    }
                }
                (rgb_or_interleaved_bytes(gw, gh, 3, sample_bpp), 1usize)
            }
            Some(DerivedKind::Iden) => (0usize, 1usize),
            Some(DerivedKind::Grid) | None => {
                // `ImageItem_Grid::decode_full_grid_image` keeps the full grid canvas `inout_image`
                // allocated alongside up to `MAX_GRID_DECODING_THREADS` parallel tile decodes.
                let canvas = first_format.map_or(0, |f| f.grid_canvas_bytes(gw, gh));
                (canvas, valid_count.min(MAX_GRID_DECODING_THREADS))
            }
        };
        let concurrent_children = top_peaks[..concurrency]
            .iter()
            .copied()
            .fold(0usize, usize::saturating_add);
        Ok(Some((
            canvas_bytes.saturating_add(concurrent_children),
            max_sub_depth,
        )))
    }
}

/// Estimates peak live memory during `decode_into_pool` from an `ImageHandle` and container
/// bytes (accounting for derived `grid`/`iovl`/`iden` tile geometry when present).
pub(super) fn estimate_peak_decode_bytes(
    context: &HeifContext<'_>,
    image_handle: &ImageHandle,
    bytes: &[u8],
    color_space: ColorSpace,
    color_type: ColorType,
    coded_item_bytes: usize,
) -> ImageResult<HeifPeakEstimate> {
    let has_alpha = image_handle.has_alpha_channel();
    let (alpha_handle, alpha) = alpha_item_and_layout(image_handle);
    let layout = HeifPeakLayout {
        primary: item_layout_from_handle(image_handle, color_space),
        color_type,
        has_alpha,
        alpha,
        coded_item_bytes,
    };

    let counts = scan_meta_counts(bytes);
    if counts.desynced {
        return Err(super::decoding_error(
            "HEIF container contains malformed sample entry",
        ));
    }
    // `HeifContext` retains parsed top-level `meta`/`mini`/`moov` box trees (including
    // `Box_colr`, `Box_mini`, `Box_av1C::m_config_OBUs`, and `Box_other::m_data`) until drop.
    let retained_header_bytes = counts.retained_box_bytes.min(bytes.len());
    let primary_id = image_handle.item_id();
    let alpha_id = alpha_handle.as_ref().map(ImageHandle::item_id);
    if let Some(meta) = parse_derived_item_meta(bytes, &counts) {
        if !meta.dimg_slices_for(primary_id).is_empty()
            || alpha_id.is_some_and(|id| !meta.dimg_slices_for(id).is_empty())
        {
            let mut resolver = DerivedResolver::new(context, &meta, [Some(primary_id), alpha_id]);
            let primary_derived = resolver
                .estimate_item(primary_id, layout.primary, color_space, 0)?
                .map(|(peak, _)| peak);
            let alpha_derived = match alpha_handle.zip(alpha) {
                Some((ah, ah_layout)) => resolver
                    .estimate_item(ah.item_id(), ah_layout, ah_layout.color_space, 0)?
                    .map(|(peak, _)| peak),
                None => None,
            };
            if primary_derived.is_some() || alpha_derived.is_some() {
                return Ok(build_peak_estimate(
                    layout,
                    primary_derived,
                    alpha_derived,
                    Some(resolver.distinct_pixels),
                    retained_header_bytes,
                ));
            }
        }
    }

    Ok(build_peak_estimate(
        layout,
        None,
        None,
        None,
        retained_header_bytes,
    ))
}
