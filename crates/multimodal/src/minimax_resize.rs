//! MiniMax-M3 image source-size policy, shared by router and Rust worker fetching.
use std::sync::Arc;

use image::{
    error::{ParameterError, ParameterErrorKind},
    DynamicImage, ImageError,
};

use crate::{
    buffer_pool,
    tracker::{MAX_VIDEO_LONG_SIDE, MIN_VIDEO_LONG_SIDE, VIDEO_LONG_SIDE_FACTOR},
    types::{ImageDetail, ImageFrame, ImageSize, VideoClip},
    vision::transforms::{resize_bicubic_torch_aa, round_half_to_even},
    MediaConnectorError,
};

/// Short-side floor of the nearest-grid size, applied only when the source
/// does not exceed the long-side cap.
pub const MIN_SHORT_SIDE: u32 = 112;
/// Floor of the aligned size: of the short side, and squared of the area.
const ALIGNED_FLOOR: u32 = 168;
/// Hard limit on aligned image pixels, checked before decoding.
pub const IMAGE_MAX_TOTAL_PIXELS: u64 = 12_845_056;
/// Hard limit on temporal-merged video pixels per request from MiniMax's
/// multimodal API specification (MiniMax-M3 / M3.1-Flash):
/// `scaled_width * scaled_height * ceil(frames / 2) <= 301,056,000`
/// (`temporal_patch_size = 2` merges frame pairs, matching 384,000 vision
/// tokens at `28 x 28` pixels per token).
pub const VIDEO_MAX_TOTAL_PIXELS: u64 = 301_056_000;
/// Default image long-side cap.
pub const IMAGE_DEFAULT_LONG_SIDE: u32 = 2016;
/// Default long-side cap of a video frame's aligned size.
pub(crate) const VIDEO_DEFAULT_LONG_SIDE: u32 = 672;
/// Internal processor marker for images whose source geometry was already planned.
pub const RESIZED_KEY: &str = "minimax_media_resized";
/// Internal selector for the SGLang MiniMax M3.1 day-0 resize contract. On a
/// video preprocessor config it also decides whether a clip's prompt carries
/// time stamps: the family's registry entry stamps a clip only under it.
pub const SGLANG_RESIZE_KEY: &str = "minimax_sglang_resize";
/// Long-side caps the model's processor gives the `detail` word of a request
/// (`low`, `auto`/`default`, `high`), for an image.
const IMAGE_DETAIL_LONG_SIDE: [u32; 3] = [672, IMAGE_DEFAULT_LONG_SIDE, 3584];
/// The same three caps for the frames of a clip (`low`, `default`/`auto`, `high`).
const VIDEO_DETAIL_LONG_SIDE: [u32; 3] = [504, VIDEO_DEFAULT_LONG_SIDE, 1288];

/// Map a per-image [`ImageDetail`] tier to MiniMax-M3's long-side pixel cap:
/// `672` (`Low`), `2016` (`Auto`), or `3584` (`High`).
pub const fn image_detail_long_side(detail: ImageDetail) -> u32 {
    match detail {
        ImageDetail::Low => IMAGE_DETAIL_LONG_SIDE[0],
        ImageDetail::Auto => IMAGE_DETAIL_LONG_SIDE[1],
        ImageDetail::High => IMAGE_DETAIL_LONG_SIDE[2],
    }
}

/// Map a per-video [`ImageDetail`] tier to MiniMax-M3's per-frame long-side
/// pixel cap: `504` (`Low`), `672` (`Auto`), or `1288` (`High`).
pub const fn video_detail_long_side(detail: ImageDetail) -> u32 {
    match detail {
        ImageDetail::Low => VIDEO_DETAIL_LONG_SIDE[0],
        ImageDetail::Auto => VIDEO_DETAIL_LONG_SIDE[1],
        ImageDetail::High => VIDEO_DETAIL_LONG_SIDE[2],
    }
}

/// Return an explicit per-frame long-side override for non-default video detail
/// tiers (`Some(504)` for `Low`, `Some(1288)` for `High`), leaving `Auto` as
/// `None` so the processor applies its default video cap.
pub(crate) const fn video_detail_long_side_override(detail: ImageDetail) -> Option<u32> {
    match detail {
        ImageDetail::Low => Some(VIDEO_DETAIL_LONG_SIDE[0]),
        ImageDetail::Auto => None,
        ImageDetail::High => Some(VIDEO_DETAIL_LONG_SIDE[2]),
    }
}

/// The long-side caps a request's own size words give its parts that name
/// none: of an image, then of a clip's frames. `detail` picks a tier of each
/// modality (`auto` or `default` where absent or empty); a stated `cap` goes
/// ahead of it, but a cap equal to a modality's default counts as unstated
/// there, as the model's processor reads it, so one word can bind images and
/// not clips.
///
/// `None` leaves the parts of a modality sized as without the words: for the
/// default itself; for a `detail` the processor refuses (both modalities);
/// and for a cap outside the bounds held here: an image cap under one patch
/// cell or over the largest tier, the one the pixel budget is cut for (a
/// part's own cap is held to neither: it is refused at zero alone), a clip
/// cap outside the range of a part's own once cut to the patch grid as the
/// processor cuts it.
pub fn request_long_sides(detail: Option<&str>, cap: Option<u32>) -> (Option<u32>, Option<u32>) {
    let tier = match detail {
        None | Some("" | "auto" | "default") => 1,
        Some("low") => 0,
        Some("high") => 2,
        Some(_) => return (None, None),
    };
    let stated = |tiers: [u32; 3]| cap.filter(|cap| *cap != tiers[1]).unwrap_or(tiers[tier]);
    let image = stated(IMAGE_DETAIL_LONG_SIDE);
    let video = stated(VIDEO_DETAIL_LONG_SIDE);
    let video = video - video % VIDEO_LONG_SIDE_FACTOR;
    (
        (image != IMAGE_DEFAULT_LONG_SIDE
            && (VIDEO_LONG_SIDE_FACTOR..=IMAGE_DETAIL_LONG_SIDE[2]).contains(&image))
        .then_some(image),
        (video != VIDEO_DEFAULT_LONG_SIDE
            && (MIN_VIDEO_LONG_SIDE..=MAX_VIDEO_LONG_SIDE).contains(&video))
        .then_some(video),
    )
}

#[cfg(test)]
#[path = "minimax_resize_tests.rs"]
mod tests;

/// The model processor's aligned size for a source within its 200:1 aspect
/// limit, where that size fits the pixel budget and the same limit. Else
/// branch on original dimensions, then use the nearest patch-grid alignment
/// (ties to even, like Python round), never rounding the input cap.
pub(crate) fn dimensions(
    width: u32,
    height: u32,
    cap: u32,
) -> Result<(u32, u32), MediaConnectorError> {
    if cap == 0 {
        return Err(MediaConnectorError::InvalidImageLongSideCap { value: cap });
    }
    if width == 0 || height == 0 {
        return Err(MediaConnectorError::Image(ImageError::Parameter(
            ParameterError::from_kind(ParameterErrorKind::DimensionMismatch),
        )));
    }
    let (w, h) = aligned(width, height, cap);
    let within = |long: u32, short: u32| f64::from(long) / f64::from(short) <= 200.0;
    if u64::from(w) * u64::from(h) <= IMAGE_MAX_TOTAL_PIXELS
        && within(width.max(height), width.min(height))
        && within(w.max(h), w.min(h))
    {
        return Ok((w, h));
    }
    // The model processor sizes no source over 200:1, and a size over the
    // budget or over 200:1 would be refused. The nearest-grid size, which can
    // round a side down and does not scale an enlarged source back under the
    // cap, serves what it served before.
    let long = width.max(height);
    let short = width.min(height);
    let (numerator, denominator) = if long > cap {
        (cap, long)
    } else if short < MIN_SHORT_SIDE {
        (MIN_SHORT_SIDE, short)
    } else {
        (1, 1)
    };
    // A float scale can move an exact half-grid tie above or below the tie.
    // u32 * u32 fits u64, including the largest positive source and cap.
    let align = |side: u32| {
        let n = u64::from(side) * u64::from(numerator);
        let d = u64::from(denominator) * 28;
        let q = n / d;
        let r = n % d;
        let rounded = q + u64::from(r * 2 > d || (r * 2 == d && q % 2 == 1));
        rounded.max(1) * 28
    };
    let w = align(width);
    let h = align(height);
    if w > u64::from(u32::MAX) || h > u64::from(u32::MAX) {
        return Err(MediaConnectorError::PixelBudgetExceeded {
            modality: "image",
            pixels: w.saturating_mul(h),
            limit: IMAGE_MAX_TOTAL_PIXELS,
        });
    }
    Ok((w as u32, h as u32))
}

/// The model processor's aligned size. A source under the area floor, then one
/// under the short-side floor, is enlarged in proportion, each side rounded
/// up; both sides are rounded up to the patch grid; and where one is over the
/// cap, both are scaled back by `cap / long`, cut to whole pixels and rounded
/// up to the grid again. The cap is first rounded down to the grid, so no
/// side ends above it but for the one cell a side keeps.
pub(crate) fn aligned(width: u32, height: u32, cap: u32) -> (u32, u32) {
    // The floors are the processor's float arithmetic, operation for
    // operation: 153 * (168.0 / 153) lands above 168 and rounds up to 169.
    // The sides stay whole numbers below 2^40, which f64 holds exactly.
    let floor = f64::from(ALIGNED_FLOOR);
    let enlarged = |(w, h): (f64, f64), scale: f64| ((w * scale).ceil(), (h * scale).ceil());
    let mut sides = (f64::from(width), f64::from(height));
    if sides.0 * sides.1 < floor * floor {
        sides = enlarged(sides, (floor * floor / (sides.0 * sides.1)).sqrt());
    }
    let short = sides.0.min(sides.1);
    if short < floor {
        sides = enlarged(sides, floor / short);
    }
    let w = (sides.0 as u64).next_multiple_of(28);
    let h = (sides.1 as u64).next_multiple_of(28);
    let (long, cap) = (w.max(h), u64::from(cap - cap % 28));
    let fit = |side: u64| {
        let side = if long > cap {
            // The product of the largest enlarged side and cap passes 64 bits.
            (u128::from(side) * u128::from(cap) / u128::from(long)) as u64
        } else {
            side
        };
        // A cap under one cell, or a ratio the cap cannot hold, scales a side
        // to nothing: it keeps one cell. No side is above the u32 cap.
        side.next_multiple_of(28).max(28) as u32
    };
    (fit(w), fit(h))
}

/// The aligned size of a clip's frames under the caller's cap, or under the
/// default cap where the caller names none.
pub(crate) fn clip_dimensions(width: u32, height: u32, cap: Option<u32>) -> (u32, u32) {
    aligned(width, height, cap.unwrap_or(VIDEO_DEFAULT_LONG_SIDE))
}

/// Match SGLang day-0 nearest-grid alignment with a bounded short-side floor.
pub(crate) fn sglang_dimensions(
    width: u32,
    height: u32,
    cap: u32,
) -> Result<(u32, u32), MediaConnectorError> {
    if !(112..=3584).contains(&cap) || !cap.is_multiple_of(28) {
        return Err(MediaConnectorError::InvalidSglangLongSideCap { value: cap });
    }
    if width == 0
        || height == 0
        || f64::from(width.max(height)) / f64::from(width.min(height)) > 200.0
    {
        return Err(MediaConnectorError::Image(ImageError::Parameter(
            ParameterError::from_kind(ParameterErrorKind::DimensionMismatch),
        )));
    }
    let long = f64::from(width.max(height));
    let short = f64::from(width.min(height));
    let ratio = if long > f64::from(cap) {
        f64::from(cap) / long
    } else if short < 112.0 {
        (112.0 / short).min(f64::from(cap) / long)
    } else {
        1.0
    };
    let align = |side| (round_half_to_even(f64::from(side) * ratio / 28.0) as u32).max(1) * 28;
    Ok((align(width), align(height)))
}

/// Reject a MiniMax video clip whose temporal-merged pixel volume exceeds
/// [`VIDEO_MAX_TOTAL_PIXELS`]:
/// `scaled_width * scaled_height * ceil(frame_count / 2) <= 301,056,000`.
pub(crate) fn check_video_pixel_budget(
    width: u32,
    height: u32,
    frame_count: usize,
) -> Result<(), MediaConnectorError> {
    let temporal_groups = (frame_count as u64).div_ceil(2);
    let pixels = u64::from(width)
        .saturating_mul(u64::from(height))
        .saturating_mul(temporal_groups);
    budget(pixels, VIDEO_MAX_TOTAL_PIXELS, "video")
}

/// Reject oversized output before allocating pixels.
fn budget(pixels: u64, limit: u64, modality: &'static str) -> Result<(), MediaConnectorError> {
    if pixels > limit {
        return Err(MediaConnectorError::PixelBudgetExceeded {
            modality,
            pixels,
            limit,
        });
    }
    Ok(())
}

/// Resize directly to the planned patch grid with the M3 uint8 bicubic kernel.
pub(crate) fn resize_image(image: DynamicImage, width: u32, height: u32) -> DynamicImage {
    if (image.width(), image.height()) == (width, height) {
        return image;
    }
    let resized = if image.color().has_alpha() {
        // Resize straight RGB and alpha independently: the model consumes RGB,
        // while the shared frame must still honor KeepAlpha for other readers.
        let rgba = image.to_rgba8();
        let alpha = image::RgbImage::from_fn(image.width(), image.height(), |x, y| {
            image::Rgb([rgba.get_pixel(x, y)[3]; 3])
        });
        let rgb = resize_bicubic_torch_aa(&image, width, height).into_rgb8();
        let alpha =
            resize_bicubic_torch_aa(&DynamicImage::ImageRgb8(alpha), width, height).into_rgb8();
        DynamicImage::ImageRgba8(image::RgbaImage::from_fn(width, height, |x, y| {
            let p = rgb.get_pixel(x, y);
            image::Rgba([p[0], p[1], p[2], alpha.get_pixel(x, y)[0]])
        }))
    } else {
        resize_bicubic_torch_aa(&image, width, height)
    };
    // The frame holds the resized image from here on, so nothing later would
    // return the decoder's buffer to the pool.
    buffer_pool::recycle_image(image);
    resized
}

/// Include effective geometry in the pixel-cache identity.
fn resized_hash(hash: &str, width: u32, height: u32, sglang: bool) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"minimax-m3-source-resize-v1");
    if sglang {
        hasher.update(b"sglang-pillow-day0");
    }
    hasher.update(hash.as_bytes());
    hasher.update(&width.to_le_bytes());
    hasher.update(&height.to_le_bytes());
    hasher.finalize().to_hex().to_string()
}

/// Include the size the processor gives a clip's frames in its identity, as
/// [`image`] does for an image: a cache keyed off the identity then never
/// answers for the same clip sized by another rule. Output pixel-budget
/// admission is deferred to [`MiniMaxM3VisionProcessor`], which knows explicit
/// `max_pixels` / `min_pixels` processor overrides.
pub(crate) fn clip(clip: &mut VideoClip, cap: Option<u32>) {
    let frame = clip
        .frames
        .first()
        .map(|frame| (frame.width(), frame.height()))
        .or_else(|| {
            let frame = clip.rgb_video.as_ref()?.frames.first()?;
            Some((frame.width, frame.height))
        });
    if let Some((width, height)) = frame.filter(|&(width, height)| width > 0 && height > 0) {
        let (width, height) = clip_dimensions(width, height, cap);
        clip.hash = resized_hash(&clip.hash, width, height, false);
    }
}

/// Plan from the original header while retaining lazy decode and transparency.
pub(crate) fn image(
    frame: Arc<ImageFrame>,
    cap: u32,
) -> Result<Arc<ImageFrame>, MediaConnectorError> {
    image_for_runtime(frame, cap, false)
}

/// Plan the engine's source geometry while retaining lazy image decoding.
pub(crate) fn image_for_runtime(
    frame: Arc<ImageFrame>,
    cap: u32,
    sglang: bool,
) -> Result<Arc<ImageFrame>, MediaConnectorError> {
    let size = frame.size();
    let (w, h) = if sglang {
        sglang_dimensions(size.width, size.height, cap)?
    } else {
        dimensions(size.width, size.height, cap)?
    };
    budget(u64::from(w) * u64::from(h), IMAGE_MAX_TOTAL_PIXELS, "image")?;
    Ok(Arc::new(
        ImageFrame::encoded(
            frame.raw_bytes.clone(),
            frame.detail,
            frame.source.clone(),
            resized_hash(&frame.hash, w, h, sglang),
            ImageSize::new(w, h),
            None,
        )
        .with_transparency(frame.transparency())
        .with_header_orientation(frame.header_orientation)
        .with_minimax_resize()
        .with_minimax_sglang_resize(sglang),
    ))
}
