use std::sync::Arc;
#[cfg(feature = "heif")]
use std::sync::Mutex;

use bytes::Bytes;

use super::super::*;
use crate::error::{MediaErrorCode, MediaFault};

const SAMPLE_HEIC: &[u8] = include_bytes!("../../../tests/fixtures/images/heif/heic_red_8x8.heic");

fn sample_heif() -> Vec<u8> {
    let mut bytes = SAMPLE_HEIC.to_vec();
    bytes[8..12].copy_from_slice(b"mif1");
    bytes[16..20].copy_from_slice(b"heic");
    bytes
}

const SAMPLE_AVIF: &[u8] = include_bytes!("../../../tests/fixtures/images/heif/avif_blue_8x8.avif");
#[cfg(feature = "heif")]
mod support {
    use super::*;

    pub const SAMPLE_MIF3_COMPACT: &[u8] =
        include_bytes!("../../../tests/fixtures/images/heif/avif_mif3_compact_8x8.avif");
    pub const SAMPLE_HEIC_10BIT: &[u8] =
        include_bytes!("../../../tests/fixtures/images/heif/heic_10bit_8x8.heic");
    pub const SAMPLE_AVIF_10BIT: &[u8] =
        include_bytes!("../../../tests/fixtures/images/heif/avif_10bit_8x8.avif");
    pub const SAMPLE_AVIF_MONOCHROME: &[u8] =
        include_bytes!("../../../tests/fixtures/images/heif/avif_mono_8x8.avif");
    pub const SAMPLE_HEIC_MONOCHROME: &[u8] =
        include_bytes!("../../../tests/fixtures/images/heif/heic_mono_8x8.heic");
    pub const SAMPLE_AVIF_1024X1026_RGBA: &[u8] =
        include_bytes!("../../../tests/fixtures/images/heif/avif_alpha_1024x1026.avif");
    pub const SAMPLE_AVIF_GRID_64X64_512X512_TILE: &[u8] =
        include_bytes!("../../../tests/fixtures/images/heif/avif_grid_64x64_512x512_tile.avif");
    pub const COLOR_64X64_420_OBUS: &[u8] = &[
        0x12, 0x00, 0x0A, 0x0A, 0x00, 0x00, 0x00, 0x02, 0xAF, 0xFF, 0x9B, 0x5F, 0x30, 0x08, 0x32,
        0x0D, 0x10, 0x00, 0xF8, 0x00, 0x00, 0x02, 0xC0, 0x00, 0x00, 0x0A, 0x01, 0xB7, 0x80,
    ];
    pub const MONO_512X512_OBUS: &[u8] = &[
        0x12, 0x00, 0x0A, 0x0A, 0x00, 0x00, 0x00, 0x0C, 0x47, 0xFF, 0xFE, 0xED, 0x7C, 0xD1, 0x32,
        0x12, 0x10, 0x00, 0x9E, 0x00, 0x00, 0x02, 0xC0, 0x08, 0x12, 0x71, 0x5C, 0x5D, 0x04, 0xFB,
        0x27, 0xDF, 0x55, 0xD8,
    ];

    pub fn available_codecs() -> (bool, bool) {
        use libheif_rs::{CompressionFormat, LibHeif};
        let lib = LibHeif::new();
        let has = |fmt| !lib.decoder_descriptors(1, Some(fmt)).is_empty();
        let (has_hevc, has_av1) = (has(CompressionFormat::Hevc), has(CompressionFormat::Av1));
        if std::env::var_os("SMG_REQUIRE_HEIF_CODECS").is_some_and(|v| !v.is_empty()) {
            assert!(
                has_hevc && has_av1,
                "missing HEVC ({has_hevc}) or AV1 ({has_av1}) decoder"
            );
        }
        (has_hevc, has_av1)
    }

    pub fn assert_limit_kind(
        err: &image::ImageError,
        expected: image::error::LimitErrorKind,
        context: &str,
    ) {
        assert!(
            matches!(err, image::ImageError::Limits(limit) if limit.kind() == expected),
            "{context}: got {err:?}"
        );
    }

    pub fn assert_too_large_memory_limit(err: image::ImageError, context: &str) {
        assert_limit_kind(
            &err,
            image::error::LimitErrorKind::InsufficientMemory,
            context,
        );
        let mapped = MediaConnectorError::Image(err);
        assert_eq!(
            (mapped.fault(), mapped.code()),
            (MediaFault::Client, MediaErrorCode::TooLarge),
            "{context}"
        );
    }

    #[derive(Clone, Default)]
    pub struct ChargeLog(Arc<Mutex<Vec<usize>>>);

    impl ChargeLog {
        pub fn reserve(&self, cap: Option<usize>) -> impl Fn(usize) -> Result<(), String> {
            let entries = Arc::clone(&self.0);
            move |additional| {
                let mut log = entries.lock().unwrap();
                let total = log.iter().sum::<usize>().saturating_add(additional);
                log.push(additional);
                cap.is_none_or(|max| total <= max)
                    .then_some(())
                    .ok_or_else(|| "request budget exhausted".to_string())
            }
        }

        pub fn charges(&self) -> Vec<usize> {
            self.0.lock().unwrap().clone()
        }

        pub fn total(&self) -> usize {
            self.0.lock().unwrap().iter().sum()
        }
    }

    pub fn assert_budget_exhausted(err: MediaConnectorError, context: &str) {
        assert!(
            matches!(err, MediaConnectorError::InputBudgetExhausted(_)),
            "{context}: {err:?}"
        );
    }

    pub fn read_keep_alpha(
        bytes: &[u8],
        reserve: &ByteReservation<'_>,
        retained: Option<(usize, usize)>,
    ) -> Result<(ImageSize, image::metadata::Orientation), MediaConnectorError> {
        read_image_header_with_source(
            bytes,
            None,
            TransparencyPolicy::KeepAlpha,
            Some(reserve),
            retained,
        )
    }

    pub fn record_header_reservation(
        bytes: &[u8],
        max_long_side_pixel: Option<u32>,
        transparency: TransparencyPolicy,
        context: &str,
    ) -> usize {
        let log = ChargeLog::default();
        let reserve = log.reserve(None);
        read_image_header(bytes, max_long_side_pixel, transparency, Some(&reserve))
            .unwrap_or_else(|e| panic!("{context}: {e}"));
        log.total()
    }

    pub fn decode_8x8_or_missing_codec(
        bytes: impl Into<Bytes>,
        has_codec: bool,
        label: &str,
    ) -> Option<image::DynamicImage> {
        let frame = decode_inline(bytes).unwrap_or_else(|e| panic!("{label}: {e}"));
        assert_eq!(frame.size(), ImageSize::new(8, 8), "{label} frame size");
        if has_codec {
            let img = frame
                .image()
                .unwrap_or_else(|e| panic!("{label} pixel decode: {e}"));
            assert_eq!((img.width(), img.height()), (8, 8), "{label} dims");
            Some(img.clone())
        } else {
            assert_client_image_error(frame.image().expect_err("missing codec"), label);
            None
        }
    }

    pub fn item_layout(
        coded_dims: (u32, u32),
        out_dims: (u32, u32),
        color_space: libheif_rs::ColorSpace,
        bpp: usize,
    ) -> heif::HeifItemLayout {
        heif::HeifItemLayout {
            coded_dims,
            out_dims,
            color_space,
            luma_bpp: bpp,
            chroma_bpp: bpp,
        }
    }

    pub fn peak_layout(
        primary: heif::HeifItemLayout,
        color_type: image::ColorType,
        alpha: Option<heif::HeifItemLayout>,
    ) -> heif::HeifPeakLayout {
        heif::HeifPeakLayout {
            primary,
            color_type,
            has_alpha: alpha.is_some(),
            alpha,
            coded_item_bytes: 0,
        }
    }

    pub fn isobmff_box(tag: [u8; 4], payload: &[u8]) -> Vec<u8> {
        let len = u32::try_from(payload.len() + 8).expect("ISOBMFF box fits u32");
        [&len.to_be_bytes(), &tag, payload].concat()
    }

    pub fn full_box(tag: [u8; 4], version: u8, flags: [u8; 3], payload: &[u8]) -> Vec<u8> {
        isobmff_box(tag, &[&[version], flags.as_slice(), payload].concat())
    }

    pub fn full_box0(tag: [u8; 4], payload: &[u8]) -> Vec<u8> {
        full_box(tag, 0, [0; 3], payload)
    }

    pub fn decode_capped(
        bytes: &[u8],
        max_alloc: usize,
    ) -> image::ImageResult<image::DynamicImage> {
        let mut limits = image::Limits::default();
        limits.max_alloc = Some(max_alloc as u64);
        heif::decode_into_pool_with_limits(bytes, limits)
    }

    pub fn infe_box(id: u16, flags: [u8; 3], kind: [u8; 4]) -> Vec<u8> {
        full_box(
            *b"infe",
            2,
            flags,
            &[id.to_be_bytes().as_slice(), &[0, 0], &kind, &[0]].concat(),
        )
    }

    pub fn iref_entry(tag: [u8; 4], from_id: u16, to_ids: &[u16]) -> Vec<u8> {
        let mut p = [from_id.to_be_bytes(), (to_ids.len() as u16).to_be_bytes()].concat();
        for id in to_ids {
            p.extend_from_slice(&id.to_be_bytes());
        }
        isobmff_box(tag, &p)
    }

    pub fn ispe_box(w: u32, h: u32) -> Vec<u8> {
        full_box0(*b"ispe", &[w.to_be_bytes(), h.to_be_bytes()].concat())
    }

    pub fn iloc_entry(id: u16, method: u8, offset: u32, len: u32) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[..2].copy_from_slice(&id.to_be_bytes());
        out[3] = method;
        out[6..8].copy_from_slice(&1u16.to_be_bytes());
        out[8..12].copy_from_slice(&offset.to_be_bytes());
        out[12..16].copy_from_slice(&len.to_be_bytes());
        out
    }

    pub fn box_tag(buf: &[u8], tag: [u8; 4]) -> usize {
        buf.windows(4)
            .position(|w| w == tag)
            .unwrap_or_else(|| panic!("missing tag {tag:?}"))
    }

    pub fn add_be_u32(buf: &mut [u8], offset: usize, inc: u32) {
        let val = u32::from_be_bytes(buf[offset..offset + 4].try_into().unwrap()) + inc;
        buf[offset..offset + 4].copy_from_slice(&val.to_be_bytes());
    }

    pub fn patch_all_ispe_dimensions(bytes: &mut [u8], width: u32, height: u32) {
        let ispe_header = [0, 0, 0, 0x14, b'i', b's', b'p', b'e', 0, 0, 0, 0];
        let (mut idx, mut patched) = (0usize, 0usize);
        while idx + 20 <= bytes.len() {
            if bytes[idx..idx + 12] == ispe_header {
                bytes[idx + 12..idx + 16].copy_from_slice(&width.to_be_bytes());
                bytes[idx + 16..idx + 20].copy_from_slice(&height.to_be_bytes());
                patched += 1;
                idx += 20;
            } else {
                idx += 1;
            }
        }
        assert!(patched > 0, "expected at least one ispe box");
    }

    /// Appends a spec-valid 64 KiB AV1 `OBU_PADDING` OBU to `SAMPLE_AVIF`'s coded item.
    pub fn build_padded_avif() -> Vec<u8> {
        const PADDING_LEN: usize = 65_536;
        const ADDED: u32 = 65_540;
        let mut out = Vec::with_capacity(SAMPLE_AVIF.len() + 4 + PADDING_LEN);
        out.extend_from_slice(SAMPLE_AVIF);
        out.extend_from_slice(&[0x7A, 0x80, 0x80, 0x04]);
        out.resize(out.len() + PADDING_LEN, 0);
        // AV1 §5.7 requires a nonzero trailing bit byte in `OBU_PADDING` payloads.
        *out.last_mut().expect("nonempty OBU_PADDING payload") = 0x80;
        out[131..135].copy_from_slice(&(28u32 + ADDED).to_be_bytes());
        out[281..285].copy_from_slice(&(36u32 + ADDED).to_be_bytes());
        out
    }
}

#[cfg(feature = "heif")]
use support::*;

fn assert_client_image_error(err: MediaConnectorError, context: &str) {
    assert!(
        matches!(err, MediaConnectorError::Image(_)),
        "{context}: {err:?}"
    );
    assert_eq!(
        (err.fault(), err.code()),
        (MediaFault::Client, MediaErrorCode::InvalidRequest),
        "{context}"
    );
}

fn decode_inline(bytes: impl Into<Bytes>) -> Result<Arc<ImageFrame>, MediaConnectorError> {
    MediaConnector::decode_image(
        bytes.into(),
        ImageDetail::Auto,
        None,
        TransparencyPolicy::KeepAlpha,
        ImageSource::InlineBytes,
    )
}

#[test]
fn zero_dimension_images_are_rejected_with_decoding_error() {
    for (width, height, format) in [
        (0, 8, None),
        (8, 0, Some(image::ImageFormat::Png)),
        (0, 0, None),
    ] {
        let err = reject_zero_dimensions(width, height, format)
            .expect_err("zero dimensions must be rejected");
        assert!(
            matches!(
                err,
                MediaConnectorError::Image(image::ImageError::Decoding(_))
            ),
            "expected ImageError::Decoding, got {err:?}"
        );
        assert_client_image_error(err, "zero dimension");
    }
    assert!(reject_zero_dimensions(8, 8, None).is_ok());
}

#[cfg(feature = "heif")]
#[test]
fn heif_container_detection_matches_supported_ftyp_brands_only() {
    for brand in [
        b"mif1", b"mif2", b"mif3", b"msf1", b"jpgs", b"j2ki", b"heic", b"heix", b"hevc", b"hevx",
        b"avif", b"avis",
    ] {
        let mut h = [0u8; 16];
        h[4..8].copy_from_slice(b"ftyp");
        h[8..12].copy_from_slice(brand);
        assert!(heif::is_heif_container(&h), "brand {brand:?}");
    }
    assert!(heif::is_heif_container(
        b"\x00\x00\x00\x18ftypisom\x00\x00\x00\x00isomavif"
    ));
    for non_heif in [
        b"\x00\x00\x00\x14ftypisom\x00\x00\x00\x00isomavif".as_slice(),
        &[0u8; 12],
        b"\x00\x00\x00\x14ftypisom\x00\x00\x00\x00iso2",
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR",
    ] {
        assert!(!heif::is_heif_container(non_heif));
    }
}

#[cfg(feature = "heif")]
#[test]
fn heif_feature_decodes_heic_heif_avif_and_ten_bit_samples() {
    use libheif_rs::HeifContext;

    let (has_hevc, has_av1) = available_codecs();
    let heif = sample_heif();
    for (label, bytes, has_codec, expected_bits, expected_rgb) in [
        ("heic", SAMPLE_HEIC, has_hevc, 8u8, [0xE0, 0x20, 0x20]),
        ("heif", heif.as_slice(), has_hevc, 8, [0xE0, 0x20, 0x20]),
        ("avif", SAMPLE_AVIF, has_av1, 8, [0x20, 0x80, 0xE0]),
        (
            "heic-10bit",
            SAMPLE_HEIC_10BIT,
            has_hevc,
            10,
            [0xFF, 0xFF, 0x20],
        ),
        (
            "avif-10bit",
            SAMPLE_AVIF_10BIT,
            has_av1,
            10,
            [0x20, 0xFF, 0xFF],
        ),
    ] {
        assert_eq!(
            encoded_image_size(bytes, None).unwrap().0,
            ImageSize::new(8, 8),
            "{label}"
        );
        let ctx = HeifContext::read_from_bytes(bytes).expect("context");
        assert_eq!(
            ctx.primary_image_handle().unwrap().luma_bits_per_pixel(),
            expected_bits,
            "{label}"
        );
        if let Some(img) = decode_8x8_or_missing_codec(bytes.to_vec(), has_codec, label) {
            let px = img.as_rgb8().expect("Rgb8").get_pixel(4, 4).0;
            for (ch, (&actual, &exp)) in px.iter().zip(&expected_rgb).enumerate() {
                if expected_bits > 8 && exp >= 0xF0 {
                    assert!(actual >= 240, "{label} ch {ch} crushed: {px:?}");
                } else {
                    assert!(
                        actual.abs_diff(exp) <= 30,
                        "{label} ch {ch}: {px:?} vs {expected_rgb:?}"
                    );
                }
            }
        }
    }
}

#[cfg(feature = "heif")]
#[test]
fn heif_feature_decodes_monochrome_avif_and_heic() {
    use libheif_rs::{ColorSpace, HeifContext};

    let (has_hevc, has_av1) = available_codecs();
    for (label, bytes, has_codec) in [
        ("avif-mono", SAMPLE_AVIF_MONOCHROME, has_av1),
        ("heic-mono", SAMPLE_HEIC_MONOCHROME, has_hevc),
    ] {
        let ctx = HeifContext::read_from_bytes(bytes).expect("context");
        let cs = ctx
            .primary_image_handle()
            .unwrap()
            .preferred_decoding_colorspace()
            .unwrap();
        assert_eq!(cs, ColorSpace::Monochrome);
        if let Some(img) = decode_8x8_or_missing_codec(bytes, has_codec, label) {
            assert_eq!(img.color(), image::ColorType::L8, "{label}");
            let luma = img.to_luma8().get_pixel(4, 4).0[0];
            assert!(luma.abs_diff(0xB0) <= 25, "{label} luma={luma}");
        }
    }
}

#[cfg(feature = "heif")]
#[test]
fn heif_feature_enforces_output_dimension_limits() {
    use image::error::LimitErrorKind;

    let (has_hevc, _) = available_codecs();
    for (label, bytes) in [("heic", SAMPLE_HEIC), ("avif", SAMPLE_AVIF)] {
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(4);
        let err = heif::decode_into_pool_with_limits(bytes, limits).expect_err("width cap");
        assert_limit_kind(&err, LimitErrorKind::DimensionError, label);
    }

    // Exact output dimension bounds (`8x8`) must allow a cropped HEIC whose coded plane is 64x64.
    let mut exact = image::Limits::default();
    exact.max_image_width = Some(8);
    exact.max_image_height = Some(8);
    if has_hevc {
        let d = heif::decode_into_pool_with_limits(SAMPLE_HEIC, exact).expect("exact 8x8");
        assert_eq!((d.width(), d.height()), (8, 8));
    } else {
        let err = heif::decode_into_pool_with_limits(SAMPLE_HEIC, exact).expect_err("no codec");
        assert_client_image_error(MediaConnectorError::Image(err), "heic exact limits");
    }
}

#[cfg(feature = "heif")]
#[test]
fn heif_feature_enforces_memory_limits_across_copy_and_native_phases() {
    use std::sync::atomic::{AtomicBool, Ordering};

    use image::error::LimitErrorKind;

    let (has_hevc, has_av1) = available_codecs();
    let run_probe = |bytes: &[u8], cap: u64| {
        let called = AtomicBool::new(false);
        let mut limits = image::Limits::default();
        limits.max_alloc = Some(cap);
        let res = heif::decode_into_pool_with_limits_and_probe(bytes, limits, || {
            called.store(true, Ordering::SeqCst);
        });
        (res, called.load(Ordering::SeqCst))
    };

    for (label, bytes, has_codec) in [
        ("heic", SAMPLE_HEIC, has_hevc),
        ("avif", SAMPLE_AVIF, has_av1),
    ] {
        let info = heif::read_header_info(bytes).expect("read_header_info");
        // Caps below the full modeled decode peak reject before entering native decoding.
        for (cap, desc) in [
            (1, "1-byte cap"),
            (8_000, "copy-phase budget"),
            ((info.peak_decode_bytes - 1) as u64, "peak-1 budget"),
        ] {
            let (res, called) = run_probe(bytes, cap);
            assert!(!called, "{label} {desc} must reject before native decode");
            assert_too_large_memory_limit(res.unwrap_err(), &format!("{label} {desc}"));
        }

        if has_codec {
            // Native `libheif` `SecurityLimits::max_total_memory` backstop also enforces limits.
            let mut native_limits = image::Limits::default();
            native_limits.max_alloc = Some(13_000);
            assert_limit_kind(
                &heif::decode_with_native_limits_only(bytes, native_limits).unwrap_err(),
                LimitErrorKind::InsufficientMemory,
                &format!("{label} native"),
            );

            // Exact header peak estimate decodes without double-charging output bytes.
            let (res, called) = run_probe(bytes, info.peak_decode_bytes as u64);
            assert!(called, "{label} exact peak must run native decode");
            let decoded = res.expect("exact header peak must decode");
            assert_eq!((decoded.width(), decoded.height()), (8, 8));
        }
    }

    // 10-bit 8064x6048 fits pixel limits but exceeds Limits::default().max_alloc (512 MiB).
    let mut huge = SAMPLE_AVIF_10BIT.to_vec();
    patch_all_ispe_dimensions(&mut huge, 8064, 6048);
    assert!(heif::test_peak_estimate(&huge).unwrap().peak_bytes() > 512 * 1024 * 1024);
    assert_too_large_memory_limit(
        heif::read_header_info(&huge).expect_err("header must enforce default max_alloc"),
        "10-bit 8064x6048 header",
    );
}

#[cfg(feature = "heif")]
#[test]
fn heif_feature_tracks_coded_item_data_extents_against_memory_limits() {
    use image::error::LimitErrorKind;

    let (_, has_av1) = available_codecs();
    let padded_avif = build_padded_avif();

    let small_est = heif::test_peak_estimate(SAMPLE_AVIF).expect("small AVIF peak");
    let padded_est = heif::test_peak_estimate(&padded_avif).expect("padded AVIF peak");
    let small_info = heif::read_header_info(SAMPLE_AVIF).expect("small AVIF header");
    let padded_info = heif::read_header_info(&padded_avif).expect("padded AVIF header");
    assert_eq!(
        padded_est.tracked_native_decode_bytes - small_est.tracked_native_decode_bytes,
        padded_avif.len() - SAMPLE_AVIF.len()
    );
    assert_eq!(
        padded_info.peak_decode_bytes - small_info.peak_decode_bytes,
        3 * (padded_avif.len() - SAMPLE_AVIF.len())
    );

    if has_av1 {
        let peak = padded_info.peak_decode_bytes;
        assert_eq!(heif::decode_into_pool(SAMPLE_AVIF).unwrap().width(), 8);
        assert_eq!(heif::decode_into_pool(&padded_avif).unwrap().width(), 8);
        assert_eq!(decode_capped(&padded_avif, peak).unwrap().width(), 8);
        for cap in [80_000, peak - 1] {
            let err = decode_capped(&padded_avif, cap).expect_err("extent cap");
            assert_limit_kind(&err, LimitErrorKind::InsufficientMemory, "padded AVIF");
        }
    }
}

#[cfg(feature = "heif")]
#[test]
fn heif_peak_estimate_bounds_transforms_subsampling_and_alpha_layouts() {
    use image::ColorType::{Rgb8, Rgba8, L8};
    use libheif_rs::{
        Chroma::{C420, C422},
        ColorSpace::{Monochrome, YCbCr},
    };

    let mono = |c, o, b| item_layout(c, o, Monochrome, b);
    let yuv = |c, o, ch, b| item_layout(c, o, YCbCr(ch), b);
    let est = |p, ct, a| heif::estimate_peak_decode_bytes_for_layout(peak_layout(p, ct, a));
    for (primary, ct, alpha, expected) in [
        (yuv((1281, 961), (64, 64), C420, 2), Rgb8, None, 22_354_484),
        (mono((1024, 1024), (512, 1024), 1), L8, None, 3_342_381),
        (mono((514, 1024), (1024, 512), 1), L8, None, 1_720_365),
        (
            yuv((64, 64), (64, 64), C420, 1),
            Rgba8,
            Some(mono((16_384, 16_384), (16_384, 16_384), 1)),
            808_476_807,
        ),
        (
            yuv((64, 64), (64, 64), C420, 1),
            Rgba8,
            Some(mono((64, 64), (64, 64), 2)),
            86_196,
        ),
        (
            yuv((1280, 960), (1279, 960), C420, 1),
            Rgb8,
            None,
            11_059_380,
        ),
        (yuv((1280, 960), (64, 64), C422, 1), Rgb8, None, 12_288_180),
    ] {
        assert_eq!(est(primary, ct, alpha).peak_bytes(), expected);
    }

    // 8192x2080 Rgba8 (65 MiB -> 128 MiB pool class) vs 8192x4160 (> LARGEST -> BOUND).
    for (w, h, dest) in [
        (
            8192u32,
            2080u32,
            buffer_pool::allocation_capacity(8192 * 2080 * 4),
        ),
        (8192u32, 4160u32, (8192 * 4160 * 4).max(buffer_pool::BOUND)),
    ] {
        let e = est(mono((w, h), (w, h), 1), Rgba8, None);
        let expected = heif::libheif_plane_alloc_bytes(w, h, 4) + dest;
        assert_eq!((e.copy_phase_bytes, e.peak_bytes()), (expected, expected));
    }
}

#[cfg(feature = "heif")]
#[test]
fn heif_header_reservation_matches_live_libheif_planes_and_budget_bounds() {
    use libheif_rs::{ColorSpace, DecodingOptions, HeifContext, LibHeif, RgbChroma};

    let (has_hevc, has_av1) = available_codecs();
    let heif_lib = LibHeif::new();
    let dest_rgb_bytes = 8 * 8 * 3;
    let min_copy_bytes = heif::libheif_plane_alloc_bytes(8, 8, 3) + dest_rgb_bytes;
    let heif = sample_heif();

    let keep = TransparencyPolicy::KeepAlpha;
    let rec = |b, cap, lbl| record_header_reservation(b, cap, keep, lbl);
    let mut eight_bit_peaks = Vec::new();
    for (label, bytes, has_codec) in [
        ("heic", SAMPLE_HEIC, has_hevc),
        ("heif", heif.as_slice(), has_hevc),
        ("avif", SAMPLE_AVIF, has_av1),
    ] {
        let expected_peak = heif::read_header_info(bytes).unwrap().peak_decode_bytes;
        assert!(expected_peak >= min_copy_bytes, "{label} min copy peak");
        assert_eq!(rec(bytes, None, label), expected_peak, "{label}");

        // Zero budget fails before opening container; under-peak fails; exact-peak succeeds.
        for (slice, cap, desc) in [
            (&bytes[..24], 0, "zero"),
            (bytes, expected_peak - 1, "under"),
        ] {
            let err = read_keep_alpha(slice, &ChargeLog::default().reserve(Some(cap)), None)
                .expect_err(desc);
            assert_budget_exhausted(err, &format!("{label} {desc}"));
        }
        read_keep_alpha(
            bytes,
            &ChargeLog::default().reserve(Some(expected_peak)),
            None,
        )
        .unwrap_or_else(|e| panic!("{label} exact-peak failed: {e}"));

        if has_codec {
            let ctx = HeifContext::read_from_bytes(bytes).unwrap();
            let handle = ctx.primary_image_handle().unwrap();
            let mut opts = DecodingOptions::new().expect("decoding options");
            opts.set_convert_hdr_to_8bit(true);
            opts.set_strict_decoding(true);
            let img = heif_lib
                .decode(&handle, ColorSpace::Rgb(RgbChroma::Rgb), Some(opts))
                .unwrap();
            let plane = img.planes().interleaved.expect("interleaved RGB plane");
            assert_eq!(plane.stride, 192, "{label} stride");
            assert!(expected_peak >= plane.data.len() + dest_rgb_bytes);
        }
        eight_bit_peaks.push(expected_peak);
    }

    assert_eq!(rec(SAMPLE_HEIC, Some(4), "resized"), eight_bit_peaks[0]);
    assert!(rec(SAMPLE_HEIC_10BIT, None, "10-bit heic") > eight_bit_peaks[0]);
    assert!(rec(SAMPLE_AVIF_10BIT, None, "10-bit avif") > eight_bit_peaks[2]);
    let min_mono = heif::libheif_plane_alloc_bytes(8, 8, 1) + 64;
    assert!(rec(SAMPLE_AVIF_MONOCHROME, None, "mono avif") >= min_mono);
    assert!(rec(SAMPLE_HEIC_MONOCHROME, None, "mono heic") >= min_mono);
}

#[cfg(feature = "heif")]
#[test]
fn heif_plane_row_copy_and_unpremultiply_match_spec() {
    assert_eq!(heif::libheif_plane_alloc_bytes(8, 8, 3), 12_303);
    assert_eq!(heif::libheif_plane_alloc_bytes(17, 13, 3), 12_303);
    assert_eq!(heif::libheif_plane_alloc_bytes(65, 65, 3), 13_743);
    assert_eq!(
        heif::libheif_plane_alloc_bytes(4096, 4096, 3),
        4096 * (4096 * 3 + 64) + 15
    );
    let mut dst = [0u8; 6];
    heif::copy_plane_rows(&[1, 2, 3, 4, 5, 6, 99, 99], 3, &mut dst, 3, 2);
    assert_eq!(dst, [1, 2, 3, 4, 5, 6]);
    dst.fill(0);
    heif::copy_plane_rows(
        &[10, 11, 12, 0xFF, 0xFF, 20, 21, 22, 0xEE, 0xEE, 0xDD],
        5,
        &mut dst,
        3,
        2,
    );
    assert_eq!(dst, [10, 11, 12, 20, 21, 22]);

    let mut rgba = [
        128, 128, 128, 128, 99, 150, 200, 0, 64, 128, 240, 255, 255, 200, 100, 128,
    ];
    heif::unpremultiply_rgba8(&mut rgba);
    assert_eq!(
        rgba,
        [255, 255, 255, 128, 0, 0, 0, 0, 64, 128, 240, 255, 255, 255, 199, 128]
    );
}

#[cfg(feature = "heif")]
#[test]
fn heif_feature_recognizes_mif3_compact_and_extended_ftyp_containers() {
    let (_has_hevc, has_av1) = available_codecs();

    // Compact `mif3` (`mini` box, no compatible brands).
    assert!(heif::is_heif_container(SAMPLE_MIF3_COMPACT));
    if let Some(img) = decode_8x8_or_missing_codec(SAMPLE_MIF3_COMPACT, has_av1, "mif3 compact") {
        let [r, g, b] = img
            .as_rgb8()
            .expect("decoded mif3 image must be Rgb8")
            .get_pixel(4, 4)
            .0;
        assert!(
            r.abs_diff(0x20) <= 30 && g.abs_diff(0x80) <= 30 && b.abs_diff(0xe0) <= 30,
            "mif3 compact center pixel: ({r}, {g}, {b})"
        );
    }

    // Extended-size `ftyp` box (`size == 1` + 64-bit largesize).
    let mut extended_avif = [
        &1u32.to_be_bytes()[..],
        b"ftyp",
        &40u64.to_be_bytes(),
        &SAMPLE_AVIF[8..],
    ]
    .concat();
    extended_avif[135..139].copy_from_slice(&0x0000_0129u32.to_be_bytes());
    assert!(
        heif::is_heif_container(&extended_avif) && !heif::is_heif_container(&extended_avif[..20])
    );
    decode_8x8_or_missing_codec(extended_avif, has_av1, "extended ftyp avif");

    // 256-byte `ftyp` starts with `00 00 01 00` (`ICO_SIGNATURE`); must still route to HEIF.
    let extra = 256 - 32;
    let pad: Vec<u8> = std::iter::repeat_n(*b"mif1", extra / 4).flatten().collect();
    let mut ico_prefix = [
        &256u32.to_be_bytes()[..],
        &SAMPLE_AVIF[4..32],
        &pad,
        &SAMPLE_AVIF[32..],
    ]
    .concat();
    ico_prefix[127 + extra..131 + extra].copy_from_slice(&(0x0121u32 + extra as u32).to_be_bytes());
    assert!(
        ico_prefix.starts_with(&[0x00, 0x00, 0x01, 0x00]) && heif::is_heif_container(&ico_prefix)
    );
    decode_8x8_or_missing_codec(ico_prefix, has_av1, "256-byte ftyp avif");

    // AVIF with `isom` major brand and `avif` compatible brand.
    let mut isom_major_avif = SAMPLE_AVIF.to_vec();
    isom_major_avif[8..12].copy_from_slice(b"isom");
    assert!(heif::is_heif_container(&isom_major_avif));
    decode_8x8_or_missing_codec(isom_major_avif, has_av1, "isom-major avif");
}

#[cfg(feature = "heif")]
#[test]
fn heif_feature_rejects_corrupt_and_truncated_containers_without_panicking() {
    let heif = sample_heif();
    let cases = [
        ("heic", SAMPLE_HEIC, 16usize),
        ("heif", &heif, 16),
        ("avif", SAMPLE_AVIF, 10),
    ];
    for (label, bytes, _) in cases {
        for cut in [24, 120] {
            assert_client_image_error(decode_inline(bytes[..cut].to_vec()).unwrap_err(), label);
        }
    }
    let (has_hevc, has_av1) = available_codecs();
    for ((label, bytes, tail), has_codec) in cases.into_iter().zip([has_hevc, has_hevc, has_av1]) {
        if has_codec {
            let frame = decode_inline(bytes[..bytes.len() - tail].to_vec()).expect("intact header");
            assert_client_image_error(frame.image().unwrap_err(), label);
        }
    }
}

#[cfg(feature = "heif")]
#[test]
fn heif_resize_composite_and_monochrome_charge_pooled_capacity() {
    let (_, has_av1) = available_codecs();
    let keep = TransparencyPolicy::KeepAlpha;
    let pool_cap = buffer_pool::allocation_capacity;
    let rgba = SAMPLE_AVIF_1024X1026_RGBA;

    let charged = record_header_reservation(rgba, Some(1008), keep, "resize");
    let src_pool = pool_cap(1024 * 1026 * 4);
    assert_eq!(src_pool, 8 * 1024 * 1024);
    let (rw, rh) = capped_dimensions(1024, 1026, 1008).unwrap();
    assert_eq!(
        charged,
        src_pool + rw as usize * rh as usize * 4 + 1024 * rh as usize * 16
    );
    if has_av1 {
        let frame = MediaConnector::decode_image(
            Bytes::from_static(rgba),
            ImageDetail::Auto,
            Some(1008),
            keep,
            ImageSource::InlineBytes,
        )
        .unwrap();
        let img = frame.image().unwrap();
        assert_eq!((img.width(), img.height()), (rw, rh));
    }

    // 1025x1366 RGBA: 8 MiB source + 8 MiB composite output (16 MiB) > peak_decode (~14.2 MiB).
    let mut comp = rgba.to_vec();
    patch_all_ispe_dimensions(&mut comp, 1025, 1366);
    let ipma = box_tag(&comp, *b"ipma");
    assert_eq!(&comp[ipma + 16..ipma + 19], &[0x86, 0x07, 0x08]);
    comp[ipma + 16..ipma + 19].copy_from_slice(&[0x82, 0x83, 0x04]);
    let comp_total = pool_cap(1025 * 1366 * 4) + pool_cap(1025 * 1366 * 3);
    assert!(comp_total > heif::read_header_info(&comp).unwrap().peak_decode_bytes);
    assert_eq!(
        record_header_reservation(&comp, None, TransparencyPolicy::CompositeOverWhite, "comp"),
        comp_total
    );

    // 4096x3072 monochrome L8 uses 1-byte pooled capacity instead of 3-byte RGB capacity.
    let mut mono = SAMPLE_AVIF_MONOCHROME.to_vec();
    patch_all_ispe_dimensions(&mut mono, 4096, 3072);
    let info = heif::read_header_info(&mono).unwrap();
    assert_eq!(
        (info.dimensions, info.color_type),
        ((4096, 3072), image::ColorType::L8)
    );
    let l8_pool = pool_cap(4096 * 3072);
    assert!(
        l8_pool == 16 * 1024 * 1024
            && l8_pool < info.peak_decode_bytes
            && pool_cap(4096 * 3072 * 3) > info.peak_decode_bytes
    );
    read_keep_alpha(
        &mono,
        &ChargeLog::default().reserve(Some(info.peak_decode_bytes)),
        None,
    )
    .unwrap();
    let (mw, mh) = capped_dimensions(4096, 3072, 2048).unwrap();
    let expected_l8 = l8_pool + mw as usize * mh as usize + 4096 * mh as usize * 16;
    assert_eq!(
        record_header_reservation(&mono, Some(2048), keep, "L8"),
        expected_l8.max(info.peak_decode_bytes)
    );
}

#[cfg(feature = "heif")]
#[tokio::test]
async fn heif_fetch_file_charges_retained_input_separately_from_peak() {
    use base64::{engine::general_purpose::STANDARD, Engine as _};

    let padded = build_padded_avif();
    let info = heif::read_header_info(&padded).expect("padded AVIF header");
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("padded.avif");
    std::fs::write(&path, &padded).expect("write padded avif");

    let with_cap = |cap| {
        let mut v = Vec::with_capacity(cap);
        v.extend_from_slice(&padded);
        v
    };
    let conn = |root, log: &ChargeLog, cap| {
        super::connector_with_local_root(root).with_byte_reservation(log.reserve(cap))
    };
    let cfg = ImageFetchConfig::default();

    let cases = [
        (
            Some(dir.path()),
            MediaSource::File(path.clone()),
            false,
            "file",
        ),
        (
            None,
            MediaSource::InlineBytes(with_cap(1 << 20)),
            true,
            "inline",
        ),
        (
            None,
            MediaSource::InlineBytes(with_cap(padded.len() + 512)),
            false,
            "inline_slack",
        ),
    ];
    for (root, src, exact, label) in cases {
        let log = ChargeLog::default();
        let frame = conn(root, &log, None).fetch_image(src, cfg).await.unwrap();
        assert_eq!(frame.size(), ImageSize::new(8, 8));
        let raw_cap = std::mem::take(&mut Arc::try_unwrap(frame).unwrap().raw_bytes)
            .try_into_mut()
            .unwrap()
            .capacity();
        let cap_ok = if exact {
            raw_cap == padded.len()
        } else {
            raw_cap >= padded.len() && raw_cap <= padded.len() + 512
        };
        assert!(cap_ok, "{label} {raw_cap}");
        assert_eq!(log.total(), raw_cap + info.peak_decode_bytes, "{label}");
    }

    // Inline dedup compares content only, while fetch_image_from charges uncompacted backing cap.
    let cap = padded.len() + 65_536;
    let cap_total = cap + info.peak_decode_bytes;
    let fs_a = FetchSource::from(MediaSource::InlineBytes(with_cap(cap)));
    let fs_b = FetchSource::from(MediaSource::InlineBytes(padded.clone()));
    assert_eq!((&fs_a, fs_a.digest()), (&fs_b, fs_b.digest()));
    let fallback_log = ChargeLog::default();
    conn(None, &fallback_log, None)
        .fetch_image_from(&fs_a, cfg)
        .await
        .unwrap();
    assert_eq!(fallback_log.total(), cap_total);

    // Failed compaction after inline len precharge charges original capacity + decode peak.
    let no_compact = |b: Vec<u8>| {
        let c = b.capacity();
        (Bytes::from(b), c)
    };
    let fail_log = ChargeLog::default();
    conn(None, &fail_log, None)
        .fetch_inline_image(with_cap(cap), cfg, no_compact)
        .unwrap();
    assert_eq!(
        fail_log.charges(),
        [padded.len(), cap, info.peak_decode_bytes - padded.len()]
    );
    assert_eq!(fail_log.total(), cap_total);
    let fail_err = conn(None, &ChargeLog::default(), Some(cap_total - 1))
        .fetch_inline_image(with_cap(cap), cfg, no_compact)
        .expect_err("failed-compaction budget-1 must reject");
    assert_budget_exhausted(fail_err, "failed compaction under-budget");

    // Pre-compaction rejection must charge only `padded.len()` without attempting compaction.
    let reject_log = ChargeLog::default();
    let mut compacted = false;
    let reject_inline = conn(None, &reject_log, Some(padded.len() - 1))
        .fetch_inline_image(with_cap(1 << 20), cfg, |b| {
            compacted = true;
            compact_vec(b)
        })
        .expect_err("under-len budget rejects before compaction");
    assert_budget_exhausted(reject_inline, "inline pre-compaction");
    assert!(!compacted, "compaction must not run before len precharge");
    assert_eq!(reject_log.charges(), [padded.len()]);

    let file_err = conn(
        Some(dir.path()),
        &ChargeLog::default(),
        Some(info.peak_decode_bytes),
    )
    .fetch_image(MediaSource::File(path), cfg)
    .await
    .expect_err("peak-only budget must reject fetch_file");
    assert_budget_exhausted(file_err, "fetch_file peak-only");

    let b64 = STANDARD.encode(&padded);
    let data_log = ChargeLog::default();
    let data_src = MediaSource::DataUrl(format!("data:image/avif;base64,{b64}").into());
    let data_frame = conn(None, &data_log, None)
        .fetch_image(data_src, cfg)
        .await
        .unwrap();
    assert_eq!(data_frame.size(), ImageSize::new(8, 8));
    assert_eq!(
        data_log.charges(),
        [
            b64.len().div_ceil(4) * 3,
            padded.len(),
            info.peak_decode_bytes - padded.len()
        ]
    );
}

#[cfg(feature = "heif")]
mod fixtures {
    use super::*;

    pub const GRID_64X64_IDAT: [u8; 8] = [0, 0, 0, 0, 0, 0x40, 0, 0x40];
    pub const IOVL_2: [u8; 22] = [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x40, 0, 0x40, 0, 0, 0, 0, 0, 0, 0, 0,
    ];

    pub fn base_avif_64x64_ipco() -> Vec<u8> {
        [
            isobmff_box(*b"colr", b"nclx\x00\x01\x00\x0d\x00\x06\x80"),
            ispe_box(64, 64),
            isobmff_box(*b"av1C", &[0x81, 0x00, 0x0C, 0x00]),
            full_box0(*b"pixi", &[3, 8, 8, 8]),
        ]
        .concat()
    }

    pub fn alpha_avif_ipco() -> Vec<u8> {
        [
            base_avif_64x64_ipco(),
            full_box0(*b"auxC", b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha\0"),
            ispe_box(512, 512),
            isobmff_box(*b"av1C", &[0x81, 0x01, 0x1C, 0x00]),
            full_box0(*b"pixi", &[1, 8]),
        ]
        .concat()
    }

    #[derive(Clone, Copy)]
    pub enum ItemLoc {
        Idat(u32, u32),
        Mdat(u32, u32),
    }

    #[derive(Default)]
    pub struct AvifBuilder {
        count: u16,
        ipma: Vec<u8>,
        iinf: Vec<u8>,
        iref: Vec<u8>,
        iloc: Vec<(u16, ItemLoc)>,
    }

    impl AvifBuilder {
        pub fn item(&mut self, id: u16, props: &[u8], hidden: bool, kind: [u8; 4], loc: ItemLoc) {
            self.count += 1;
            self.ipma.extend_from_slice(&id.to_be_bytes());
            self.ipma.push(props.len() as u8);
            self.ipma.extend_from_slice(props);
            self.iinf.extend_from_slice(&infe_box(
                id,
                if hidden { [0, 0, 1] } else { [0; 3] },
                kind,
            ));
            self.iloc.push((id, loc));
        }

        pub fn av01(&mut self, id: u16, props: &[u8], hidden: bool, off: u32, len: u32) {
            self.item(id, props, hidden, *b"av01", ItemLoc::Mdat(off, len));
        }

        pub fn iovl(&mut self, id: u16, props: &[u8], off: u32, len: u32) {
            self.item(id, props, false, *b"iovl", ItemLoc::Idat(off, len));
        }

        pub fn grid(&mut self, id: u16, hidden: bool, props: &[u8]) {
            self.item(id, props, hidden, *b"grid", ItemLoc::Idat(0, 8));
        }

        pub fn dimg(&mut self, from: u16, to: &[u16]) {
            self.iref.extend_from_slice(&iref_entry(*b"dimg", from, to));
        }

        pub fn auxl(&mut self, from: u16, to: u16) {
            self.iref
                .extend_from_slice(&iref_entry(*b"auxl", from, &[to]));
        }

        pub fn chain(
            &mut self,
            start_id: u16,
            edges: usize,
            first_hidden: bool,
            props: &[u8],
        ) -> u16 {
            let end_id = start_id + edges as u16;
            for id in start_id..end_id {
                self.grid(id, first_hidden || id != start_id, props);
                self.dimg(id, &[id + 1]);
            }
            end_id
        }

        pub fn finish(self, primary_id: u16, ipco: &[u8], idat: &[u8], mdat: &[u8]) -> Vec<u8> {
            self.finish_with_extra_meta(primary_id, ipco, idat, mdat, &[])
        }

        pub fn finish_with_extra_meta(
            self,
            primary_id: u16,
            ipco: &[u8],
            idat: &[u8],
            mdat: &[u8],
            extra: &[u8],
        ) -> Vec<u8> {
            let ftyp = isobmff_box(*b"ftyp", b"avif\0\0\0\0avifmif1miaf");
            let hdlr = full_box0(*b"hdlr", b"\0\0\0\0pict\0\0\0\0\0\0\0\0\0\0\0\0\0");
            let pitm = full_box0(*b"pitm", &primary_id.to_be_bytes());
            let ipma = full_box0(
                *b"ipma",
                &[u32::from(self.count).to_be_bytes().as_slice(), &self.ipma].concat(),
            );
            let iprp = isobmff_box(*b"iprp", &[isobmff_box(*b"ipco", ipco), ipma].concat());
            let iinf = full_box0(
                *b"iinf",
                &[self.count.to_be_bytes().as_slice(), &self.iinf].concat(),
            );
            let iref = full_box0(*b"iref", &self.iref);
            let idat = isobmff_box(*b"idat", idat);
            let iloc = |mdat_off: u32| {
                let mut p = Vec::with_capacity(4 + self.iloc.len() * 16);
                p.extend_from_slice(&[0x44, 0x00]);
                p.extend_from_slice(&(self.iloc.len() as u16).to_be_bytes());
                for &(id, loc) in &self.iloc {
                    let (m, off, len) = match loc {
                        ItemLoc::Idat(r, l) => (1, r, l),
                        ItemLoc::Mdat(r, l) => (0, mdat_off + r, l),
                    };
                    p.extend_from_slice(&iloc_entry(id, m, off, len));
                }
                full_box(*b"iloc", 1, [0; 3], &p)
            };
            let meta = |m_off| {
                let b = [
                    hdlr.as_slice(),
                    &pitm,
                    &iloc(m_off),
                    &iinf,
                    &iref,
                    &iprp,
                    &idat,
                    extra,
                ];
                full_box0(*b"meta", &b.concat())
            };
            let mdat_off = (ftyp.len() + meta(0).len() + 8) as u32;
            [ftyp, meta(mdat_off), isobmff_box(*b"mdat", mdat)].concat()
        }
    }

    pub fn build_derived_alpha_avif(wrap_primary_in_grid: bool) -> Vec<u8> {
        let mut b = AvifBuilder::default();
        let (c_len, m_len) = (
            COLOR_64X64_420_OBUS.len() as u32,
            MONO_512X512_OBUS.len() as u32,
        );
        b.av01(1, &[1, 0x82, 0x83, 4], wrap_primary_in_grid, 0, c_len);
        b.grid(2, true, &[0x82, 0x85, 8]);
        b.av01(3, &[0x86, 0x87, 8], true, c_len, m_len);
        b.dimg(2, &[3]);
        b.auxl(2, 1);
        let primary = if wrap_primary_in_grid {
            b.grid(10, false, &[1, 0x82, 4]);
            b.dimg(10, &[1]);
            10
        } else {
            1
        };
        let mdat = [COLOR_64X64_420_OBUS, MONO_512X512_OBUS].concat();
        b.finish(primary, &alpha_avif_ipco(), &GRID_64X64_IDAT, &mdat)
    }

    pub fn build_deep_derived_avif(chain_len: usize) -> Vec<u8> {
        let mut b = AvifBuilder::default();
        let leaf = b.chain(1, chain_len, false, &[1, 0x82, 4]);
        let c_len = COLOR_64X64_420_OBUS.len() as u32;
        b.av01(leaf, &[1, 0x82, 0x83, 4], true, 0, c_len);
        b.finish(
            1,
            &base_avif_64x64_ipco(),
            &GRID_64X64_IDAT,
            COLOR_64X64_420_OBUS,
        )
    }

    pub fn build_many_item_grid_avif(extra_items: usize) -> Vec<u8> {
        let mut container = SAMPLE_AVIF_GRID_64X64_512X512_TILE.to_vec();
        let extra_infes: Vec<u8> = (0..extra_items)
            .flat_map(|idx| infe_box(u16::try_from(100 + idx).unwrap(), [0, 0, 1], *b"grid"))
            .collect();
        let delta = u32::try_from(extra_infes.len()).expect("delta fits u32");
        let (meta_size, iloc_off, iinf_tag) = (
            box_tag(&container, *b"meta") - 4,
            box_tag(&container, *b"iloc") + 36,
            box_tag(&container, *b"iinf"),
        );
        let iinf_size = iinf_tag - 4;
        let iinf_end = iinf_size
            + u32::from_be_bytes(container[iinf_size..iinf_size + 4].try_into().unwrap()) as usize;
        for off in [meta_size, iloc_off, iinf_size] {
            add_be_u32(&mut container, off, delta);
        }
        let new_count =
            u16::from_be_bytes(container[iinf_tag + 8..iinf_tag + 10].try_into().unwrap())
                + extra_items as u16;
        container[iinf_tag + 8..iinf_tag + 10].copy_from_slice(&new_count.to_be_bytes());
        container.splice(iinf_end..iinf_end, extra_infes);
        container
    }
}

#[cfg(feature = "heif")]
use fixtures::*;

#[cfg(feature = "heif")]
#[test]
fn heif_grid_accounts_for_tile_geometry_and_decodes_within_budget() {
    let (_, has_av1) = available_codecs();
    let grid = SAMPLE_AVIF_GRID_64X64_512X512_TILE;
    assert_eq!(heif::derived_scratch_bytes(grid), 0);
    let info = heif::read_header_info(grid).expect("grid header");
    assert_eq!(info.dimensions, (64, 64));
    assert!(info.peak_decode_bytes >= 512 * 512);
    assert_eq!(
        record_header_reservation(grid, None, TransparencyPolicy::KeepAlpha, "grid"),
        info.peak_decode_bytes
    );

    if has_av1 {
        assert_eq!(heif::decode_into_pool(grid).unwrap().width(), 64);
        assert_eq!(
            decode_capped(grid, info.peak_decode_bytes)
                .expect("exact grid")
                .width(),
            64
        );
        assert_too_large_memory_limit(
            decode_capped(grid, 150_000).expect_err("tight grid"),
            "grid",
        );
    }

    // Trailing short `meta` in the last 31 bytes is ignored by `FileLayout::read`; derived peak holds.
    let derived_key = |e: heif::HeifPeakEstimate| {
        (
            e.pixel_decode_bytes,
            e.derived_distinct_pixels,
            e.max_image_size_pixels,
        )
    };
    let grid_est = heif::test_peak_estimate(grid).expect("grid peak");
    let trailing_est = heif::test_peak_estimate(&[grid, &[0, 0, 0, 8], b"meta"].concat())
        .expect("trailing short meta");
    assert_eq!(derived_key(trailing_est), derived_key(grid_est));

    // Repeating the same 512x512 tile across an 8x8 grid counts its pixels once with zero scratch.
    let mut rep = grid.to_vec();
    let (extra_refs, dimg_tag, idat_tag) =
        (63usize, box_tag(&rep, *b"dimg"), box_tag(&rep, *b"idat"));
    let delta = (extra_refs * 2) as u32;
    for off in [
        box_tag(&rep, *b"meta") - 4,
        box_tag(&rep, *b"iloc") + 36,
        box_tag(&rep, *b"iref") - 4,
        dimg_tag - 4,
    ] {
        add_be_u32(&mut rep, off, delta);
    }
    rep[dimg_tag + 6..dimg_tag + 8].copy_from_slice(&64u16.to_be_bytes());
    rep[idat_tag + 6..idat_tag + 8].copy_from_slice(&[7, 7]);
    rep.splice(
        dimg_tag + 10..dimg_tag + 10,
        std::iter::repeat_n(2u16.to_be_bytes(), extra_refs).flatten(),
    );
    assert_eq!(heif::derived_scratch_bytes(&rep), 0);
    let rep_est = heif::test_peak_estimate(&rep).expect("repeated grid header");
    assert_eq!(rep_est.derived_distinct_pixels, Some(512 * 512));
    assert_eq!(
        rep_est.max_image_size_pixels,
        u64::try_from(rep_est.pixel_decode_bytes).unwrap()
    );
    if has_av1 {
        assert_eq!(heif::decode_into_pool(&rep).unwrap().width(), 64);
    }

    // Containers exceeding the inline item limit must pre-reserve exact derived scratch first.
    let many = build_many_item_grid_avif(24);
    let scratch = heif::derived_scratch_bytes(&many);
    assert!(scratch > 0, "24 extra items must spill to heap scratch");
    let pre = many.len() + scratch;

    let reject_log = ChargeLog::default();
    let err =
        read_keep_alpha(&many, &reject_log.reserve(Some(pre - 1)), None).expect_err("scratch");
    assert_budget_exhausted(err, "below scratch");
    assert_eq!(reject_log.charges(), [pre]);

    let accept_log = ChargeLog::default();
    read_keep_alpha(&many, &accept_log.reserve(None), None).expect("many-item grid header");
    let expected_peak = heif::read_header_info(&many).unwrap().peak_decode_bytes;
    assert_eq!(accept_log.charges(), [pre, expected_peak - pre]);
}

#[cfg(feature = "heif")]
#[test]
fn heif_derived_alpha_adds_live_primary_planes() {
    use libheif_rs::{Chroma, ColorSpace};

    let (_, has_av1) = available_codecs();
    let plane = |w, h| heif::libheif_plane_alloc_bytes(w, h, 1);
    let est_px = |d, cs, ct| {
        heif::estimate_peak_decode_bytes_for_layout(peak_layout(item_layout(d, d, cs, 1), ct, None))
            .pixel_decode_bytes
    };
    let standalone_alpha =
        plane(64, 64) + est_px((512, 512), ColorSpace::Monochrome, image::ColorType::L8);
    let primary_retained = (plane(64, 64) + plane(32, 32) * 2) + plane(64, 64) * 3;
    let outer_canvas = plane(64, 64) * 4;
    assert!(
        est_px(
            (64, 64),
            ColorSpace::YCbCr(Chroma::C420),
            image::ColorType::Rgb8
        ) < standalone_alpha
    );

    for (wrap, expected, label) in [
        (
            false,
            primary_retained + standalone_alpha,
            "root derived alpha",
        ),
        (
            true,
            outer_canvas + primary_retained + standalone_alpha,
            "nested child derived alpha",
        ),
    ] {
        let container = build_derived_alpha_avif(wrap);
        let est = heif::test_peak_estimate(&container).expect("derived alpha header");
        assert_eq!(est.pixel_decode_bytes, expected, "{label}");
        if has_av1 {
            let d = decode_capped(&container, est.peak_bytes())
                .unwrap_or_else(|e| panic!("{label}: {e}"));
            assert_eq!(
                (d.width(), d.height(), d.color()),
                (64, 64, image::ColorType::Rgba8)
            );
        }
    }
}

#[cfg(feature = "heif")]
fn build_shared_depth_avif(chain_edges: usize, wrapper_first: bool, alpha_chain: bool) -> Vec<u8> {
    let mut b = AvifBuilder::default();
    let (head, c_len, m_len) = (
        3u16,
        COLOR_64X64_420_OBUS.len() as u32,
        MONO_512X512_OBUS.len() as u32,
    );
    b.iovl(
        1,
        &[1, 0x82],
        GRID_64X64_IDAT.len() as u32,
        IOVL_2.len() as u32,
    );
    b.grid(2, true, &[1, 0x82, 4]);
    let root_refs = if wrapper_first { [2, head] } else { [head, 2] };
    b.dimg(1, &root_refs);
    b.dimg(2, &[head]);

    let mdat = if alpha_chain {
        assert!(chain_edges > 0);
        let (color_leaf, alpha_head) = (head + 1, head + 2);
        b.grid(head, true, &[1, 0x82, 0x83, 4]);
        b.dimg(head, &[color_leaf]);
        b.av01(color_leaf, &[1, 0x82, 0x83, 4], true, 0, c_len);
        b.grid(alpha_head, true, &[0x82, 0x85, 8]);
        b.auxl(alpha_head, head);
        b.dimg(alpha_head, &[alpha_head + 1]);
        let alpha_leaf = b.chain(alpha_head + 1, chain_edges - 1, true, &[0x82, 8]);
        b.av01(alpha_leaf, &[0x86, 0x87, 8], true, c_len, m_len);
        [COLOR_64X64_420_OBUS, MONO_512X512_OBUS].concat()
    } else {
        let leaf = b.chain(head, chain_edges, true, &[1, 0x82, 4]);
        b.av01(leaf, &[1, 0x82, 0x83, 4], true, 0, c_len);
        COLOR_64X64_420_OBUS.to_vec()
    };
    let idat = [GRID_64X64_IDAT.as_slice(), &IOVL_2].concat();
    b.finish(1, &alpha_avif_ipco(), &idat, &mdat)
}

#[cfg(feature = "heif")]
#[test]
fn heif_excessive_derived_depth_fails_closed() {
    let assert_depth_err = |err: image::ImageError, ctx: &str| {
        assert!(
            err.to_string().contains("maximum nesting depth"),
            "{ctx}: {err}"
        );
        assert_client_image_error(MediaConnectorError::Image(err), ctx);
    };
    heif::read_header_info(&build_deep_derived_avif(16)).expect("depth 16 fits MAX_DERIVED_DEPTH");
    let too_deep = build_deep_derived_avif(17);
    for err in [
        heif::read_header_info(&too_deep).expect_err("depth 17 header"),
        heif::decode_into_pool(&too_deep).expect_err("depth 17 decode"),
    ] {
        assert_depth_err(err, "depth");
    }

    // Shared subtree depth must fail closed regardless of whether shallow or deep ref is visited first.
    for alpha in [false, true] {
        for wrapper_first in [false, true] {
            heif::read_header_info(&build_shared_depth_avif(14, wrapper_first, alpha))
                .expect("shared chain within MAX_DERIVED_DEPTH must pass in both orders");
            let err = heif::read_header_info(&build_shared_depth_avif(15, wrapper_first, alpha))
                .expect_err("shared chain exceeding MAX_DERIVED_DEPTH must fail in both orders");
            assert_depth_err(err, "shared excessive depth");
        }
    }
}

#[cfg(feature = "heif")]
#[test]
fn heif_iovl_accounts_for_child_color_conversion_peak() {
    let (_, has_av1) = available_codecs();
    let canvas_plane = heif::libheif_plane_alloc_bytes(64, 64, 1);
    let child_mono = heif::libheif_plane_alloc_bytes(512, 512, 1);
    let (color_len, mono_len) = (
        COLOR_64X64_420_OBUS.len() as u32,
        MONO_512X512_OBUS.len() as u32,
    );

    let mut single = AvifBuilder::default();
    let iovl_1 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x40, 0, 0x40, 0, 0, 0, 0];
    single.iovl(1, &[1, 0x82], 0, iovl_1.len() as u32);
    single.av01(2, &[0x86, 0x87, 8], true, 0, mono_len);
    single.dimg(1, &[2]);
    let single_container = single.finish(1, &alpha_avif_ipco(), &iovl_1, MONO_512X512_OBUS);
    let single_est = heif::test_peak_estimate(&single_container).expect("opaque iovl header");
    assert!(single_est.pixel_decode_bytes >= canvas_plane * 3 + child_mono * 7);

    // An alpha-bearing child converts through 4-channel RGB(A) alongside the 3-plane overlay canvas.
    let mut mixed = AvifBuilder::default();
    mixed.iovl(1, &[1, 0x82], 0, IOVL_2.len() as u32);
    mixed.av01(2, &[1, 0x82, 0x83, 4], true, 0, color_len);
    mixed.av01(3, &[0x86, 0x87, 8], true, color_len, mono_len);
    mixed.av01(4, &[0x85, 0x86, 0x87, 8], true, color_len, mono_len);
    mixed.dimg(1, &[2, 3]);
    mixed.auxl(4, 3);
    let mixed_container = mixed.finish(
        1,
        &alpha_avif_ipco(),
        &IOVL_2,
        &[COLOR_64X64_420_OBUS, MONO_512X512_OBUS].concat(),
    );
    let mixed_est = heif::test_peak_estimate(&mixed_container).expect("mixed alpha iovl header");
    assert!(mixed_est.pixel_decode_bytes >= canvas_plane * 3 + child_mono * 10);

    if has_av1 {
        for (container, peak, label) in [
            (&single_container, single_est.peak_bytes(), "opaque iovl"),
            (&mixed_container, mixed_est.peak_bytes(), "mixed alpha iovl"),
        ] {
            let decoded = decode_capped(container, peak).unwrap_or_else(|e| panic!("{label}: {e}"));
            assert_eq!((decoded.width(), decoded.height()), (64, 64), "{label}");
        }
    }
}

#[cfg(feature = "heif")]
#[test]
fn heif_short_meta_and_raw_icc_preopen_reservation() {
    let ftyp = isobmff_box(*b"ftyp", b"heic\0\0\0\0heicmiaf");
    for payload in [b"".as_slice(), &[0, 0]] {
        let c = [ftyp.as_slice(), &isobmff_box(*b"meta", payload)].concat();
        assert_eq!(heif::pre_open_scratch_bytes(&c), (0, 0));
        assert_client_image_error(
            read_keep_alpha(&c, &|_| Ok(()), None).unwrap_err(),
            "short meta",
        );
    }

    // Raw ICC `prof` allocates two live buffers during header open (`nclx.cc:427-432`) whether in
    // `ipco` or directly under `meta`, and accepted inline fetches must not double-charge it.
    let prof_box = isobmff_box(*b"colr", &[b"prof".as_slice(), &vec![0u8; 4096]].concat());
    let build_prof = |props: &[u8], ipco: &[u8], extra: &[u8]| {
        let mut b = AvifBuilder::default();
        b.av01(1, props, false, 0, COLOR_64X64_420_OBUS.len() as u32);
        b.finish_with_extra_meta(1, ipco, &GRID_64X64_IDAT, COLOR_64X64_420_OBUS, extra)
    };
    let base_ipco = base_avif_64x64_ipco();
    let base_meta = |extra: &[u8]| build_prof(&[1, 0x82, 0x83, 4], &base_ipco, extra);
    let in_ipco = build_prof(
        &[1, 0x82, 0x83, 4, 5],
        &[base_ipco.clone(), prof_box.clone()].concat(),
        &[],
    );
    let in_meta = base_meta(&prof_box);

    for (label, c) in [("ipco", &in_ipco), ("direct meta", &in_meta)] {
        let (derived, icc) = heif::pre_open_scratch_bytes(c);
        assert_eq!((derived, icc), (0, 4096 * 2), "{label}");
        let pre = c.len() + icc;
        let log = ChargeLog::default();
        let err = read_keep_alpha(c, &log.reserve(Some(pre - 1)), None).expect_err("below ICC");
        assert_budget_exhausted(err, label);
        assert_eq!(log.charges(), [pre], "{label}");

        let info = heif::read_header_info(c).expect("prof AVIF header");
        let ok = ChargeLog::default();
        read_keep_alpha(c, &ok.reserve(None), Some((c.len(), 0))).expect(label);
        let rem = info.peak_decode_bytes.saturating_sub(pre);
        assert_eq!(ok.charges(), [c.len() + pre, rem], "{label}");
        assert_eq!(
            ok.total(),
            c.len() + pre.max(info.peak_decode_bytes),
            "{label}"
        );
    }

    // Multi-`meta` + `moov`, `size==1/large_size==0`, short skipped prefix, and `VisualSampleEntry` desync.
    let f = ftyp.as_slice();
    let meta_direct = full_box0(*b"meta", &prof_box);
    let av01 = isobmff_box(*b"av01", &[&[0u8; 78], prof_box.as_slice()].concat());
    let stsd = full_box0(*b"stsd", &[&1u32.to_be_bytes()[..], &av01].concat());
    let moov = [b"stbl", b"minf", b"mdia", b"trak", b"moov"]
        .into_iter()
        .fold(stsd, |inner, tag| isobmff_box(*tag, &inner));
    let multi = [f, &[0, 0, 0, 4], &meta_direct, &meta_direct, &moov].concat();
    assert_eq!(heif::pre_open_scratch_bytes(&multi), (0, 4096 * 6));

    let large0 = [
        f,
        &1u32.to_be_bytes(),
        b"meta",
        &0u64.to_be_bytes(),
        &[0; 4],
        &prof_box,
    ]
    .concat();
    assert_eq!(heif::pre_open_scratch_bytes(&large0), (0, 4096 * 2));

    // `av01` with `compressorname[0] > 31` desyncs `libheif`'s stream cursor; fail closed.
    let mut bad_av01 = vec![0u8; 78];
    bad_av01[42] = 64;
    let bad_av01_box = isobmff_box(*b"av01", &bad_av01);
    let desync = base_meta(&bad_av01_box);
    assert!(heif::pre_open_scratch_bytes(&desync).1 >= bad_av01_box.len() * 2);
    assert!(heif::read_header_info(&desync)
        .expect_err("malformed sample entry must fail closed")
        .to_string()
        .contains("malformed sample entry"));

    // Retained `Box_other` payload inside `meta` is carried into both decode and copy phases.
    let base_est = heif::test_peak_estimate(&base_meta(&[])).unwrap();
    let junk_box = isobmff_box(*b"junk", &vec![0u8; 65_536]);
    let junk_est = heif::test_peak_estimate(&base_meta(&junk_box)).expect("meta Box_other header");
    assert!(junk_est.copy_phase_bytes - base_est.copy_phase_bytes >= junk_box.len() * 2);
    assert!(junk_est.native_decode_bytes - base_est.native_decode_bytes >= junk_box.len() * 4);

    // Compact `mif3` (`mini` box without `meta`) reserves `mini` + container header scratch separately.
    let mif3 = SAMPLE_MIF3_COMPACT;
    let (mini_derived, mini_scratch) = heif::pre_open_scratch_bytes(mif3);
    assert!(mini_derived == 0 && mini_scratch > 0);
    let mini_pre = mif3.len() * 2 + mini_scratch;
    let mini_log = ChargeLog::default();
    let r = mini_log.reserve(Some(mini_pre - 1));
    let err = read_keep_alpha(mif3, &r, Some((mif3.len(), 0))).expect_err("compact mini");
    assert_budget_exhausted(err, "compact mini");
    assert_eq!(mini_log.charges(), [mini_pre]);
}

#[cfg(not(feature = "heif"))]
#[test]
fn without_heif_feature_heic_heif_and_avif_return_client_image_error() {
    let heif = sample_heif();
    for (label, bytes) in [
        ("heic", SAMPLE_HEIC),
        ("heif", heif.as_slice()),
        ("avif", SAMPLE_AVIF),
    ] {
        assert_client_image_error(
            decode_inline(bytes.to_vec()).expect_err("heif disabled"),
            label,
        );
    }
}
