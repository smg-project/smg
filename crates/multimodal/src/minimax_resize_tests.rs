#![allow(clippy::unwrap_used, clippy::expect_used)]
use super::*;
use crate::{test_support::http_client_builder, ImageDetail, ImageSource};
#[test]
fn aligned_sizes_match_the_model_processor() {
    for ((w, h, cap), expected) in [
        ((1, 1, 2016), (168, 168)),
        ((500, 400, 2016), (504, 420)),
        ((512, 512, 2016), (532, 532)),
        ((2000, 2000, 2016), (2016, 2016)),
        ((2000, 1334, 2016), (2016, 1344)),
        ((4284, 5712, 2016), (1512, 2016)),
        ((224, 112, 2016), (336, 168)),
        ((167, 168, 2016), (168, 196)),
        // 153 * (168.0 / 153) lands above 168: one grid step more.
        ((153, 153, 2016), (196, 196)),
        ((1000, 50, 2016), (2016, 112)),
        ((50, 1000, 1000), (56, 980)),
        ((1000, 500, 1000), (980, 504)),
        ((1000, 500, 1009), (1008, 504)),
        // 2016 * 2016 / 2044 = 1988.38 is cut to 1988, on the grid already.
        ((2017, 2016, 2016), (2016, 1988)),
        ((3600, 3600, 3600), (3584, 3584)),
        ((33600, 168, 140), (140, 28)),
        ((100, 100, 27), (28, 28)),
    ] {
        assert_eq!(
            dimensions(w, h, cap).unwrap(),
            expected,
            "{w}x{h} cap {cap}"
        );
    }
    assert!(dimensions(0, 112, 1000).is_err());
    assert!(dimensions(112, 0, 1000).is_err());
    assert!(dimensions(u32::MAX, 1, u32::MAX).is_err());
    let error = dimensions(100, 100, 0).unwrap_err();
    assert_eq!(
        error.to_string(),
        "image max_long_side_pixel must be positive, got 0"
    );
    assert_eq!(error.code(), crate::MediaErrorCode::InvalidRequest);
}

#[test]
fn processor_does_not_repeat_resize_or_shrink_to_legacy_area_budget() {
    use crate::vision::{processors::minimax_m3::MiniMaxM3VisionProcessor, VisionPreProcessor};
    let mut config = crate::PreProcessorConfig::default();
    config
        .extra
        .insert(RESIZED_KEY.into(), serde_json::json!(true));
    let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(&config).unwrap();
    for (w, h) in [(1008, 56), (1008, 1008)] {
        let image = DynamicImage::new_rgb8(w, h);
        let output = processor.preprocess(&[&image]).unwrap();
        assert_eq!(
            output.feature_token_counts,
            vec![(w as usize / 28) * (h as usize / 28)]
        );
        assert_eq!(
            processor.calculate_num_tokens(w, h).unwrap(),
            (w as usize / 28) * (h as usize / 28)
        );
    }
}

#[test]
fn a_planned_size_stays_within_the_processors_aspect_limit() {
    use crate::vision::{processors::minimax_m3::MiniMaxM3VisionProcessor, VisionPreProcessor};
    let mut config = crate::PreProcessorConfig::default();
    config
        .extra
        .insert(RESIZED_KEY.into(), serde_json::json!(true));
    let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(&config).unwrap();
    for ((w, h, cap), planned) in [
        ((5572, 28, 5640), (22_288, 112)),
        ((28, 5572, 5640), (112, 22_288)),
        ((4095, 21, 5628), (21_840, 112)),
        ((5600, 28, 5600), (5600, 28)),
    ] {
        let size = image(encoded(w, h), cap).unwrap().size();
        assert_eq!((size.width, size.height), planned, "{w}x{h} cap {cap}");
        let output = processor
            .preprocess(&[&DynamicImage::new_rgb8(size.width, size.height)])
            .unwrap_or_else(|err| panic!("{w}x{h} cap {cap}: {err}"));
        assert_eq!(
            output.feature_token_counts,
            vec![(size.width as usize / 28) * (size.height as usize / 28)]
        );
    }
    let size = image(encoded(1, 499), 2016).unwrap().size();
    assert_eq!((size.width, size.height), (112, 55_888));
    assert!(processor.calculate_num_tokens(112, 55_888).is_err());
}

fn encoded(w: u32, h: u32) -> Arc<ImageFrame> {
    let mut bytes = std::io::Cursor::new(Vec::new());
    DynamicImage::new_rgb8(w, h)
        .write_to(&mut bytes, image::ImageFormat::Png)
        .unwrap();
    Arc::new(ImageFrame::encoded(
        bytes.into_inner().into(),
        ImageDetail::Auto,
        ImageSource::InlineBytes,
        "source".into(),
        ImageSize::new(w, h),
        None,
    ))
}

#[test]
fn lazy_pixels_match_header_and_cache_identity() {
    let original = encoded(2000, 100);
    let resized = image(original.clone(), 1000).unwrap();
    assert_eq!(resized.size(), ImageSize::new(980, 56));
    assert_eq!(
        (
            resized.image().unwrap().width(),
            resized.image().unwrap().height()
        ),
        (980, 56)
    );
    assert_ne!(resized.hash, original.hash);
    assert_eq!(resized.hash, image(original, 1007).unwrap().hash);
}

#[test]
fn rejects_image_budget_before_decoding_pixels() {
    let frame = Arc::new(ImageFrame::encoded(
        bytes::Bytes::new(),
        ImageDetail::Auto,
        ImageSource::InlineBytes,
        "source".into(),
        ImageSize::new(4000, 4000),
        None,
    ));
    assert!(matches!(
        image(frame, 4000),
        Err(MediaConnectorError::PixelBudgetExceeded {
            modality: "image",
            ..
        })
    ));
    assert!(budget(IMAGE_MAX_TOTAL_PIXELS, IMAGE_MAX_TOTAL_PIXELS, "image").is_ok());
}

#[test]
fn geometry_matrix_and_ties_obey_the_source_contract() {
    let round_grid = |side: u64, numerator: u64, denominator: u64| {
        let n = side * numerator;
        let d = denominator * 28;
        let q = n / d;
        let r = n % d;
        let rounded = q + u64::from(r * 2 > d || (r * 2 == d && q % 2 == 1));
        (rounded.max(1) * 28) as u32
    };
    const SIDES: [u32; 17] = [
        1, 27, 28, 42, 70, 111, 112, 113, 167, 168, 999, 1000, 1008, 1125, 2067, 3584, 8192,
    ];
    let mut nearest = 0;
    for w in SIDES {
        for h in SIDES {
            // 3654 and 3682 are half-grid ties over the budget: one rounds
            // down to an even cell count, one up.
            for cap in [
                1, 27, 112, 150, 999, 1000, 1008, 1022, 2016, 2030, 3584, 3640, 3654, 3682, 4004,
                8192,
            ] {
                let sides = dimensions(w, h, cap).unwrap();
                let (aw, ah) = aligned(w, h, cap);
                if u64::from(aw) * u64::from(ah) <= IMAGE_MAX_TOTAL_PIXELS
                    && w.max(h) <= 200 * w.min(h)
                    && aw.max(ah) <= 200 * aw.min(ah)
                {
                    assert_eq!(sides, (aw, ah), "{w}x{h}/{cap}");
                    let limit = (cap - cap % 28).max(28);
                    for side in [sides.0, sides.1] {
                        assert!(
                            side % 28 == 0 && (28..=limit).contains(&side),
                            "{w}x{h}/{cap}: {sides:?}"
                        );
                    }
                    continue;
                }
                let (num, den) = if w.max(h) > cap {
                    (cap, w.max(h))
                } else if w.min(h) < 112 {
                    (112, w.min(h))
                } else {
                    (1, 1)
                };
                let expected = (
                    round_grid(w.into(), num.into(), den.into()),
                    round_grid(h.into(), num.into(), den.into()),
                );
                assert_eq!(sides, expected, "{w}x{h}/{cap}");
                nearest += 1;
            }
        }
    }
    // 288 sources are over the aspect limit; nine sizes pass the budget.
    assert_eq!(nearest, 297);
}

#[tokio::test]
async fn encoded_pixels_match_direct_resize_after_transparency() {
    use image::{ImageFormat, Rgba, RgbaImage};

    use crate::{
        ImageFetchConfig, MediaConnector, MediaConnectorConfig, MediaSource, TransparencyPolicy,
    };
    let connector =
        MediaConnector::new(http_client_builder(), MediaConnectorConfig::default()).unwrap();
    for format in [ImageFormat::Png, ImageFormat::WebP, ImageFormat::Jpeg] {
        let pixels = DynamicImage::ImageRgba8(RgbaImage::from_fn(400, 50, |x, y| {
            Rgba([x as u8, y as u8, 70, (x + y) as u8])
        }));
        let pixels = if format == ImageFormat::Jpeg {
            DynamicImage::ImageRgb8(pixels.to_rgb8())
        } else {
            pixels
        };
        let mut bytes = std::io::Cursor::new(Vec::new());
        pixels.write_to(&mut bytes, format).unwrap();
        for transparency in [
            TransparencyPolicy::KeepAlpha,
            TransparencyPolicy::CompositeOverWhite,
            TransparencyPolicy::DropAlpha,
        ] {
            let original = connector
                .fetch_image(
                    MediaSource::InlineBytes(bytes.get_ref().clone()),
                    ImageFetchConfig {
                        transparency,
                        ..Default::default()
                    },
                )
                .await
                .unwrap();
            for cap in [301, 1000] {
                let (w, h) = dimensions(400, 50, cap).unwrap();
                let expected = resize_image(original.image().unwrap().clone(), w, h);
                let actual = image(original.clone(), cap).unwrap();
                assert_eq!(actual.image().unwrap().as_bytes(), expected.as_bytes());
                assert_eq!(actual.transparency(), transparency);
                let decoded = actual.image().unwrap();
                assert_eq!(
                    decoded.color().has_alpha(),
                    original.image().unwrap().color().has_alpha()
                );
                let rgb_reference = resize_bicubic_torch_aa(original.image().unwrap(), w, h);
                assert_eq!(decoded.to_rgb8(), rgb_reference.to_rgb8());
                if decoded.color().has_alpha() {
                    assert!(decoded.to_rgba8().pixels().any(|p| p[3] != 255));
                }
            }
        }
    }
}

#[tokio::test]
async fn tracker_deduplicates_without_confusing_effective_sizes() {
    use base64::{engine::general_purpose::STANDARD, Engine};

    use crate::{
        AsyncMultiModalTracker, MediaConnector, MediaConnectorConfig, MediaContentPart, Modality,
        TrackedMedia,
    };
    let connector = Arc::new(
        MediaConnector::new(http_client_builder(), MediaConnectorConfig::default()).unwrap(),
    );
    let source = encoded(2000, 100);
    let url = format!(
        "data:image/png;base64,{}",
        STANDARD.encode(&source.raw_bytes)
    );
    let mut tracker = AsyncMultiModalTracker::new(connector).with_minimax_image_resize(true);
    for cap in [1000, 1000, 1007, 2016] {
        tracker
            .push_part(MediaContentPart::ImageUrl {
                url: url.clone().into(),
                detail: None,
                uuid: None,
                max_long_side_pixel: Some(cap),
            })
            .unwrap();
    }
    let mut result = tracker.finalize().await.unwrap();
    let frames: Vec<_> = result
        .data
        .remove(&Modality::Image)
        .unwrap()
        .into_iter()
        .map(|m| match m {
            TrackedMedia::Image(f) => f,
            _ => panic!("image expected"),
        })
        .collect();
    assert!(Arc::ptr_eq(&frames[0], &frames[1]));
    assert_eq!(frames[0].hash, frames[2].hash);
    assert_ne!(frames[0].hash, frames[3].hash);
    assert_eq!(frames[0].size(), ImageSize::new(980, 56));
    assert_eq!(frames[3].size(), ImageSize::new(2016, 112));
}

#[test]
fn source_policy_rejects_an_incompatible_processor_grid() {
    use crate::vision::processors::MiniMaxM3VisionProcessor;
    let mut config = crate::PreProcessorConfig::from_json(r#"{"patch_size":16}"#).unwrap();
    assert!(MiniMaxM3VisionProcessor::from_preprocessor_config(&config).is_ok());
    config.extra.insert(RESIZED_KEY.into(), true.into());
    assert!(MiniMaxM3VisionProcessor::from_preprocessor_config(&config).is_err());
}

#[test]
fn image_budget_boundary_needs_no_decode() {
    for ((w, h, cap), planned) in [
        ((3584, 3584, 3584), Some((3584, 3584))),
        ((3612, 3612, 3612), None),
        ((3600, 3600, 3600), Some((3584, 3584))),
        ((3590, 3590, 4000), Some((3584, 3584))),
        ((3557, 3656, 3640), Some((3528, 3640))),
        ((1, 499, 100_000), Some((112, 55_888))),
    ] {
        let frame = Arc::new(ImageFrame::encoded(
            bytes::Bytes::new(),
            ImageDetail::Auto,
            ImageSource::InlineBytes,
            "boundary".into(),
            ImageSize::new(w, h),
            None,
        ));
        assert_eq!(
            image(frame, cap).ok().map(|frame| frame.size()),
            planned.map(|(w, h)| ImageSize::new(w, h)),
            "{w}x{h} cap {cap}"
        );
    }
}

#[test]
fn sglang_day0_geometry_and_cache_identity() {
    for ((w, h, cap), expected) in [
        ((1000, 50, 2016), (2016, 112)),
        ((320, 240, 756), (308, 252)),
        ((56, 56, 2016), (112, 112)),
        ((1024, 1024, 2016), (1036, 1036)),
    ] {
        assert_eq!(sglang_dimensions(w, h, cap).unwrap(), expected);
    }
    for cap in [0, 56, 1000, 3612] {
        assert!(sglang_dimensions(512, 512, cap).is_err());
    }
    assert!(sglang_dimensions(201, 1, 2016).is_err());
    let frame = encoded(1008, 1008);
    let vllm = image(frame.clone(), 2016).unwrap();
    let sglang = image_for_runtime(frame, 2016, true).unwrap();
    assert_eq!(vllm.size(), sglang.size());
    assert_ne!(vllm.hash, sglang.hash);
}

#[test]
fn vllm_source_contract_is_unchanged_by_sglang_opt_in() {
    let frame = encoded(1000, 50);
    let resized = image(frame.clone(), 1000).unwrap();
    assert_eq!(resized.size(), ImageSize::new(980, 56));
    let mut hash = blake3::Hasher::new();
    hash.update(b"minimax-m3-source-resize-v1");
    hash.update(frame.hash.as_bytes());
    hash.update(&980u32.to_le_bytes());
    hash.update(&56u32.to_le_bytes());
    assert_eq!(resized.hash, hash.finalize().to_hex().to_string());
    assert_eq!(
        resized.image().unwrap().to_rgb8(),
        resize_image(frame.image().unwrap().clone(), 980, 56).to_rgb8()
    );
    let error = sglang_dimensions(512, 512, 1000).unwrap_err();
    assert!(error
        .to_string()
        .contains("multiple of 28 within 112..=3584"));
}

#[test]
fn a_resized_frame_returns_the_decoders_buffer() {
    static MINE: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
    buffer_pool::with_pool(&MINE, || {
        let pooled = |pixels: &[u8]| {
            let mut buffer = buffer_pool::take(pixels.len());
            buffer.copy_from_slice(pixels);
            buffer
        };
        let rgb = DynamicImage::ImageRgb8(image::RgbImage::from_fn(320, 320, |x, y| {
            image::Rgb([x as u8, y as u8, (x ^ y) as u8])
        }));
        let rgba = DynamicImage::ImageRgba8(image::RgbaImage::from_fn(320, 320, |x, y| {
            image::Rgba([x as u8, y as u8, (x ^ y) as u8, (x + y) as u8])
        }));
        let expected_rgb = resize_image(rgb.clone(), 160, 160);
        let expected_rgba = resize_image(rgba.clone(), 160, 160);
        assert_eq!(MINE.held(), 0);

        let frame = image::RgbImage::from_raw(320, 320, pooled(rgb.as_bytes())).unwrap();
        let resized = resize_image(DynamicImage::ImageRgb8(frame), 160, 160);
        assert!(resized.as_bytes() == expected_rgb.as_bytes());
        assert_eq!(MINE.held(), 512 << 10);

        let frame = image::RgbaImage::from_raw(320, 320, pooled(rgba.as_bytes())).unwrap();
        let resized = resize_image(DynamicImage::ImageRgba8(frame), 160, 160);
        assert!(resized.color().has_alpha());
        assert!(resized.as_bytes() == expected_rgba.as_bytes());
        assert_eq!(MINE.held(), 512 << 10);

        let frame = image::RgbImage::from_raw(320, 320, pooled(rgb.as_bytes())).unwrap();
        let same = resize_image(DynamicImage::ImageRgb8(frame), 320, 320);
        assert!(same.as_bytes() == rgb.as_bytes());
        assert_eq!(MINE.held(), 0);
    });
}

#[test]
fn a_clip_identity_carries_its_aligned_size() {
    let identity = |cap: Option<u32>| {
        let mut video = VideoClip::new(
            vec![DynamicImage::new_rgb8(816, 720); 2],
            bytes::Bytes::new(),
            crate::VideoSource::InlineBytes,
            "source".to_string(),
        );
        clip(&mut video, cap);
        video.hash
    };
    assert_ne!(identity(None), "source");
    assert_ne!(identity(None), identity(Some(1008)));
    assert_eq!(identity(None), identity(Some(672)));
    assert_eq!(identity(Some(1008)), identity(Some(2016)));
    let frame = crate::types::DecodedRgbFrame {
        width: 816,
        height: 720,
        offset: 0,
        len: 816 * 720 * 3,
    };
    let mut shared = VideoClip::new_rgb(
        crate::types::DecodedRgbVideo::new(vec![0; frame.len].into(), vec![frame]),
        bytes::Bytes::new(),
        crate::VideoSource::InlineBytes,
        "source".to_string(),
    );
    clip(&mut shared, None);
    assert_eq!(shared.hash, identity(None));
}

#[test]
fn a_requests_size_words_give_each_modality_its_long_side() {
    for (detail, cap, image, video) in [
        (None, None, None, None),
        (Some("auto"), None, None, None),
        (Some("default"), None, None, None),
        (Some(""), None, None, None),
        (Some("low"), None, Some(672), Some(504)),
        (Some("high"), None, Some(3584), Some(1288)),
        (None, Some(1008), Some(1008), Some(1008)),
        (Some("low"), Some(1008), Some(1008), Some(1008)),
        (Some("low"), Some(2016), Some(672), Some(2016)),
        (Some("high"), Some(672), Some(672), Some(1288)),
        (None, Some(2016), None, Some(2016)),
        (None, Some(672), Some(672), None),
        (None, Some(1000), Some(1000), Some(980)),
        (None, Some(690), Some(690), None),
        (None, Some(0), None, None),
        (None, Some(27), None, None),
        (None, Some(140), Some(140), None),
        (None, Some(3612), None, None),
        (None, Some(u32::MAX), None, None),
        (Some("LOW"), Some(1008), None, None),
        (Some("medium"), None, None, None),
    ] {
        assert_eq!(
            request_long_sides(detail, cap),
            (image, video),
            "{detail:?} {cap:?}"
        );
    }
}

#[test]
fn per_item_detail_tiers_and_parse_match_minimax_rules() {
    assert_eq!(ImageDetail::parse("auto"), Some(ImageDetail::Auto));
    assert_eq!(ImageDetail::parse("default"), Some(ImageDetail::Auto));
    assert_eq!(ImageDetail::parse("DEFAULT"), Some(ImageDetail::Auto));
    assert_eq!(ImageDetail::parse("low"), Some(ImageDetail::Low));
    assert_eq!(ImageDetail::parse("HIGH"), Some(ImageDetail::High));
    assert_eq!(ImageDetail::parse("original"), Some(ImageDetail::Auto));
    assert_eq!(ImageDetail::parse("ORIGINAL"), Some(ImageDetail::Auto));
    assert_eq!(ImageDetail::parse("medium"), None);

    assert_eq!(image_detail_long_side(ImageDetail::Low), 672);
    assert_eq!(image_detail_long_side(ImageDetail::Auto), 2016);
    assert_eq!(image_detail_long_side(ImageDetail::High), 3584);

    assert_eq!(video_detail_long_side(ImageDetail::Low), 504);
    assert_eq!(video_detail_long_side(ImageDetail::Auto), 672);
    assert_eq!(video_detail_long_side(ImageDetail::High), 1288);

    assert_eq!(video_detail_long_side_override(ImageDetail::Low), Some(504));
    assert_eq!(video_detail_long_side_override(ImageDetail::Auto), None);
    assert_eq!(
        video_detail_long_side_override(ImageDetail::High),
        Some(1288)
    );
}

#[test]
fn video_pixel_budget_uses_temporal_patch_divisor_and_rejects_excess() {
    assert!(check_video_pixel_budget(896, 672, 1000).is_ok());
    // 1001 and 1002 frames both require 501 temporal pairs (301,658,112 > 301,056,000).
    for frames in [1001, 1002] {
        assert!(
            matches!(
                check_video_pixel_budget(896, 672, frames),
                Err(MediaConnectorError::PixelBudgetExceeded {
                    modality: "video",
                    pixels: 301_658_112,
                    limit: VIDEO_MAX_TOTAL_PIXELS,
                })
            ),
            "frames={frames}"
        );
    }
    // Single-frame clip counts as one temporal group, not zero.
    assert!(check_video_pixel_budget(672, 392, 1).is_ok());
    assert!(check_video_pixel_budget(672, 392, 2280).is_ok());
    assert!(check_video_pixel_budget(1288, 728, 600).is_ok());
    assert!(check_video_pixel_budget(1288, 728, 644).is_err());

    let frame = crate::types::DecodedRgbFrame {
        width: 1288,
        height: 1288,
        offset: 0,
        len: 0,
    };
    let mut clip_over_default = VideoClip::new_rgb(
        crate::types::DecodedRgbVideo::new(bytes::Bytes::new(), vec![frame; 364]),
        bytes::Bytes::new(),
        crate::VideoSource::InlineBytes,
        "over".to_string(),
    );
    clip(&mut clip_over_default, Some(1288));
    assert_ne!(clip_over_default.hash, "over");
}

#[tokio::test]
async fn tracker_applies_per_image_detail_tiers_for_minimax() {
    use base64::{engine::general_purpose::STANDARD, Engine};

    use crate::{
        AsyncMultiModalTracker, MediaConnector, MediaConnectorConfig, MediaContentPart, Modality,
        TrackedMedia,
    };

    let connector = Arc::new(
        MediaConnector::new(http_client_builder(), MediaConnectorConfig::default()).unwrap(),
    );
    let source = encoded(4000, 2000);
    let url = format!(
        "data:image/png;base64,{}",
        STANDARD.encode(&source.raw_bytes)
    );

    for sglang in [false, true] {
        let mut tracker = AsyncMultiModalTracker::new(Arc::clone(&connector))
            .with_minimax_image_resize(!sglang)
            .with_minimax_sglang_resize(sglang);
        for (detail, cap) in [
            (Some(ImageDetail::Low), None),
            (Some(ImageDetail::Auto), None),
            (Some(ImageDetail::High), None),
            (Some(ImageDetail::High), Some(1008)),
        ] {
            tracker
                .push_part(MediaContentPart::ImageUrl {
                    url: url.clone().into(),
                    detail,
                    uuid: None,
                    max_long_side_pixel: cap,
                })
                .unwrap();
        }
        let mut result = tracker.finalize().await.unwrap();
        let frames: Vec<_> = result
            .data
            .remove(&Modality::Image)
            .unwrap()
            .into_iter()
            .map(|m| match m {
                TrackedMedia::Image(f) => f,
                _ => panic!("image expected"),
            })
            .collect();
        assert_eq!(frames[0].size().width, 672, "sglang={sglang} low");
        assert_eq!(frames[1].size().width, 2016, "sglang={sglang} auto");
        assert_eq!(frames[2].size().width, 3584, "sglang={sglang} high");
        assert_eq!(frames[3].size().width, 1008, "sglang={sglang} explicit cap");
        assert_ne!(frames[0].hash, frames[1].hash);
        assert_ne!(frames[1].hash, frames[2].hash);
        assert_ne!(frames[2].hash, frames[3].hash);
    }
}

#[test]
fn unchanged_minimax_frames_keep_zero_copy_wire_bytes() {
    for sglang in [false, true] {
        let aligned = encoded(1008, 1008);
        let kept = image_for_runtime(Arc::clone(&aligned), 2016, sglang).expect("aligned");
        assert!(!kept.is_resized(), "sglang={sglang}");
        assert_eq!(
            kept.resized_wire_bytes().expect("wire").as_ptr(),
            aligned.raw_bytes.as_ptr(),
            "sglang={sglang}"
        );

        let large = encoded(4000, 2000);
        let shrunk = image_for_runtime(Arc::clone(&large), 672, sglang).expect("shrunk");
        assert!(shrunk.is_resized(), "sglang={sglang}");
        let wire = shrunk.resized_wire_bytes().expect("shrunk wire");
        assert_ne!(wire.as_ptr(), large.raw_bytes.as_ptr(), "sglang={sglang}");
        let decoded = image::load_from_memory(&wire).expect("decode shrunk wire");
        assert_eq!(
            (decoded.width(), decoded.height()),
            (shrunk.size().width, shrunk.size().height),
            "sglang={sglang}"
        );
        assert_eq!(decoded.width(), 672, "sglang={sglang}");
    }
}
