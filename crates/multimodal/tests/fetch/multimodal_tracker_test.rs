use std::{path::PathBuf, sync::Arc, time::Duration};

use base64::{engine::general_purpose::STANDARD as BASE64_STANDARD, Engine};
use llm_multimodal::{
    audio::{InklingAudioProcessor, Qwen3AudioProcessor},
    AsyncMultiModalTracker, AudioDecodeLimits, AudioPreProcessor, AudioSource, ImageFetchConfig,
    ImageSource, MediaConnector, MediaConnectorConfig, MediaConnectorError, MediaContentPart,
    MediaErrorCode, MediaSource, Modality, TransformError,
};
use tempfile::tempdir;

use crate::common;

const TINY_PNG_BASE64: &str =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNgYAAAAAMAASsJTYQAAAAASUVORK5CYII=";

#[expect(
    clippy::expect_used,
    reason = "test helper: panic on failure is intentional"
)]
fn tiny_png_bytes() -> Vec<u8> {
    BASE64_STANDARD
        .decode(TINY_PNG_BASE64)
        .expect("decode tiny png fixture")
}

fn wav_i16_mono(sample_rate: u32, samples: &[i16]) -> Vec<u8> {
    let data_bytes = samples.len() as u32 * 2;
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16_u32.to_le_bytes());
    bytes.extend_from_slice(&1_u16.to_le_bytes());
    bytes.extend_from_slice(&1_u16.to_le_bytes());
    bytes.extend_from_slice(&sample_rate.to_le_bytes());
    bytes.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    bytes.extend_from_slice(&2_u16.to_le_bytes());
    bytes.extend_from_slice(&16_u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_bytes.to_le_bytes());
    for sample in samples {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    bytes
}

#[expect(
    clippy::expect_used,
    reason = "test helper: panic on failure is intentional"
)]
fn test_connector(allowed_path: Option<PathBuf>) -> MediaConnector {
    let client = common::http_client_builder()
        .timeout(Duration::from_secs(5))
        .no_proxy();
    MediaConnector::new(
        client,
        MediaConnectorConfig {
            allowed_domains: None,
            allow_private_hosts: false,
            allowed_local_media_path: allowed_path,
            image_fetch_timeout: Duration::from_secs(5),
            audio_fetch_timeout: Duration::from_secs(5),
            video_fetch_timeout: Duration::from_secs(5),
            ..MediaConnectorConfig::default()
        },
    )
    .expect("media connector")
}

#[tokio::test]
async fn fetch_image_from_inline_bytes() {
    let connector = test_connector(None);
    let bytes = tiny_png_bytes();
    let frame = connector
        .fetch_image(
            MediaSource::InlineBytes(bytes.clone()),
            ImageFetchConfig::default(),
        )
        .await
        .expect("inline image");
    assert_eq!(frame.size().width, 1);
    assert_eq!(frame.size().height, 1);
    assert_eq!(frame.raw_bytes(), bytes.as_slice());
}

#[tokio::test]
async fn fetch_image_from_data_url() {
    let connector = test_connector(None);
    let bytes = tiny_png_bytes();
    let data_url = format!(
        "data:image/png;base64,{}",
        BASE64_STANDARD.encode(bytes.clone())
    );

    let frame = connector
        .fetch_image(
            MediaSource::DataUrl(data_url.into()),
            ImageFetchConfig::default(),
        )
        .await
        .expect("data url");
    assert_eq!(frame.size().width, 1);
    assert_eq!(frame.raw_bytes(), bytes.as_slice());
}

#[tokio::test]
async fn fetch_image_from_file() {
    let tmp = tempdir().expect("tempdir");
    let allowed_root = std::fs::canonicalize(tmp.path()).expect("canonical tmp path");
    let file_path = allowed_root.join("tiny.png");
    std::fs::write(&file_path, tiny_png_bytes()).expect("write png");

    let connector = test_connector(Some(allowed_root));
    let frame = connector
        .fetch_image(
            MediaSource::File(file_path.clone()),
            ImageFetchConfig::default(),
        )
        .await
        .expect("file png");
    assert_eq!(frame.size().width, 1);
    let expected = std::fs::canonicalize(&file_path).expect("canonical path");
    match frame.source() {
        ImageSource::File { path } => assert_eq!(path, &expected),
        other => panic!("expected file source, got {other:?}"),
    }
}

#[tokio::test]
async fn fetch_audio_from_inline_bytes_decodes_samples() {
    let connector = test_connector(None);
    let bytes = wav_i16_mono(16_000, &[0, 16_384, -16_384]);
    let clip = connector
        .fetch_audio(MediaSource::InlineBytes(bytes.clone()))
        .await
        .expect("inline audio");

    assert_eq!(clip.raw_bytes(), bytes.as_slice());
    assert_eq!(clip.decoded().sample_rate, 16_000);
    assert_eq!(clip.decoded().samples.len(), 3);
    assert!(clip.decoded().samples[0].abs() < 1e-6);
    assert!((clip.decoded().samples[1] - 0.5).abs() < 1e-4);
    assert!((clip.decoded().samples[2] + 0.5).abs() < 1e-4);
    assert!(matches!(clip.source(), AudioSource::InlineBytes));
}

#[expect(
    clippy::expect_used,
    reason = "test helper: panic on failure is intentional"
)]
fn connector_with(config: MediaConnectorConfig) -> MediaConnector {
    MediaConnector::new(common::http_client_builder(), config).expect("media connector")
}

/// The per-item input caps are the connector's own: an image, a clip or a
/// video one byte over its modality's cap is refused naming the cap, from
/// inline bytes and from a data URL alike, fetched raw or decoded, and one at
/// the cap is fetched.
#[tokio::test]
async fn the_connector_holds_each_item_to_its_input_cap() {
    let png = tiny_png_bytes();
    let wav = wav_i16_mono(16_000, &[0, 16_384, -16_384]);
    let png_url = format!("data:image/png;base64,{}", BASE64_STANDARD.encode(&png));
    let wav_url = format!("data:audio/wav;base64,{}", BASE64_STANDARD.encode(&wav));

    let video = b"not a video, refused before any decoder runs".to_vec();
    let over = connector_with(MediaConnectorConfig {
        image_max_input_bytes: png.len() - 1,
        audio_max_input_bytes: wav.len() - 1,
        video_max_input_bytes: video.len() - 1,
        ..MediaConnectorConfig::default()
    });
    for source in [
        MediaSource::InlineBytes(png.clone()),
        MediaSource::DataUrl(png_url.clone().into()),
    ] {
        let error = over
            .fetch_image(source, ImageFetchConfig::default())
            .await
            .expect_err("an image over its cap");
        assert!(
            matches!(error, MediaConnectorError::PayloadTooLarge { media: "image", limit } if limit == png.len() - 1),
            "{error}"
        );
    }
    for source in [
        MediaSource::InlineBytes(wav.clone()),
        MediaSource::DataUrl(wav_url.clone().into()),
    ] {
        let error = over
            .fetch_audio(source)
            .await
            .expect_err("a clip over its cap");
        assert!(
            matches!(error, MediaConnectorError::PayloadTooLarge { media: "audio", limit } if limit == wav.len() - 1),
            "{error}"
        );
    }
    let raw = over
        .fetch_image_bytes(MediaSource::DataUrl(png_url.clone().into()))
        .await
        .expect_err("raw image bytes over the cap");
    assert!(
        matches!(
            raw,
            MediaConnectorError::PayloadTooLarge { media: "image", .. }
        ),
        "{raw}"
    );
    let error = over
        .fetch_video(MediaSource::InlineBytes(video), Default::default())
        .await
        .expect_err("a video over its cap");
    assert!(
        matches!(
            error,
            MediaConnectorError::PayloadTooLarge { media: "video", .. }
        ),
        "{error}"
    );

    let at = connector_with(MediaConnectorConfig {
        image_max_input_bytes: png.len(),
        audio_max_input_bytes: wav.len(),
        ..MediaConnectorConfig::default()
    });
    at.fetch_image(
        MediaSource::DataUrl(png_url.into()),
        ImageFetchConfig::default(),
    )
    .await
    .expect("an image at its cap");
    at.fetch_audio(MediaSource::DataUrl(wav_url.into()))
        .await
        .expect("a clip at its cap");
}

/// The audio decode caps are the connector's own: a clip that decodes past
/// the length cap or the decoded-size cap is refused as too large, and one
/// within it decodes.
#[tokio::test]
async fn the_connector_holds_a_clip_to_its_decode_caps() {
    // At 16 kHz, 16 samples run a millisecond and decode to 64 bytes.
    let fits = wav_i16_mono(16_000, &[0; 16]);
    let over = wav_i16_mono(16_000, &[0; 17]);

    let length_capped = connector_with(MediaConnectorConfig {
        audio_decode_limits: AudioDecodeLimits {
            max_decoded_bytes: None,
            max_duration: Some(Duration::from_millis(1)),
        },
        ..MediaConnectorConfig::default()
    });
    length_capped
        .fetch_audio(MediaSource::InlineBytes(fits))
        .await
        .expect("a clip as long as the cap");
    let error = length_capped
        .fetch_audio(MediaSource::InlineBytes(over))
        .await
        .expect_err("a clip past the length cap");
    assert!(
        matches!(
            error,
            MediaConnectorError::DecodedTooLong {
                media: "audio",
                sample_rate: 16_000,
                ..
            }
        ),
        "{error}"
    );
    assert_eq!(error.code(), MediaErrorCode::TooLarge);

    // The cap holds the largest packet the WAV reader states: 1,152 samples,
    // 4,608 bytes.
    let fits = wav_i16_mono(16_000, &[0; 1_152]);
    let over = wav_i16_mono(16_000, &[0; 1_153]);
    let byte_capped = connector_with(MediaConnectorConfig {
        audio_decode_limits: AudioDecodeLimits {
            max_decoded_bytes: Some(4_608),
            max_duration: None,
        },
        ..MediaConnectorConfig::default()
    });
    byte_capped
        .fetch_audio(MediaSource::InlineBytes(fits))
        .await
        .expect("a clip at the decoded-size cap");
    let error = byte_capped
        .fetch_audio(MediaSource::InlineBytes(over))
        .await
        .expect_err("a clip past the decoded-size cap");
    assert!(
        matches!(
            error,
            MediaConnectorError::DecodedTooLarge {
                media: "audio",
                limit: 4_608,
                ..
            }
        ),
        "{error}"
    );
}

/// What a processor builds from a clip is held to the decoded-size cap of the
/// connector that decoded it: a resample that doubles the samples, and the
/// padded features of a batch. The same clips under the default cap are
/// preprocessed.
#[tokio::test]
async fn a_processor_holds_a_clip_to_its_connectors_decoded_size_cap() {
    let capped = connector_with(MediaConnectorConfig {
        audio_decode_limits: AudioDecodeLimits {
            max_decoded_bytes: Some(4_608),
            max_duration: None,
        },
        ..MediaConnectorConfig::default()
    });
    let default = connector_with(MediaConnectorConfig::default());

    // 1,152 samples at 8 kHz resample to 2,304 at 16 kHz: 9,216 bytes.
    let half_rate = wav_i16_mono(8_000, &[0; 1_152]);
    let clip = async |connector: &MediaConnector, wav: &[u8]| {
        connector
            .fetch_audio(MediaSource::InlineBytes(wav.to_vec()))
            .await
            .expect("a clip at the decoded-size cap")
    };
    let processors: [&dyn AudioPreProcessor; 2] =
        [&Qwen3AudioProcessor::new(), &InklingAudioProcessor::new()];
    for processor in processors {
        let error = processor
            .preprocess(&[clip(&capped, &half_rate).await])
            .expect_err("a resample past the connector's cap");
        assert!(
            matches!(
                error,
                TransformError::DecodedTooLarge {
                    stage: "resampled",
                    bytes: 9_216,
                    limit: 4_608,
                    ..
                }
            ),
            "{error}"
        );
        processor
            .preprocess(&[clip(&default, &half_rate).await])
            .expect("the same clip under the default cap");
    }

    // Two clips of 7 frames of 128 mel bins: 7,168 bytes of features.
    let wav = wav_i16_mono(16_000, &[0; 1_152]);
    let processor = Qwen3AudioProcessor::new();
    let error = processor
        .preprocess(&[clip(&capped, &wav).await, clip(&capped, &wav).await])
        .expect_err("padded features past the connector's cap");
    assert!(
        error
            .to_string()
            .contains("require 7168 bytes, exceeding the 4608-byte"),
        "{error}"
    );
    processor
        .preprocess(&[clip(&default, &wav).await, clip(&default, &wav).await])
        .expect("the same batch under the default cap");
}

#[tokio::test]
async fn raw_image_fetch_can_be_decoded_later() {
    let connector = test_connector(None);
    let bytes = tiny_png_bytes();
    let data_url = format!("data:image/png;base64,{}", BASE64_STANDARD.encode(&bytes));
    let raw = connector
        .fetch_image_bytes(MediaSource::DataUrl(data_url.into()))
        .await
        .expect("raw data URL");

    assert_eq!(raw.bytes, bytes);
    assert!(matches!(&raw.source, ImageSource::DataUrl));
    let frame = connector
        .decode_image(
            raw.bytes,
            llm_multimodal::ImageDetail::Auto,
            None,
            llm_multimodal::TransparencyPolicy::KeepAlpha,
            raw.source,
        )
        .expect("decode raw image");
    assert_eq!(frame.size().width, 1);
    assert_eq!(frame.raw_bytes(), bytes.as_slice());
}

#[tokio::test]
async fn raw_audio_fetch_can_be_decoded_later() {
    let connector = test_connector(None);
    let bytes = wav_i16_mono(16_000, &[0, 16_384, -16_384]);
    let raw = connector
        .fetch_audio_bytes(MediaSource::InlineBytes(bytes.clone()))
        .await
        .expect("raw inline audio");

    assert_eq!(raw.bytes, bytes);
    assert!(matches!(&raw.source, AudioSource::InlineBytes));
    let clip = connector
        .decode_audio(raw.bytes, raw.source)
        .await
        .expect("decode raw audio");
    assert_eq!(clip.decoded().sample_rate, 16_000);
    assert_eq!(clip.decoded().samples.len(), 3);
}

#[tokio::test]
async fn raw_video_fetch_does_not_decode_input() {
    let connector = test_connector(None);
    let raw = connector
        .fetch_video_bytes(MediaSource::InlineBytes(b"not a video".to_vec()))
        .await
        .expect("raw fetch must not decode the invalid video");

    assert_eq!(raw.bytes, b"not a video".as_slice());
    assert!(matches!(
        &raw.source,
        llm_multimodal::VideoSource::InlineBytes
    ));
    connector
        .decode_video(raw.bytes, Default::default(), raw.source)
        .await
        .expect_err("decoding the same bytes must fail");
}

#[tokio::test]
async fn tracker_fetches_images_and_records_uuids() {
    let connector = Arc::new(test_connector(None));
    let mut tracker = AsyncMultiModalTracker::new(connector);

    tracker
        .push_part(MediaContentPart::Text {
            text: "before".into(),
        })
        .expect("text part");
    tracker
        .push_part(MediaContentPart::ImageData {
            data: tiny_png_bytes(),
            mime_type: Some("image/png".into()),
            uuid: Some("img-1".into()),
            detail: None,
        })
        .expect("image part");
    tracker
        .push_part(MediaContentPart::Text {
            text: "after".into(),
        })
        .expect("text part");

    let output = tracker.finalize().await.expect("tracker finalize");

    let images = output.data.get(&Modality::Image).expect("image entry");
    assert_eq!(images.len(), 1);

    let uuids = output.uuids.get(&Modality::Image).expect("uuid entry");
    assert_eq!(uuids, &vec![Some("img-1".into())]);
}
