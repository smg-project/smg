#![allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]

use std::path::Path;

use base64::{engine::general_purpose::STANDARD as BASE64_STANDARD, Engine as _};
use llm_multimodal::{
    types::{ImageDetail, ImageFrame, ImageSize, ImageSource},
    TransparencyPolicy,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Manifest {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    image: String,
    width: u32,
    height: u32,
    note: String,
    transparent: bool,
    expected_rgb_base64: String,
    expected_dropped_rgb_base64: String,
}

const RGB_TRNS_KEY: [u8; 3] = [85, 170, 0];

fn frame(bytes: &[u8], policy: TransparencyPolicy) -> ImageFrame {
    let (width, height) = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .unwrap()
        .into_dimensions()
        .unwrap();
    ImageFrame::encoded(
        bytes::Bytes::copy_from_slice(bytes),
        ImageDetail::Auto,
        ImageSource::InlineBytes,
        String::new(),
        ImageSize::new(width, height),
        None,
    )
    .with_transparency(policy)
}

fn cases() -> Vec<(Case, Vec<u8>)> {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let manifest: Manifest = serde_json::from_slice(
        &std::fs::read(fixtures.join("golden/decoded_rgb/manifest.json")).unwrap(),
    )
    .unwrap();
    assert!(!manifest.cases.is_empty());
    manifest
        .cases
        .into_iter()
        .map(|case| {
            let bytes =
                std::fs::read(fixtures.join("images/decoded_rgb").join(&case.image)).unwrap();
            (case, bytes)
        })
        .collect()
}

fn check(policy: TransparencyPolicy, expected: impl Fn(&Case) -> Vec<u8>) {
    let mut failures = Vec::new();
    for (case, bytes) in cases() {
        let want = expected(&case);
        let rgb = frame(&bytes, policy).image().unwrap().to_rgb8();
        if (rgb.width(), rgb.height()) != (case.width, case.height) {
            failures.push(format!(
                "{}: decoded {}x{}, reference {}x{} ({})",
                case.name,
                rgb.width(),
                rgb.height(),
                case.width,
                case.height,
                case.note
            ));
            continue;
        }
        let got = rgb.as_raw();
        assert_eq!(got.len(), want.len(), "{}: byte count", case.name);
        if let Some(i) = got.iter().zip(&want).position(|(a, b)| a != b) {
            let differing = got.iter().zip(&want).filter(|(a, b)| a != b).count();
            let pixel = u32::try_from(i / 3).unwrap();
            failures.push(format!(
                "{}: pixel ({}, {}) channel {}: got {}, reference {}; {} of {} bytes differ ({})",
                case.name,
                pixel % case.width,
                pixel / case.width,
                i % 3,
                got[i],
                want[i],
                differing,
                want.len(),
                case.note
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "{policy:?} differs from the reference loader:\n{}",
        failures.join("\n")
    );
}

#[test]
fn composited_over_white_matches_the_reference_loader() {
    check(TransparencyPolicy::CompositeOverWhite, |case| {
        if case.name != "rgb_trns" {
            return BASE64_STANDARD.decode(&case.expected_rgb_base64).unwrap();
        }
        // Its row keeps the key's stored colour; the loader takes an image
        // with a colour key to RGBA first, so the key's pixels land on white.
        let mut rgb = BASE64_STANDARD
            .decode(&case.expected_dropped_rgb_base64)
            .unwrap();
        for pixel in rgb.as_chunks_mut::<3>().0 {
            if *pixel == RGB_TRNS_KEY {
                *pixel = [255; 3];
            }
        }
        rgb
    });
}

#[test]
fn dropped_alpha_keeps_the_stored_colour() {
    check(TransparencyPolicy::DropAlpha, |case| {
        BASE64_STANDARD
            .decode(&case.expected_dropped_rgb_base64)
            .unwrap()
    });
}

#[test]
fn keep_alpha_decodes_the_file_as_it_is() {
    for (case, bytes) in cases() {
        let kept = frame(&bytes, TransparencyPolicy::KeepAlpha)
            .image()
            .unwrap()
            .clone();
        assert_eq!(
            kept.color().has_alpha(),
            case.transparent,
            "{}: the alpha channel is there exactly when the file has transparency",
            case.name
        );
        let dropped = frame(&bytes, TransparencyPolicy::DropAlpha)
            .image()
            .unwrap()
            .to_rgb8();
        assert_eq!(
            kept.to_rgb8().as_raw(),
            dropped.as_raw(),
            "{}: the stored colour",
            case.name
        );
    }
}

#[test]
fn with_transparency_sets_the_policy_the_frame_decodes_under() {
    let (_, bytes) = cases().into_iter().next().unwrap();
    for policy in [
        TransparencyPolicy::KeepAlpha,
        TransparencyPolicy::CompositeOverWhite,
        TransparencyPolicy::DropAlpha,
    ] {
        assert_eq!(frame(&bytes, policy).transparency(), policy);
    }
}
