use std::io::{Read, Seek, SeekFrom};

use image::{codecs::png::PngEncoder, ExtendedColorType};

use super::super::*;

/// A 2 by 2 PNG of `colour`; with a profile, its encoder deflates it into a
/// profile chunk ahead of the image data.
fn png_of(colour: ExtendedColorType, profile: Option<Vec<u8>>) -> Vec<u8> {
    let pixels: Vec<u8> = (0..4 * u32::from(colour.channel_count()))
        .map(|at| (at * 37 % 256) as u8)
        .collect();
    let mut png = Vec::new();
    let mut encoder = PngEncoder::new(&mut png);
    if let Some(profile) = profile {
        image::ImageEncoder::set_icc_profile(&mut encoder, profile).expect("profile");
    }
    image::ImageEncoder::write_image(encoder, &pixels, 2, 2, colour).expect("encode");
    png
}

/// An icon of two entries: a 64 by 64 entry of one bit, listed first and
/// holding no PNG, which the serving loader picks by its area, and `png` as a
/// 2 by 2 entry of 32 bits, which the crate's decoder picks by its depth.
fn icon_of(png: &[u8]) -> Vec<u8> {
    let entry = |side: u8, depth: u16, length: usize, offset: u32| {
        let mut entry = vec![side, side, 0, 0, 1, 0];
        entry.extend(depth.to_le_bytes());
        entry.extend(u32::try_from(length).expect("length").to_le_bytes());
        entry.extend(offset.to_le_bytes());
        entry
    };
    let mut icon = vec![0, 0, 1, 0, 2, 0];
    icon.extend(entry(64, 1, 4, 38));
    icon.extend(entry(2, 32, png.len(), 42));
    icon.extend([0; 4]);
    icon.extend_from_slice(png);
    icon
}

/// `png` with its profile chunk written twice, the copy right behind it.
fn with_a_second_profile(png: &[u8]) -> Vec<u8> {
    let kind = png
        .windows(4)
        .position(|window| window == b"iCCP")
        .expect("profile");
    let length = u32::from_be_bytes(png[kind - 4..kind].try_into().expect("length"));
    // The length, the type, the data and the CRC.
    let end = kind + 4 + usize::try_from(length).expect("length") + 4;
    let mut twice = png[..end].to_vec();
    twice.extend_from_slice(&png[kind - 4..end]);
    twice.extend_from_slice(&png[end..]);
    twice
}

/// What the header read states of `bytes`, part by part.
fn header_parts(bytes: &[u8]) -> impl PartialEq + std::fmt::Debug {
    let ImageHeader {
        size,
        orientation,
        color,
        coefficient_bytes,
        decode_frame,
        four_components,
        heif_peak_decode_bytes,
    } = header_of(bytes).expect("header");
    (
        size,
        orientation,
        color,
        coefficient_bytes,
        decode_frame,
        four_components,
        heif_peak_decode_bytes,
    )
}

#[test]
fn a_png_is_read_without_its_profile_and_decodes_as_the_same_png_without_one() {
    let profile = vec![0u8; 4096];
    let with_profile = png_of(ExtendedColorType::Rgb8, Some(profile.clone()));
    let without = png_of(ExtendedColorType::Rgb8, None);

    let mut whole = PngDecoder::with_limits(
        std::io::Cursor::new(&with_profile[..]),
        image::Limits::default(),
    )
    .expect("header");
    assert_eq!(
        image::ImageDecoder::icc_profile(&mut whole).expect("profile"),
        Some(profile)
    );
    let mut read = PngDecoder::with_limits(PngInput::new(&with_profile), image::Limits::default())
        .expect("header");
    assert_eq!(
        image::ImageDecoder::icc_profile(&mut read).expect("profile"),
        None
    );

    assert_eq!(header_parts(&with_profile), header_parts(&without));
    let decoded = decode_frame_bytes(&with_profile, None, TransparencyPolicy::KeepAlpha, None)
        .expect("decode");
    let plain =
        decode_frame_bytes(&without, None, TransparencyPolicy::KeepAlpha, None).expect("decode");
    assert_eq!(
        (decoded.width(), decoded.height(), decoded.color()),
        (plain.width(), plain.height(), plain.color())
    );
    assert_eq!(decoded.as_bytes(), plain.as_bytes());
    let guessed = image::ImageReader::new(PngInput::new(&with_profile))
        .with_guessed_format()
        .expect("guess")
        .decode()
        .expect("decode");
    assert_eq!(guessed.as_bytes(), plain.as_bytes());
}

#[test]
fn an_icon_the_crate_decodes_is_read_without_its_png_profile_and_decodes_the_same() {
    let png = png_of(ExtendedColorType::Rgba8, None);
    let with_profile = icon_of(&png_of(ExtendedColorType::Rgba8, Some(vec![0u8; 4096])));
    let without = icon_of(&png);
    // The loader's pick holds no PNG, so the crate's decoder reads the icon.
    assert_eq!(ico_png_entry(&with_profile), None);

    // The directory reads as it stands; the PNG entry, from the seek to it,
    // without its profile.
    let mut input = PngInput::icon(&with_profile);
    let mut directory = [0u8; 42];
    input.read_exact(&mut directory).expect("directory");
    assert_eq!(directory[..], with_profile[..42]);
    input.seek(SeekFrom::Start(42)).expect("seek");
    let mut entry = Vec::new();
    input.read_to_end(&mut entry).expect("entry");
    assert_eq!(entry, png);

    assert_eq!(header_parts(&with_profile), header_parts(&without));
    let decoded = decode_frame_bytes(&with_profile, None, TransparencyPolicy::KeepAlpha, None)
        .expect("decode");
    let plain =
        decode_frame_bytes(&without, None, TransparencyPolicy::KeepAlpha, None).expect("decode");
    assert_eq!(
        (decoded.width(), decoded.height(), decoded.color()),
        (plain.width(), plain.height(), plain.color())
    );
    assert_eq!(decoded.as_bytes(), plain.as_bytes());
}

#[test]
fn a_png_of_two_profiles_is_read_without_either_alone_or_in_an_icon_and_decodes_the_same() {
    // The reader holds no allocation, whatever the input.
    assert!(!std::mem::needs_drop::<PngInput<'static>>());
    let profile = vec![0u8; 64];
    let twice = with_a_second_profile(&png_of(ExtendedColorType::Rgba8, Some(profile.clone())));
    let without = png_of(ExtendedColorType::Rgba8, None);

    // Read whole, its decoder takes it and holds the first profile.
    let mut whole =
        PngDecoder::with_limits(std::io::Cursor::new(&twice[..]), image::Limits::default())
            .expect("header");
    assert_eq!(
        image::ImageDecoder::icc_profile(&mut whole).expect("profile"),
        Some(profile)
    );
    let mut read =
        PngDecoder::with_limits(PngInput::new(&twice), image::Limits::default()).expect("header");
    assert_eq!(
        image::ImageDecoder::icc_profile(&mut read).expect("profile"),
        None
    );

    for (bytes, plain) in [
        (twice.clone(), without.clone()),
        (icon_of(&twice), icon_of(&without)),
    ] {
        assert_eq!(header_parts(&bytes), header_parts(&plain));
        let decoded =
            decode_frame_bytes(&bytes, None, TransparencyPolicy::KeepAlpha, None).expect("decode");
        let expected =
            decode_frame_bytes(&plain, None, TransparencyPolicy::KeepAlpha, None).expect("decode");
        assert_eq!(decoded.as_bytes(), expected.as_bytes());
    }
}
