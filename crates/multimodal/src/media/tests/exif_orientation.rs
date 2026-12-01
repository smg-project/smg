use image::{codecs::jpeg::JpegEncoder, GenericImageView, Rgb};

use super::super::*;

/// A 4x2 JPEG, red on the left and blue on the right, carrying the given
/// EXIF orientation in an APP1 segment (TIFF little-endian, one IFD0
/// entry: tag 0x0112, SHORT, count 1).
fn jpeg_with_orientation(orientation: u8) -> Vec<u8> {
    let mut img = image::RgbImage::new(4, 2);
    for (x, _, pixel) in img.enumerate_pixels_mut() {
        *pixel = if x < 2 {
            Rgb([255, 0, 0])
        } else {
            Rgb([0, 0, 255])
        };
    }
    let mut jpeg = Vec::new();
    JpegEncoder::new_with_quality(&mut jpeg, 100)
        .encode_image(&img)
        .expect("encode");
    let mut app1 = vec![0xFF, 0xE1, 0x00, 0x22];
    app1.extend_from_slice(b"Exif\0\0");
    app1.extend_from_slice(b"II*\0\x08\0\0\0");
    app1.extend_from_slice(&[0x01, 0x00]);
    app1.extend_from_slice(&[0x12, 0x01, 0x03, 0x00, 0x01, 0x00, 0x00, 0x00]);
    app1.extend_from_slice(&[orientation, 0x00, 0x00, 0x00]);
    app1.extend_from_slice(&[0x00, 0x00, 0x00, 0x00]);
    let mut out = jpeg[..2].to_vec();
    out.extend_from_slice(&app1);
    out.extend_from_slice(&jpeg[2..]);
    out
}

/// The length of the `APP1` segment [`jpeg_with_orientation`] lays in behind
/// the SOI: the marker, the length word and a body of 32 bytes.
const EXIF_SEGMENT: usize = 36;

/// A marker segment: the marker, its length word and the body.
fn segment(marker: u8, body: &[u8]) -> Vec<u8> {
    let length = u16::try_from(body.len() + 2).expect("a body under 64 KiB");
    let mut out = vec![0xFF, marker];
    out.extend_from_slice(&length.to_be_bytes());
    out.extend_from_slice(body);
    out
}

/// `jpeg` with `header` laid in right behind its SOI.
fn with_header(jpeg: &[u8], header: &[u8]) -> Vec<u8> {
    [&jpeg[..2], header, &jpeg[2..]].concat()
}

fn is_red(pixel: image::Rgba<u8>) -> bool {
    pixel[0] > 128 && pixel[2] < 128
}

fn is_blue(pixel: image::Rgba<u8>) -> bool {
    pixel[2] > 128 && pixel[0] < 128
}

#[test]
fn a_jpeg_stored_sideways_is_decoded_upright_like_the_engine_loader() {
    // Orientation 6: rotate 90 degrees clockwise for display, so the
    // 4x2 picture is a 2x4 one with the red half on top.
    let bytes = jpeg_with_orientation(6);
    let (size, orientation) = encoded_image_size(&bytes, None).expect("size");
    assert_eq!((size.width, size.height), (2, 4));
    // As a frame decodes: with the tag its header read found.
    let img = decode_frame_bytes(
        &bytes,
        None,
        TransparencyPolicy::KeepAlpha,
        Some(orientation),
    )
    .expect("decode");
    assert_eq!(img.dimensions(), (2, 4));
    assert!(is_red(img.get_pixel(0, 0)) && is_red(img.get_pixel(1, 0)));
    assert!(is_blue(img.get_pixel(0, 3)) && is_blue(img.get_pixel(1, 3)));
}

#[test]
fn a_mirrored_jpeg_keeps_its_size_and_swaps_its_halves() {
    // Orientation 2: flipped horizontally.
    let bytes = jpeg_with_orientation(2);
    let (size, _) = encoded_image_size(&bytes, None).expect("size");
    assert_eq!((size.width, size.height), (4, 2));
    let img = decode_image_bytes(&bytes, None, TransparencyPolicy::KeepAlpha).expect("decode");
    assert!(is_blue(img.get_pixel(0, 0)) && is_red(img.get_pixel(3, 0)));
}

#[test]
fn an_upright_jpeg_and_a_png_are_left_alone() {
    let bytes = jpeg_with_orientation(1);
    let img = decode_image_bytes(&bytes, None, TransparencyPolicy::KeepAlpha).expect("decode");
    assert_eq!(img.dimensions(), (4, 2));
    assert!(is_red(img.get_pixel(0, 0)) && is_blue(img.get_pixel(3, 0)));

    let mut png = Vec::new();
    image::DynamicImage::new_rgb8(4, 2)
        .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
        .expect("png");
    assert_eq!(
        decode_image_bytes(&png, None, TransparencyPolicy::KeepAlpha)
            .expect("decode")
            .dimensions(),
        (4, 2)
    );
    let (size, _) = encoded_image_size(&png, None).expect("size");
    assert_eq!((size.width, size.height), (4, 2));
}

/// The header read takes a JPEG's tag by a walk of its own in place of the
/// decoder's second parse. In every layout the decoder's parse reads its own
/// way, the walk, the header read and the read with no header first give what
/// the decoder's orientation call gives.
#[test]
fn the_header_walk_reads_the_orientation_the_decoder_reads() {
    use image::metadata::Orientation::{self, NoTransforms, Rotate180, Rotate90};

    let tagged = jpeg_with_orientation(6);
    let sideways = &tagged[2..2 + EXIF_SEGMENT];
    let upside_down = &jpeg_with_orientation(3)[2..2 + EXIF_SEGMENT];
    let plain = [&tagged[..2], &tagged[2 + EXIF_SEGMENT..]].concat();
    let header = |parts: &[&[u8]]| with_header(&plain, &parts.concat());

    let mut layouts = vec![
        ("no EXIF segment", plain.clone(), NoTransforms),
        (
            "two EXIF segments: the last one is kept",
            header(&[sideways, upside_down]),
            Rotate180,
        ),
        (
            "a later EXIF segment with no tag hides an earlier one",
            header(&[sideways, &segment(0xE1, b"Exif\0\0no tiff header")]),
            NoTransforms,
        ),
        (
            "an EXIF body of the six prefix bytes alone is no payload",
            header(&[sideways, &segment(0xE1, b"Exif\0\0")]),
            Rotate90,
        ),
        (
            "stray bytes between two segments",
            header(&[upside_down, &[0x11; 5], sideways, &[0x11; 5]]),
            Rotate90,
        ),
        (
            "fill bytes before a marker",
            header(&[&[0xFF, 0xFF], sideways]),
            Rotate90,
        ),
        (
            "a zero byte in a run that ends in a fill byte",
            header(&[&[0xFF, 0x00], sideways]),
            Rotate90,
        ),
        (
            "a zero byte right before the marker byte: no marker",
            header(&[&[0xFF, 0x00], &sideways[1..]]),
            NoTransforms,
        ),
        (
            "an EXIF segment inside a comment",
            header(&[&segment(0xFE, sideways)]),
            NoTransforms,
        ),
        (
            "an EXIF segment inside an APP2 segment",
            header(&[&segment(0xE2, sideways)]),
            NoTransforms,
        ),
        (
            "a restart marker in the header carries a length",
            header(&[&segment(0xD0, sideways)]),
            NoTransforms,
        ),
        (
            "a second SOI in the header carries a length",
            header(&[&segment(0xD8, sideways)]),
            NoTransforms,
        ),
        (
            "a scan marker inside the EXIF body ends nothing",
            header(&[&segment(
                0xE1,
                &[&sideways[4..], &[0xFF, 0xDA, 0x00, 0x02][..]].concat(),
            )]),
            Rotate90,
        ),
        (
            "an EXIF segment behind the scan is never read",
            [plain.as_slice(), sideways].concat(),
            NoTransforms,
        ),
        (
            "a tag outside one to eight",
            jpeg_with_orientation(9),
            NoTransforms,
        ),
        (
            "an APP0 segment of length 5 is stepped over",
            header(&[&segment(0xE0, b"JFI"), sideways]),
            Rotate90,
        ),
        (
            "an APP0 segment of length 7 is stepped over",
            header(&[&segment(0xE0, b"JFIF\0"), sideways]),
            Rotate90,
        ),
        (
            "a comment of length 6 is stepped over",
            header(&[&segment(0xFE, b"JFIF"), sideways]),
            Rotate90,
        ),
        (
            "an APP2 ICC tag with a sequence byte and no count is stepped over",
            header(&[&segment(0xE2, b"ICC_PROFILE\0\x01"), sideways]),
            Rotate90,
        ),
        (
            "an APP2 MPF prefix and one byte is stepped over",
            header(&[&segment(0xE2, b"MPF\0x"), sideways]),
            Rotate90,
        ),
        (
            "an APP2 gain-map prefix and its four version bytes is stepped over",
            header(&[
                &segment(0xE2, b"urn:iso:std:iso:ts:21496:-1\0\0\0\0\0"),
                sideways,
            ]),
            Rotate90,
        ),
        (
            "an APP13 IPTC prefix alone is stepped over",
            header(&[&segment(0xED, b"Photoshop 3.0\0"), sideways]),
            Rotate90,
        ),
        (
            "an APP14 body shorter than its Adobe tag is stepped over",
            header(&[&segment(0xEE, b"Adob"), sideways]),
            Rotate90,
        ),
        (
            "an Adobe APP14 segment is stepped over",
            header(&[&segment(0xEE, b"Adobe\0\x64\0\0\0\0\x01"), sideways]),
            Rotate90,
        ),
    ];
    for tag in 1..=8 {
        let expected = Orientation::from_exif(tag).expect("a tag of one to eight");
        layouts.push(("a little-endian tag", jpeg_with_orientation(tag), expected));
        // The same entry in a big-endian TIFF header.
        let mut body = b"Exif\0\0MM\0*\0\0\0\x08\0\x01".to_vec();
        body.extend_from_slice(&[0x01, 0x12, 0x00, 0x03, 0x00, 0x00, 0x00, 0x01]);
        body.extend_from_slice(&[0x00, tag, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
        layouts.push((
            "a big-endian tag",
            header(&[&segment(0xE1, &body)]),
            expected,
        ));
    }

    for (layout, bytes, expected) in layouts {
        let read = JpegDecoder::new(std::io::Cursor::new(bytes.as_slice()))
            .and_then(|mut decoder| decoder.orientation())
            .expect("the decoder reads the header");
        assert_eq!(read, expected, "{layout}: what the decoder reads");
        assert_eq!(
            parsed_jpeg_orientation(&bytes),
            Some(read),
            "{layout}: the walk"
        );
        assert_eq!(
            jpeg_orientation(&bytes),
            read,
            "{layout}: no header read first"
        );
        let (_, tag) = encoded_image_size(&bytes, None).expect("size");
        assert_eq!(tag, read, "{layout}: the header read");
    }
}

/// The decoder's parse reads five bytes of an `APP0` body once its length
/// passes five, so at a length of 6 it reads one byte past the segment and
/// loses the marker behind it. The walk gives nothing for such a header; the
/// header read gives what the decoder's orientation call gives, and the frame
/// decodes to the size the header read planned.
#[test]
fn an_app0_segment_of_length_six_is_left_to_the_decoder() {
    use image::metadata::Orientation::{NoTransforms, Rotate90};

    let tagged = jpeg_with_orientation(6);
    let sideways = &tagged[2..2 + EXIF_SEGMENT];
    let upside_down = &jpeg_with_orientation(3)[2..2 + EXIF_SEGMENT];
    let plain = [&tagged[..2], &tagged[2 + EXIF_SEGMENT..]].concat();
    let short = segment(0xE0, b"JFIF");

    let layouts = [
        (
            "the EXIF segment behind it is lost",
            with_header(&plain, &[short.as_slice(), sideways].concat()),
            NoTransforms,
        ),
        (
            "the EXIF segment before it is kept, the one behind it is lost",
            with_header(&plain, &[sideways, short.as_slice(), upside_down].concat()),
            Rotate90,
        ),
    ];
    for (layout, bytes, expected) in layouts {
        let read = JpegDecoder::new(std::io::Cursor::new(bytes.as_slice()))
            .and_then(|mut decoder| decoder.orientation())
            .expect("the decoder reads the header");
        assert_eq!(read, expected, "{layout}: what the decoder reads");
        assert_eq!(parsed_jpeg_orientation(&bytes), None, "{layout}: the walk");
        assert_eq!(
            jpeg_orientation(&bytes),
            read,
            "{layout}: no header read first"
        );
        let (size, tag) = encoded_image_size(&bytes, None).expect("size");
        assert_eq!(tag, read, "{layout}: the header read");
        let img = decode_frame_bytes(&bytes, None, TransparencyPolicy::KeepAlpha, Some(tag))
            .expect("decode");
        assert_eq!(
            img.dimensions(),
            (size.width, size.height),
            "{layout}: the decoded size"
        );
    }
}

/// A header the walk cannot follow to a scan is the decoder's to judge: the
/// walk gives nothing, and the header read refuses the file as the decoder
/// does.
#[test]
fn a_header_cut_before_its_scan_is_left_to_the_decoder() {
    let bytes = jpeg_with_orientation(6);
    let scan = bytes
        .windows(2)
        .position(|pair| pair == [0xFF, 0xDA])
        .expect("a scan header");
    let cut = &bytes[..scan];
    assert_eq!(parsed_jpeg_orientation(cut), None);
    assert!(encoded_image_size(cut, None).is_err());
    assert_eq!(
        jpeg_orientation(cut),
        image::metadata::Orientation::NoTransforms
    );
}

/// A header's size and orientation tag, or the refusal's words.
type HeaderRead = Result<(u32, u32, image::metadata::Orientation), String>;

/// What [`encoded_image_size`] answers for `bytes`.
fn read(bytes: &[u8]) -> HeaderRead {
    encoded_image_size(bytes, None)
        .map(|(size, orientation)| (size.width, size.height, orientation))
        .map_err(|error| error.to_string())
}

/// The read of the header over all of `bytes`, the axes exchanged where the
/// tag exchanges them: the answer before a JPEG's decoder was handed the part
/// before the first scan.
fn read_of_the_whole(bytes: &[u8]) -> HeaderRead {
    let ((width, height), orientation, _) = header_of(bytes).map_err(|error| error.to_string())?;
    Ok(if orientation_swaps_axes(orientation) {
        (height, width, orientation)
    } else {
        (width, height, orientation)
    })
}

/// A camera's layout: the EXIF segment states orientation 8 and holds a whole
/// JPEG as its thumbnail behind the tag (a start marker, tables, a scan header
/// and a tag of its own, 6), and a profile of 3,000 bytes follows.
fn camera_jpeg() -> Vec<u8> {
    let plain = jpeg_with_orientation(8);
    let (exif, rest) = plain[2..].split_at(EXIF_SEGMENT);
    let mut body = exif[4..].to_vec();
    body.extend_from_slice(&jpeg_with_orientation(6));
    let header = [segment(0xE1, &body), segment(0xE2, &[0x5A; 3_000])].concat();
    with_header(&[&plain[..2], rest].concat(), &header)
}

/// A JPEG's header read answers from the part before the first scan what the
/// read of the whole file answers, the size, the tag and the refusal's words:
/// for every JPEG fixture, every orientation, a progressive file and a
/// camera's long header, whole, cut short at each
/// length through that part, and with each byte of that part damaged in turn
/// (a fill byte, a zero, a standalone marker, a scan header). Both roads are
/// taken: the part where it reads, the whole file where it does not. Every
/// whole file reads from its part.
#[test]
fn a_jpeg_s_header_reads_from_the_part_before_the_first_scan_as_from_the_whole() {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/images");
    let mut files: Vec<Vec<u8>> = (1..=8).map(jpeg_with_orientation).collect();
    for entry in std::fs::read_dir(&fixtures).expect("fixtures") {
        let path = entry.expect("entry").path();
        if path.extension().is_some_and(|extension| extension == "jpg") {
            files.push(std::fs::read(&path).expect("fixture"));
        }
    }
    assert!(files.len() > 8, "the fixtures hold JPEG files");
    // What a camera uploads: a progressive file with an EXIF segment, and a
    // header past a kibibyte whose EXIF body holds a thumbnail.
    let progressive = "../../e2e_test/fixtures/images/dog.jpg";
    let progressive = Path::new(env!("CARGO_MANIFEST_DIR")).join(progressive);
    files.push(std::fs::read(progressive).expect("the progressive file"));
    files.push(camera_jpeg());
    assert_eq!(
        read(&camera_jpeg()),
        Ok((2, 4, image::metadata::Orientation::Rotate270)),
        "the tag before the thumbnail, not the thumbnail's own"
    );

    let (mut from_part, mut from_whole) = (0_usize, 0_usize);
    let mut longest = 0_usize;
    let mut check = |bytes: &[u8], what: &str| {
        assert_eq!(read(bytes), read_of_the_whole(bytes), "{what}");
        match header_part(bytes).map(|part| header_of(part).is_ok()) {
            Some(true) => from_part += 1,
            _ => from_whole += 1,
        }
    };
    for (index, file) in files.iter().enumerate() {
        check(file, &format!("file {index}, whole"));
        let part = header_part(file).expect("a scan header");
        assert!(header_of(part).is_ok(), "file {index}: its part reads");
        let part = part.len();
        longest = longest.max(part);
        // A long header (a profile, a thumbnail) is walked in steps.
        let step = part / 1024 + 1;
        for length in (0..part + 2).step_by(step).chain([file.len() - 1]) {
            let length = length.min(file.len());
            check(&file[..length], &format!("file {index}, cut at {length}"));
        }
        let mut damaged = file.clone();
        for at in (2..part).step_by(step) {
            let kept = damaged[at];
            for byte in [0xFF, 0x00, 0xD0, 0xDA] {
                damaged[at] = byte;
                check(&damaged, &format!("file {index}, {byte:#04X} at {at}"));
            }
            damaged[at] = kept;
        }
    }
    assert!(
        from_part > 0 && from_whole > 0,
        "both roads: {from_part} from the part, {from_whole} from the whole"
    );
    assert!(
        longest > 1024,
        "a long header is walked in steps: {longest}"
    );
}
