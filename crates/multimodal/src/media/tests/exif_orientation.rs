use image::{codecs::jpeg::JpegEncoder, GenericImageView, Rgb};

use super::super::*;

fn sample() -> image::RgbImage {
    image::RgbImage::from_fn(4, 2, |x, y| {
        let green = (x + 4 * y) as u8 * 24;
        if x < 2 {
            Rgb([255, green, 0])
        } else {
            Rgb([0, green, 255])
        }
    })
}

fn jpeg() -> Vec<u8> {
    let mut bytes = Vec::new();
    JpegEncoder::new_with_quality(&mut bytes, 100)
        .encode_image(&sample())
        .expect("encode");
    bytes
}

fn tiff(tag: u8) -> Vec<u8> {
    tiff_entry([0x12, 0x01], 3, 1, [tag, 0, 0, 0])
}

fn prefixed(tiff: &[u8]) -> Vec<u8> {
    [&b"Exif\0\0"[..], tiff].concat()
}

fn jpeg_with_orientation(orientation: u8) -> Vec<u8> {
    with_header(&jpeg(), &segment(0xE1, &prefixed(&tiff(orientation))))
}

/// The length of the `APP1` segment [`jpeg_with_orientation`] lays in behind
/// the SOI: the marker, the length word and a body of 32 bytes.
const EXIF_SEGMENT: usize = 36;

fn segment(marker: u8, body: &[u8]) -> Vec<u8> {
    let length = u16::try_from(body.len() + 2).expect("a body under 64 KiB");
    let mut out = vec![0xFF, marker];
    out.extend_from_slice(&length.to_be_bytes());
    out.extend_from_slice(body);
    out
}

fn jpeg_xmp(body: &[u8]) -> Vec<u8> {
    segment(
        0xE1,
        &[&b"http://ns.adobe.com/xap/1.0/\0"[..], body].concat(),
    )
}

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
    let bytes = jpeg_with_orientation(6);
    let (size, orientation) = encoded_image_size(&bytes, None).expect("size");
    assert_eq!((size.width, size.height), (2, 4));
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
            walked_jpeg_header(&bytes).map(|header| header.orientation),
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

/// The decoder's parse reads five bytes of an `APP0` body once its length passes five, so at a
/// length of 6 it reads one byte past the segment and loses the marker behind it.
#[test]
fn an_app0_segment_of_length_six_is_left_to_the_decoder() {
    use image::metadata::Orientation::{NoTransforms, Rotate90};

    let tagged = jpeg_with_orientation(6);
    let sideways = &tagged[2..2 + EXIF_SEGMENT];
    let upside_down = &jpeg_with_orientation(3)[2..2 + EXIF_SEGMENT];
    let plain = [&tagged[..2], &tagged[2 + EXIF_SEGMENT..]].concat();
    let short = segment(0xE0, b"JFIF");

    let layouts = [
        ("no EXIF", with_header(&plain, &short), NoTransforms),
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
        assert_eq!(walked_jpeg_header(&bytes), None, "{layout}: the walk");
        assert_oriented(layout, &bytes, read);
        for packet in [b"<rdf:Description/>".as_slice(), XMP3] {
            let with_xmp = with_header(&bytes, &jpeg_xmp(packet));
            assert_eq!(walked_jpeg_header(&with_xmp), None, "{layout}: XMP");
            assert_oriented(layout, &with_xmp, read);
        }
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

#[test]
fn a_header_cut_before_its_scan_is_left_to_the_decoder() {
    let bytes = jpeg_with_orientation(6);
    let scan = bytes
        .windows(2)
        .position(|pair| pair == [0xFF, 0xDA])
        .expect("a scan header");
    let cut = &bytes[..scan];
    assert_eq!(walked_jpeg_header(cut), None);
    assert!(encoded_image_size(cut, None).is_err());
    assert_eq!(
        jpeg_orientation(cut),
        image::metadata::Orientation::NoTransforms
    );
}

type HeaderRead = Result<(u32, u32, image::metadata::Orientation), String>;

fn read(bytes: &[u8]) -> HeaderRead {
    encoded_image_size(bytes, None)
        .map(|(size, orientation)| (size.width, size.height, orientation))
        .map_err(|error| error.to_string())
}

fn read_of_the_whole(bytes: &[u8]) -> HeaderRead {
    let ImageHeader {
        size: (width, height),
        orientation,
        ..
    } = header_of(bytes).map_err(|error| error.to_string())?;
    Ok(if orientation_swaps_axes(orientation) {
        (height, width, orientation)
    } else {
        (width, height, orientation)
    })
}

fn camera_jpeg() -> Vec<u8> {
    let plain = jpeg_with_orientation(8);
    let (exif, rest) = plain[2..].split_at(EXIF_SEGMENT);
    let mut body = exif[4..].to_vec();
    body.extend_from_slice(&jpeg_with_orientation(6));
    let header = [segment(0xE1, &body), segment(0xE2, &[0x5A; 3_000])].concat();
    with_header(&[&plain[..2], rest].concat(), &header)
}

fn jpeg_files() -> Vec<Vec<u8>> {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/images");
    let mut files: Vec<Vec<u8>> = (1..=8).map(jpeg_with_orientation).collect();
    for entry in std::fs::read_dir(&fixtures).expect("fixtures") {
        let path = entry.expect("entry").path();
        if path.extension().is_some_and(|extension| extension == "jpg") {
            files.push(std::fs::read(&path).expect("fixture"));
        }
    }
    assert!(files.len() > 8, "the fixtures hold JPEG files");
    let progressive = "../../e2e_test/fixtures/images/dog.jpg";
    let progressive = Path::new(env!("CARGO_MANIFEST_DIR")).join(progressive);
    files.push(std::fs::read(progressive).expect("the progressive file"));
    files.push(camera_jpeg());
    files
}

#[test]
fn a_jpeg_s_header_reads_from_the_part_before_the_first_scan_as_from_the_whole() {
    let files = jpeg_files();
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

fn refusal_of_the_decoder(bytes: &[u8]) -> Option<String> {
    image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .expect("a cursor reads")
        .into_decoder()
        .err()
        .map(|error| MediaConnectorError::from(error).to_string())
}

fn broken_headers() -> Vec<(&'static str, Vec<u8>, &'static str)> {
    let plain = jpeg_with_orientation(1);
    let laid = |marker: u8, body: &[u8]| with_header(&plain, &segment(marker, body));
    let table = |info: u8, counts: &[(usize, u8)], symbols: &[u8]| {
        let mut by_length = [0_u8; 16];
        for &(length, count) in counts {
            by_length[length - 1] = count;
        }
        laid(0xC4, &[&[info][..], &by_length[..], symbols].concat())
    };
    let frame = |precision: u8, width: u8, sampling: u8, quantization: u8| {
        let body = [precision, 0, 2, 0, width, 1, 1, sampling, quantization];
        laid(0xC0, &body)
    };
    let scan = plain
        .windows(2)
        .position(|pair| pair == [0xFF, 0xDA])
        .expect("a scan header");
    let components = usize::from(plain[scan + 4]);
    let scan_byte = |offset: usize, byte: u8| {
        let mut bytes = plain.clone();
        bytes[scan + offset] = byte;
        bytes
    };
    vec![
        (
            "a Huffman class of 2",
            table(0x20, &[(1, 1)], &[0]),
            "Invalid DHT position 2",
        ),
        (
            "a Huffman index of 4",
            table(0x04, &[(1, 1)], &[0]),
            "Invalid DHT index 4",
        ),
        (
            "two codes of one bit",
            table(0x00, &[(1, 2)], &[0, 1]),
            "Bad Huffman Table",
        ),
        (
            "three codes of two bits behind one of one bit",
            table(0x10, &[(1, 1), (2, 3)], &[0, 1, 2, 3]),
            "Bad Huffman Table",
        ),
        (
            "a DC symbol of 16",
            table(0x00, &[(2, 1)], &[16]),
            "Bad Huffman Table",
        ),
        (
            "more Huffman symbols than the segment holds",
            table(0x00, &[(8, 9)], &[0; 4]),
            "Excessive Huffman table",
        ),
        (
            "bytes behind the last Huffman definition",
            table(0x00, &[(2, 1)], &[0, 0, 0, 0]),
            "Bogus Huffman table definition",
        ),
        (
            "257 Huffman symbols",
            table(0x00, &[(15, 255), (16, 2)], &[0; 257]),
            "excessive length",
        ),
        (
            "a quantization precision of 2",
            laid(0xDB, &[&[0x20][..], &[1; 192][..]].concat()),
            "Expected QT precision value",
        ),
        (
            "a quantization index of 4",
            laid(0xDB, &[&[0x04][..], &[1; 64][..]].concat()),
            "Too large table position for QT",
        ),
        (
            "a quantization table cut short",
            laid(0xDB, &[0; 64]),
            "Invalid QT table bytes left",
        ),
        (
            "a restart interval of four bytes",
            laid(0xDD, &[0; 4]),
            "Bad DRI length",
        ),
        (
            "a frame of twelve bits",
            frame(12, 4, 0x11, 0),
            "8-bit images",
        ),
        (
            "a second frame",
            frame(8, 4, 0x11, 0),
            "Two Start of Frame Markers",
        ),
        ("a frame with no width", frame(8, 0, 0x11, 0), "zero"),
        (
            "a horizontal factor of 3",
            frame(8, 4, 0x31, 0),
            "not a power of two",
        ),
        (
            "a vertical factor of 5",
            frame(8, 4, 0x15, 0),
            "Bogus Vertical Sampling Factor 5",
        ),
        (
            "a fifth quantization table of a frame",
            frame(8, 4, 0x11, 4),
            "Too large quantization number",
        ),
        (
            "an arithmetic conditioning segment",
            laid(0xCC, &[0; 2]),
            "is not supported",
        ),
        (
            "an end of image before the scan",
            with_header(&plain, &[0xFF, 0xD9]),
            "Premature End of image",
        ),
        (
            "an Adobe transform of 3",
            laid(0xEE, b"Adobe\0\x64\0\0\0\0\x03"),
            "Unknown Adobe colorspace 3",
        ),
        (
            "an Adobe segment cut short",
            laid(0xEE, b"Adobe\0\x64"),
            "Too short of a length for App14",
        ),
        (
            "a short extended XMP segment",
            laid(0xE1, b"http://ns.adobe.com/xmp/extension/\0abc"),
            "Too small Extended XMP segment",
        ),
        (
            "a scan header of a wrong length",
            scan_byte(3, plain[scan + 3] + 1),
            "Bad SOS length",
        ),
        (
            "a scan of a component the frame does not hold",
            scan_byte(5, 0x7F),
            "Invalid component id",
        ),
        (
            "a scan that names a component twice",
            scan_byte(7, plain[scan + 5]),
            "Duplicate ID",
        ),
        (
            "a spectral end of 64",
            scan_byte(6 + 2 * components, 64),
            "Invalid Se parameter 64",
        ),
        (
            "an approximation of 14 bits",
            scan_byte(7 + 2 * components, 0x0E),
            "Invalid Al parameter 14",
        ),
    ]
}

#[test]
fn a_broken_jpeg_header_is_refused_in_the_decoder_s_words() {
    let mut wrong = Vec::new();
    for (what, bytes, words) in broken_headers() {
        let refusal = refusal_of_the_decoder(&bytes);
        if !refusal
            .as_deref()
            .is_some_and(|refusal| refusal.contains(words))
        {
            wrong.push(format!(
                "{what}: the decoder says {refusal:?}, not {words:?}"
            ));
        }
        if read(&bytes).err() != refusal {
            wrong.push(format!("{what}: the header read says {:?}", read(&bytes)));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

fn header_by_the_decoder(
    bytes: &[u8],
) -> Result<((u32, u32), image::metadata::Orientation, image::ColorType), String> {
    let reader = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .expect("a cursor reads");
    let jpeg = reader.format() == Some(image::ImageFormat::Jpeg);
    let mut decoder = reader
        .into_decoder()
        .map_err(|error| MediaConnectorError::from(error).to_string())?;
    let orientation = walked_jpeg_header(bytes)
        .filter(|_| jpeg)
        .map(|header| header.orientation)
        .or_else(|| decoder.orientation().ok())
        .unwrap_or(image::metadata::Orientation::NoTransforms);
    Ok((decoder.dimensions(), orientation, decoder.color_type()))
}

#[test]
fn the_header_walk_states_the_size_the_decoder_reads_and_none_it_refuses() {
    let size = |bytes: &[u8]| walked_jpeg_header(bytes).and_then(|header| header.size);
    let (mut walked, mut decoded) = (0_usize, 0_usize);
    let mut check = |bytes: &[u8], what: &str| {
        let read = header_of(bytes)
            .map(|header| (header.size, header.orientation, header.color))
            .map_err(|error| error.to_string());
        assert_eq!(read, header_by_the_decoder(bytes), "{what}");
        match size(bytes) {
            Some(_) => walked += 1,
            None => decoded += 1,
        }
    };
    for (index, file) in jpeg_files().iter().enumerate() {
        assert!(
            size(file).is_some(),
            "file {index}: the walk states its size"
        );
        check(file, &format!("file {index}, whole"));
        let part = header_part(file).expect("a scan header").len();
        let step = part / 1024 + 1;
        for length in (0..part + 2).step_by(step) {
            let length = length.min(file.len());
            check(&file[..length], &format!("file {index}, cut at {length}"));
        }
        let mut changed = file.clone();
        for at in (0..part).step_by(step) {
            let kept = changed[at];
            let bytes = [
                0xFF,
                0x00,
                0xDA,
                0xC4,
                kept ^ 0x01,
                kept ^ 0x80,
                kept.wrapping_add(1),
            ];
            for byte in bytes {
                changed[at] = byte;
                check(&changed, &format!("file {index}, {byte:#04X} at {at}"));
            }
            changed[at] = kept;
        }
    }
    for (what, bytes, _) in broken_headers() {
        assert_eq!(size(&bytes), None, "{what}: no size from the walk");
    }
    assert!(
        walked > 0 && decoded > 0,
        "both roads: {walked} by the walk, {decoded} by the decoder"
    );
}

fn tiff_entry(tag: [u8; 2], kind: u16, count: u32, value: [u8; 4]) -> Vec<u8> {
    [
        &b"II*\0\x08\0\0\0\x01\0"[..],
        &tag,
        &kind.to_le_bytes(),
        &count.to_le_bytes(),
        &value,
        &[0; 4],
    ]
    .concat()
}

fn zlib(data: &[u8]) -> Vec<u8> {
    use std::io::Write as _;
    let mut encoder = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    encoder.write_all(data).expect("zlib write");
    encoder.finish().expect("zlib finish")
}

fn png_chunk(kind: [u8; 4], data: &[u8]) -> Vec<u8> {
    let len = u32::try_from(data.len()).expect("chunk length");
    let mut crc = flate2::Crc::new();
    crc.update(&kind);
    crc.update(data);
    [
        &len.to_be_bytes()[..],
        &kind,
        data,
        &crc.sum().to_be_bytes(),
    ]
    .concat()
}

fn png_text(kind: [u8; 4], key: &[u8], body: &[u8], compressed: bool) -> Vec<u8> {
    let payload = if compressed {
        zlib(body)
    } else {
        body.to_vec()
    };
    let data = if &kind == b"tEXt" {
        [key, &[0], &payload].concat()
    } else if &kind == b"zTXt" {
        [key, &[0, 0], &payload].concat()
    } else {
        [key, &[0, u8::from(compressed), 0, 0, 0], &payload].concat()
    };
    png_chunk(kind, &data)
}

fn raw_profile(exif: &[u8]) -> Vec<u8> {
    let hex: String = exif.iter().map(|b| format!("{b:02x}")).collect();
    let mut out = format!("\nexif\n{:8}\n", exif.len());
    for line in hex.as_bytes().chunks(72) {
        out.push_str(std::str::from_utf8(line).expect("hex"));
        out.push('\n');
    }
    out.into_bytes()
}

fn png_with(chunks: &[u8], after_idat: bool) -> Vec<u8> {
    let mut png = Vec::new();
    image::DynamicImage::ImageRgb8(sample())
        .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
        .expect("png");
    let marker: &[u8; 4] = if after_idat { b"IEND" } else { b"IDAT" };
    let at = png.windows(4).rposition(|w| w == marker).expect("chunk") - 4;
    [&png[..at], chunks, &png[at..]].concat()
}

fn webp(chunks: &[([u8; 4], &[u8])]) -> Vec<u8> {
    let riff = |fourcc: [u8; 4], payload: &[u8]| {
        let len = u32::try_from(payload.len()).expect("len");
        let pad: &[u8] = if payload.len() & 1 == 1 { &[0] } else { &[] };
        [&fourcc[..], &len.to_le_bytes(), payload, pad].concat()
    };
    let mut base = Vec::new();
    image::DynamicImage::ImageRgb8(sample())
        .write_to(
            &mut std::io::Cursor::new(&mut base),
            image::ImageFormat::WebP,
        )
        .expect("webp");
    let has_exif = chunks.iter().any(|(k, _)| k == b"EXIF");
    let has_xmp = chunks.iter().any(|(k, _)| k == b"XMP ");
    let flags = (u8::from(has_exif) << 3) | (u8::from(has_xmp) << 2);
    let mut body = [
        &b"WEBP"[..],
        &riff(*b"VP8X", &[flags, 0, 0, 0, 3, 0, 0, 1, 0, 0]),
        &base[12..],
    ]
    .concat();
    for &(kind, payload) in chunks {
        body.extend_from_slice(&riff(kind, payload));
    }
    let size = u32::try_from(body.len()).expect("size");
    [&b"RIFF"[..], &size.to_le_bytes(), &body].concat()
}

fn assert_oriented(label: &str, bytes: &[u8], expected: image::metadata::Orientation) {
    use image::metadata::Orientation::NoTransforms;

    let (size, orientation) = encoded_image_size(bytes, None).expect(label);
    let original = if is_jpeg(bytes) {
        decode_image_bytes(&jpeg(), None, TransparencyPolicy::KeepAlpha).expect("plain JPEG")
    } else {
        image::DynamicImage::ImageRgb8(sample())
    };
    let mut reference = original.clone();
    reference.apply_orientation(expected);
    assert_eq!(orientation, expected, "{label}: header orientation");
    assert_eq!(
        (size.width, size.height),
        reference.dimensions(),
        "{label}: header size"
    );
    for (hint, target) in [
        (Some(orientation), &reference),
        (None, &reference),
        (Some(NoTransforms), &original),
    ] {
        let img =
            decode_frame_bytes(bytes, None, TransparencyPolicy::KeepAlpha, hint).expect(label);
        assert_eq!(img.to_rgba8(), target.to_rgba8(), "{label} {hint:?}");
    }
}

const ATTR: &[u8] = br#"<rdf:Description tiff:Orientation="6"/>"#;
const XMP3: &[u8] = br#"<rdf:Description tiff:Orientation="3"/>"#;
const ELEM: &[u8] = b"<rdf:Description><tiff:Orientation>6</tiff:Orientation></rdf:Description>";
const RAW_KEY: &[u8] = b"Raw profile type exif";
const XMP_KEY: &[u8] = b"XML:com.adobe.xmp";

fn ixmp(x: &[u8]) -> Vec<u8> {
    png_text(*b"iTXt", XMP_KEY, x, false)
}

fn post(chunks: &[u8]) -> Vec<u8> {
    png_with(chunks, true)
}

#[test]
fn exif_precedence_over_xmp() {
    use image::metadata::Orientation::{NoTransforms, Rotate180, Rotate90};
    let jpg = jpeg();
    let exif = |t: &[u8]| png_chunk(*b"eXIf", t);
    let raw = |t: &[u8]| png_text(*b"zTXt", RAW_KEY, &raw_profile(&prefixed(t)), true);
    let jpeg_with = |parts: &[&[u8]]| with_header(&jpg, &parts.concat());
    let xmp = jpeg_xmp(ATTR);
    let make = tiff_entry([0x0F, 0x01], 2, 2, *b"A\0\0\0");
    let tiff9_be = b"MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x09\0\0\0\0\0\0";

    for (tag, expected) in [
        (make.as_slice(), Rotate90),
        (&tiff(0), NoTransforms),
        (&tiff(1), NoTransforms),
        (&tiff(9), NoTransforms),
        (tiff9_be, NoTransforms),
        (&tiff(3), Rotate180),
    ] {
        let app1 = segment(0xE1, &prefixed(tag));
        for (label, bytes) in [
            ("PNG eXIf", post(&[exif(tag), ixmp(ATTR)].concat())),
            ("PNG raw", post(&[raw(tag), ixmp(ATTR)].concat())),
            ("JPEG", jpeg_with(&[&app1, &xmp])),
            ("WebP", webp(&[(*b"EXIF", tag), (*b"XMP ", ATTR)])),
        ] {
            assert_oriented(&format!("{label} EXIF {tag:?} vs XMP"), &bytes, expected);
        }
    }

    let (six, three) = (tiff(6), tiff(3));
    for (label, bytes) in [
        ("JPEG XMP attr", with_header(&jpg, &xmp)),
        ("JPEG XMP elem", with_header(&jpg, &jpeg_xmp(ELEM))),
        ("WebP EXIF raw", webp(&[(*b"EXIF", &six)])),
        ("WebP EXIF pre", webp(&[(*b"EXIF", &prefixed(&six))])),
        ("WebP XMP attr", webp(&[(*b"XMP ", ATTR)])),
        ("WebP XMP elem", webp(&[(*b"XMP ", ELEM)])),
        (
            "WebP first EXIF",
            webp(&[(*b"EXIF", &six), (*b"EXIF", &three)]),
        ),
        (
            "WebP first EXIF beats later tagless EXIF",
            webp(&[(*b"EXIF", &six), (*b"EXIF", &make), (*b"XMP ", XMP3)]),
        ),
        (
            "WebP first XMP",
            webp(&[(*b"XMP ", ATTR), (*b"XMP ", XMP3)]),
        ),
    ] {
        assert_oriented(label, &bytes, Rotate90);
    }
    assert_oriented(
        "eXIf hides raw",
        &post(&[exif(&make), raw(&six)].concat()),
        NoTransforms,
    );
    assert_oriented(
        "last eXIf",
        &post(&[exif(&six), exif(&three)].concat()),
        Rotate180,
    );
    assert_oriented(
        "last XMP",
        &post(&[ixmp(ATTR), ixmp(XMP3)].concat()),
        Rotate180,
    );
}

#[test]
fn png_metadata_before_and_after_idat() {
    use image::metadata::Orientation::{NoTransforms, Rotate90};

    let six = tiff(6);
    let profile = raw_profile(&prefixed(&six));
    let upper = raw_profile(&six).to_ascii_uppercase();
    for (label, chunk) in [
        ("eXIf", png_chunk(*b"eXIf", &six)),
        ("zTXt raw", png_text(*b"zTXt", RAW_KEY, &profile, true)),
        ("tEXt raw", png_text(*b"tEXt", RAW_KEY, &profile, false)),
        (
            "tEXt bare upper",
            png_text(*b"tEXt", RAW_KEY, &upper, false),
        ),
        ("iTXt z raw", png_text(*b"iTXt", RAW_KEY, &profile, true)),
        ("iTXt XMP", ixmp(ATTR)),
        ("iTXt z XMP", png_text(*b"iTXt", XMP_KEY, ELEM, true)),
        ("tEXt XMP", png_text(*b"tEXt", XMP_KEY, ELEM, false)),
        ("zTXt XMP", png_text(*b"zTXt", XMP_KEY, ATTR, true)),
    ] {
        let mut corrupt = chunk.clone();
        *corrupt.last_mut().expect("CRC") ^= 1;
        for after in [false, true] {
            let case = format!("PNG {label} after IDAT={after}");
            assert_oriented(&case, &png_with(&chunk, after), Rotate90);
            assert_oriented(&case, &png_with(&corrupt, after), NoTransforms);
        }
    }
}

#[test]
fn png_xmp_orientations_and_malformed_metadata() {
    use image::metadata::Orientation::{NoTransforms, Rotate90};

    for tag in 1_u8..=8 {
        let expected = image::metadata::Orientation::from_exif(tag).expect("1..=8");
        for xmp in [
            format!(r#"<rdf:Description tiff:Orientation="{tag}"/>"#),
            format!("<rdf:Description tiff:Orientation='{tag}'/>"),
            format!("<tiff:Orientation>{tag}</tiff:Orientation>"),
        ] {
            let png = post(&ixmp(xmp.as_bytes()));
            assert_oriented(&xmp, &png, expected);
        }
    }

    for xmp in [
        &br#"<rdf:Description tiff:Orientation="0"/>"#[..],
        br#"<rdf:Description tiff:Orientation="9"/>"#,
        br#"<rdf:Description tiff:Orientation="60"/>"#,
        br#"<rdf:Description xtiff:Orientation="6"/>"#,
        b"</tiff:Orientation>6<x>",
        b"<tiff:Orientation>60</tiff:Orientation>",
        br#"<rdf:Description tiff:Orientation="9"/><tiff:Orientation>6</tiff:Orientation>"#,
    ] {
        assert_oriented("invalid XMP", &post(&ixmp(xmp)), NoTransforms);
    }
    for profile in [&b"no newlines"[..], b"\nexif\n32\nzzzz", b"\nexif\n32\n457"] {
        let png = post(&png_text(*b"tEXt", RAW_KEY, profile, false));
        assert_oriented("invalid raw profile", &png, NoTransforms);
    }
    let compressed = |text: &[u8]| post(&png_text(*b"iTXt", XMP_KEY, text, true));
    const LIMIT: usize = 1024 * 1024;
    let mut bomb = vec![b' '; LIMIT + 64];
    bomb.extend_from_slice(ATTR);
    let mut prefix = ATTR.to_vec();
    prefix.resize(LIMIT, b' ');
    assert_oriented("at text limit", &compressed(&prefix), Rotate90);
    prefix.push(b' ');
    for bad in [
        post(&png_chunk(*b"zTXt", b"Raw profile type exif\0\0bad zlib")),
        post(&png_chunk(
            *b"iTXt",
            b"XML:com.adobe.xmp\0\x01\0\0\0bad zlib",
        )),
        compressed(&bomb),
        compressed(&prefix),
    ] {
        assert_oriented("invalid compressed chunk", &bad, NoTransforms);
    }
}
