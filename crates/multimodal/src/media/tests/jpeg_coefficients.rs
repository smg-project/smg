//! A JPEG decode that holds the coefficients of its whole frame (a
//! progressive frame, or one whose first scan leaves out a component) has them
//! charged to the request beside its pixels by the header read.

use std::sync::atomic::{AtomicUsize, Ordering};

use super::super::*;

/// The pixels of a 64 by 64 frame, three bytes each.
const PIXELS: usize = 64 * 64 * 3;

/// A 64 by 64 frame of three components, the first sampled twice across and
/// down, behind the frame marker `sof`, and a first scan header that names the
/// first `parts` of them.
fn header(sof: u8, parts: u8) -> Vec<u8> {
    let mut bytes = vec![
        0xFF, 0xD8, 0xFF, sof, 0x00, 0x11, 0x08, 0x00, 0x40, 0x00, 0x40, 0x03,
    ];
    bytes.extend_from_slice(&[0x01, 0x22, 0x00, 0x02, 0x11, 0x00, 0x03, 0x11, 0x00]);
    bytes.extend_from_slice(&[0xFF, 0xDA, 0x00, 6 + 2 * parts, parts]);
    for part in [[0x01, 0x00], [0x02, 0x11], [0x03, 0x11]]
        .iter()
        .take(usize::from(parts))
    {
        bytes.extend_from_slice(part);
    }
    bytes.extend_from_slice(&[0x00, 0x00, 0x00]);
    bytes
}

fn charged(bytes: &[u8]) -> usize {
    charged_capped(bytes, None)
}

/// [`charged`] with a cap on the long side.
fn charged_capped(bytes: &[u8], cap: Option<u32>) -> usize {
    let total = AtomicUsize::new(0);
    let reserve: &ByteReservation<'_> = &|charge| {
        total.fetch_add(charge, Ordering::Relaxed);
        Ok(())
    };
    read_image_header(bytes, cap, TransparencyPolicy::KeepAlpha, Some(reserve)).expect("header");
    total.load(Ordering::Relaxed)
}

#[test]
fn a_progressive_jpeg_charges_its_coefficients_beside_its_pixels() {
    assert_eq!(charged(&header(0xC0, 3)), PIXELS);
    // 8 by 8 blocks of the first component, 4 by 4 of each other, 128 bytes
    // a block.
    assert_eq!(charged(&header(0xC2, 3)), PIXELS + (64 + 16 + 16) * 128);
}

#[test]
fn a_jpeg_whose_first_scan_leaves_out_a_component_charges_its_coefficients() {
    assert_eq!(charged(&header(0xC0, 1)), PIXELS + (64 + 16 + 16) * 128);
}

/// An `APP0` segment of length 6 leaves the header to the decoder, whose parse
/// takes the comment segment behind it as part of it; the walk reads no frame.
#[test]
fn a_jpeg_the_walk_reads_no_frame_of_charges_the_most_a_frame_of_its_size_holds() {
    let mut bytes = header(0xC0, 3);
    bytes.splice(
        2..2,
        [
            0xFF, 0xE0, 0x00, 0x06, b'J', b'F', b'I', b'F', 0xFF, 0xFE, 0x00, 0x04, b'x', b'x',
        ],
    );
    assert_eq!(walked_jpeg_header(&bytes), None);
    // Four components at the largest factors: 8 by 9 blocks each, the rows
    // padded to whole groups of three.
    assert_eq!(charged(&bytes), PIXELS + 4 * 8 * 9 * 128);
}

/// Where the walk reads no frame, the decoder can report a frame other than
/// the one libjpeg-turbo decodes by the segment lengths: here an 8 by 8 frame
/// inside a comment behind an `APP0` of length 6, before the 64 by 64 frame of
/// [`header`]. The charge reads the frame the decode reads; the planned size
/// stays the decoder's.
#[test]
fn a_jpeg_charges_the_frame_its_decode_reads_where_the_decoder_reports_another() {
    let mut inner = header(0xC0, 3);
    inner[8] = 0x08;
    inner[10] = 0x08;
    inner.drain(..2);
    let mut bytes = vec![0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x06, b'J', b'F', b'I', b'F'];
    bytes.extend_from_slice(&[0xFF, 0xFE, 0x00, 2 + inner.len() as u8]);
    bytes.extend_from_slice(&inner);
    bytes.extend_from_slice(&header(0xC0, 3)[2..]);
    assert_eq!(walked_jpeg_header(&bytes), None);
    assert_eq!(header_of(&bytes).expect("header").size, (8, 8));
    assert_eq!(charged(&bytes), PIXELS + 4 * 8 * 9 * 128);
}

/// Under a cap on the long side the charge reads the same frame: here the
/// decoder reports an 8 by 8 frame of one component and the decode reads the
/// 64 by 64 frame of [`header`].
#[test]
fn a_capped_jpeg_charges_the_frame_its_decode_reads() {
    let inner = [
        0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x08, 0x00, 0x08, 0x01, 0x01, 0x11, 0x00, 0xFF, 0xDA,
        0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00,
    ];
    let mut bytes = vec![0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x06, b'J', b'F', b'I', b'F'];
    bytes.extend_from_slice(&[0xFF, 0xFE, 0x00, 2 + inner.len() as u8]);
    bytes.extend_from_slice(&inner);
    bytes.extend_from_slice(&header(0xC0, 3)[2..]);
    assert_eq!(walked_jpeg_header(&bytes), None);
    let header = header_of(&bytes).expect("header");
    assert_eq!((header.size, header.color), ((8, 8), image::ColorType::L8));
    // The output and the scratch of the resize of the 64 by 64 frame.
    assert_eq!(
        charged_capped(&bytes, Some(40)),
        PIXELS + 40 * 40 * 3 + 64 * 40 * 16
    );
}

/// Where the frame the decoder reports and the frame the decode reads differ
/// in shape, each term of the charge reads the larger of the two: the blocks a
/// frame is padded to follow its sides, not its pixel count. Here a 64 by 64
/// frame and one 1 pixel wide and 4000 high, each in turn inside the comment.
#[test]
fn a_jpeg_charges_each_term_the_larger_of_its_two_frames() {
    let square = header(0xC0, 3);
    let mut narrow = header(0xC0, 3);
    narrow.splice(7..11, [0x0F, 0xA0, 0x00, 0x01]);
    for (reported, read, size) in [(&square, &narrow, (64, 64)), (&narrow, &square, (1, 4000))] {
        let inner = &reported[2..];
        let mut bytes = vec![0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x06, b'J', b'F', b'I', b'F'];
        bytes.extend_from_slice(&[0xFF, 0xFE, 0x00, 2 + inner.len() as u8]);
        bytes.extend_from_slice(inner);
        bytes.extend_from_slice(&read[2..]);
        assert_eq!(walked_jpeg_header(&bytes), None);
        assert_eq!(header_of(&bytes).expect("header").size, size);
        // The pixels of the square frame; four components at the largest
        // factors of the narrow one, 4 by 501 blocks each.
        assert_eq!(charged(&bytes), PIXELS + 4 * 4 * 501 * 128);
    }
}

/// The walk reads a length behind a restart marker, where libjpeg-turbo takes
/// the marker alone and decodes the frame inside that length: here the
/// progressive frame of [`header`], then an 8 by 8 frame the walk reads. The
/// charge holds the pixels of the frame the decode reads and the most a frame
/// of its size holds.
#[test]
fn a_jpeg_charges_the_frame_its_decode_reads_where_the_walk_reads_another() {
    let mut walked = header(0xC0, 3);
    walked[8] = 0x08;
    walked[10] = 0x08;
    let mut inner = header(0xC2, 3);
    inner.drain(..2);
    let mut bytes = vec![0xFF, 0xD8, 0xFF, 0xD0, 0x00, 2 + inner.len() as u8];
    bytes.extend_from_slice(&inner);
    bytes.extend_from_slice(&walked[2..]);
    assert_eq!(
        walked_jpeg_header(&bytes).and_then(|header| header.size),
        Some((8, 8))
    );
    // Four components at the largest factors: 8 by 9 blocks each, the rows
    // padded to whole groups of three.
    assert_eq!(charged(&bytes), PIXELS + 4 * 8 * 9 * 128);
}

/// The two frames of the case above can have the same sides: here the frame
/// the walk reads behind the restart marker is a baseline frame of 64 by 64
/// too. The walk's count is of that frame, so the charge holds the most a
/// frame of those sides holds.
#[test]
fn a_jpeg_charges_the_coefficients_its_decode_reads_where_the_walk_reads_a_frame_of_its_sides() {
    let mut inner = header(0xC2, 3);
    inner.drain(..2);
    let mut bytes = vec![0xFF, 0xD8, 0xFF, 0xD0, 0x00, 2 + inner.len() as u8];
    bytes.extend_from_slice(&inner);
    bytes.extend_from_slice(&header(0xC0, 3)[2..]);
    assert_eq!(
        walked_jpeg_header(&bytes).and_then(|header| header.size),
        Some((64, 64))
    );
    assert_eq!(charged(&bytes), PIXELS + 4 * 8 * 9 * 128);
}

/// libjpeg-turbo writes a frame of four components four bytes a pixel before
/// it narrows them, so its pixels are charged four bytes each, whether the walk
/// reads the frame or leaves the header to the decoder.
#[test]
fn a_jpeg_of_four_components_charges_four_bytes_a_pixel() {
    let mut bytes = vec![
        0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x14, 0x08, 0x00, 0x40, 0x00, 0x40, 0x04,
    ];
    for id in 1..=4 {
        bytes.extend_from_slice(&[id, 0x11, 0x00]);
    }
    bytes.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x0E, 0x04]);
    for id in 1..=4 {
        bytes.extend_from_slice(&[id, 0x00]);
    }
    bytes.extend_from_slice(&[0x00, 0x00, 0x00]);
    let walked = walked_jpeg_header(&bytes).expect("walked");
    assert_eq!(walked.size, Some((64, 64)));
    assert_eq!(charged(&bytes), 64 * 64 * 4);
    assert_eq!(
        charged_capped(&bytes, Some(40)),
        64 * 64 * 4 + 40 * 40 * 3 + 64 * 12
    );

    bytes.splice(
        2..2,
        [
            0xFF, 0xE0, 0x00, 0x06, b'J', b'F', b'I', b'F', 0xFF, 0xFE, 0x00, 0x04, b'x', b'x',
        ],
    );
    assert_eq!(walked_jpeg_header(&bytes), None);
    assert_eq!(charged(&bytes), 64 * 64 * 4 + 4 * 8 * 9 * 128);
}

/// Where the walk reads no frame of a narrow image, the charge still covers
/// every block a frame of that size is padded to: here the progressive frame
/// of [`header`] one pixel wide and 32768 high.
#[test]
fn a_narrow_jpeg_the_walk_reads_no_frame_of_charges_its_padded_blocks() {
    let mut read = header(0xC2, 3);
    read.splice(7..11, [0x80, 0x00, 0x00, 0x01]);
    let pixels = 32_768 * 3;
    // 2 by 4096 blocks of the first component, 1 by 2048 of each other.
    assert_eq!(charged(&read), pixels + (2 * 4096 + 2 * 2048) * 128);
    let mut unread = read.clone();
    unread.splice(
        2..2,
        [
            0xFF, 0xE0, 0x00, 0x06, b'J', b'F', b'I', b'F', 0xFF, 0xFE, 0x00, 0x04, b'x', b'x',
        ],
    );
    assert_eq!(walked_jpeg_header(&unread), None);
    // Four components at the largest factors: 4 by 4098 blocks each.
    assert_eq!(charged(&unread), pixels + 4 * 4 * 4098 * 128);
}

/// Where the walk reads no frame of a JPEG its orientation tag turns, the
/// charge covers the blocks of the frame as stored, which the decoder fills
/// before the turn: here the progressive frame of [`header`] one pixel wide
/// and 64 high, read as 64 by 1.
#[test]
fn a_jpeg_stored_sideways_charges_the_blocks_of_the_frame_it_stores() {
    let mut bytes = header(0xC2, 3);
    bytes.splice(7..11, [0x00, 0x40, 0x00, 0x01]);
    // An EXIF segment of one entry, the orientation tag 0x0112 with value 6,
    // then an APP0 segment of length 6: the decoder reads a tag laid ahead of
    // that segment, and the walk reads no frame.
    let mut segments = vec![0xFF, 0xE1, 0x00, 0x22];
    segments.extend_from_slice(b"Exif\0\0II*\0\x08\0\0\0\x01\0");
    segments.extend_from_slice(&[0x12, 0x01, 0x03, 0x00, 0x01, 0x00, 0x00, 0x00]);
    segments.extend_from_slice(&[0x06, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
    segments.extend_from_slice(&[
        0xFF, 0xE0, 0x00, 0x06, b'J', b'F', b'I', b'F', 0xFF, 0xFE, 0x00, 0x04, b'x', b'x',
    ]);
    bytes.splice(2..2, segments);
    assert_eq!(walked_jpeg_header(&bytes), None);
    assert_eq!(
        encoded_image_size(&bytes, None).expect("size"),
        (
            ImageSize::new(64, 1),
            image::metadata::Orientation::Rotate90
        )
    );
    let pixels = 64 * 3;
    // Four components at the largest factors: 4 by 9 blocks each, the one
    // column padded to a group of four and the eight rows to a group of three.
    assert_eq!(charged(&bytes), pixels + 4 * 4 * 9 * 128);
}

/// A segment the walk leaves to the decoder (an `APP14` body shorter than
/// the Adobe tag, which the decoder steps over) takes the size from the walk
/// but not the frame read behind it: its own count stands, none for a
/// baseline frame whose first scan names every component.
#[test]
fn a_segment_left_to_the_decoder_keeps_the_count_of_the_frame_behind_it() {
    for (sof, coefficients) in [(0xC0, 0), (0xC2, (64 + 16 + 16) * 128)] {
        let mut bytes = header(sof, 3);
        bytes.splice(2..2, [0xFF, 0xEE, 0x00, 0x06, b'A', b'd', b'o', b'b']);
        assert_eq!(charged(&bytes), PIXELS + coefficients);
    }
}

#[test]
fn a_decode_holds_to_its_limit_the_coefficients_the_header_read_charges() {
    // 8 by 8 blocks of the first component, 4 by 4 of each other, 128 bytes
    // a block, for a progressive frame and a first scan short of a component;
    // none for a frame whose first scan names every component.
    for (bytes, coefficients) in [
        (header(0xC0, 3), 0),
        (header(0xC0, 1), (64 + 16 + 16) * 128),
        (header(0xC2, 3), (64 + 16 + 16) * 128),
    ] {
        assert_eq!(decode_coefficients(&bytes), coefficients);
        assert_eq!(charged(&bytes), PIXELS + coefficients);
    }
    assert_eq!(decode_coefficients(b"\x89PNG\r\n\x1a\n"), 0);
}

/// A progressive frame whose pixels fit the decode's allocation limit, and
/// whose pixels and coefficients together do not, is refused at the
/// reservation, before the frame is decoded.
#[test]
fn a_decode_refuses_a_frame_whose_coefficients_pass_the_limit_beside_its_pixels() {
    // 10240 by 10240: 300 MiB of pixels and as much again of coefficients
    // (1280 by 1280 blocks of the first component, 640 by 640 of each other,
    // 128 bytes a block) against the limit of 512 MiB. The end marker stands
    // right behind the first scan header.
    let mut bytes = header(0xC2, 3);
    bytes[7..11].copy_from_slice(&[0x28, 0x00, 0x28, 0x00]);
    bytes.extend_from_slice(&[0xFF, 0xD9]);
    let decoded = decode_frame_bytes(&bytes, None, TransparencyPolicy::KeepAlpha, None);
    assert!(
        matches!(
            decoded,
            Err(MediaConnectorError::Image(image::ImageError::Limits(_)))
        ),
        "expected the crate's limit error, got {:?}",
        decoded.map(|image| (image.width(), image.height()))
    );
}
