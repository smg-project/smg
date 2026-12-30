use std::sync::atomic::{AtomicUsize, Ordering};

use super::super::*;

const PIXELS: usize = 64 * 64 * 3;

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
    assert_eq!(charged(&header(0xC2, 3)), PIXELS + (64 + 16 + 16) * 128);
}

#[test]
fn a_jpeg_whose_first_scan_leaves_out_a_component_charges_its_coefficients() {
    assert_eq!(charged(&header(0xC0, 1)), PIXELS + (64 + 16 + 16) * 128);
}

/// An `APP0` segment of length 6 leaves the header to the decoder, whose parse takes the
/// comment segment behind it as part of it; the walk reads no frame.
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
    assert_eq!(charged(&bytes), PIXELS + 4 * 8 * 9 * 128);
}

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
    assert_eq!(
        charged_capped(&bytes, Some(40)),
        PIXELS + 40 * 40 * 3 + 64 * 40 * 16
    );
}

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
        assert_eq!(charged(&bytes), PIXELS + 4 * 4 * 501 * 128);
    }
}

/// The walk reads a length behind a restart marker; libjpeg-turbo takes the marker alone and
/// decodes the frame inside. The charge holds its pixels and the most a frame of its size holds.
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
    assert_eq!(charged(&bytes), PIXELS + 4 * 8 * 9 * 128);
}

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

/// libjpeg-turbo writes a four-component frame at four bytes a pixel before it narrows it, so
/// its pixels are charged four bytes each, whether or not the walk reads the frame.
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

#[test]
fn a_narrow_jpeg_the_walk_reads_no_frame_of_charges_its_padded_blocks() {
    let mut read = header(0xC2, 3);
    read.splice(7..11, [0x80, 0x00, 0x00, 0x01]);
    let pixels = 32_768 * 3;
    assert_eq!(charged(&read), pixels + (2 * 4096 + 2 * 2048) * 128);
    let mut unread = read.clone();
    unread.splice(
        2..2,
        [
            0xFF, 0xE0, 0x00, 0x06, b'J', b'F', b'I', b'F', 0xFF, 0xFE, 0x00, 0x04, b'x', b'x',
        ],
    );
    assert_eq!(walked_jpeg_header(&unread), None);
    assert_eq!(charged(&unread), pixels + 4 * 4 * 4098 * 128);
}

#[test]
fn a_jpeg_stored_sideways_charges_the_blocks_of_the_frame_it_stores() {
    let mut bytes = header(0xC2, 3);
    bytes.splice(7..11, [0x00, 0x40, 0x00, 0x01]);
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
    assert_eq!(charged(&bytes), pixels + 4 * 4 * 9 * 128);
}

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

#[test]
fn a_decode_refuses_a_frame_whose_coefficients_pass_the_limit_beside_its_pixels() {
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
