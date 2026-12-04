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
    let total = AtomicUsize::new(0);
    let reserve: &ByteReservation<'_> = &|charge| {
        total.fetch_add(charge, Ordering::Relaxed);
        Ok(())
    };
    read_image_header(bytes, None, TransparencyPolicy::KeepAlpha, Some(reserve)).expect("header");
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
fn a_jpeg_the_walk_reads_no_frame_of_charges_eight_bytes_a_pixel_beside_its_pixels() {
    let mut bytes = header(0xC0, 3);
    bytes.splice(
        2..2,
        [
            0xFF, 0xE0, 0x00, 0x06, b'J', b'F', b'I', b'F', 0xFF, 0xFE, 0x00, 0x04, b'x', b'x',
        ],
    );
    assert_eq!(walked_jpeg_header(&bytes), None);
    assert_eq!(charged(&bytes), PIXELS + 64 * 64 * 8);
}
