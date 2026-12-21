use super::super::*;

fn pnm() -> Vec<u8> {
    let mut file = b"P6\n2 1\n255\n".to_vec();
    file.extend_from_slice(&[255, 0, 0, 0, 0, 255]);
    file
}

fn farbfeld() -> Vec<u8> {
    let mut file = b"farbfeld".to_vec();
    file.extend_from_slice(&2u32.to_be_bytes());
    file.extend_from_slice(&1u32.to_be_bytes());
    for channel in [0xFFFFu16, 0, 0, 0xFFFF, 0, 0, 0xFFFF, 0xFFFF] {
        file.extend_from_slice(&channel.to_be_bytes());
    }
    file
}

fn qoi() -> Vec<u8> {
    let mut file = b"qoif".to_vec();
    file.extend_from_slice(&2u32.to_be_bytes());
    file.extend_from_slice(&1u32.to_be_bytes());
    file.extend_from_slice(&[3, 0, 0xFE, 255, 0, 0, 0xFE, 0, 0, 255]);
    file.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 1]);
    file
}

fn radiance_hdr() -> Vec<u8> {
    let mut file = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 2\n".to_vec();
    // A mantissa of 128 under an exponent of 129 is 1.0.
    file.extend_from_slice(&[128, 0, 0, 129, 0, 0, 128, 129]);
    file
}

fn dds() -> Vec<u8> {
    let mut file = vec![0u8; 128];
    file[..4].copy_from_slice(b"DDS ");
    for (at, value) in [
        (4, 124u32),
        (8, 0x1007),
        (12, 4),
        (16, 4),
        (76, 32),
        (80, 4),
    ] {
        file[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    file[84..88].copy_from_slice(b"DXT1");
    file.extend_from_slice(&[0x00, 0xF8, 0x1F, 0x00, 0, 0, 0, 0x40]);
    file
}

fn open_exr_signature() -> Vec<u8> {
    let mut file = vec![0x76, 0x2F, 0x31, 0x01, 0x02, 0x00, 0x00, 0x00];
    file.extend_from_slice(&[0; 24]);
    file
}

#[test]
fn each_named_container_decodes() {
    let files = [
        ("pnm", pnm(), (2, 1)),
        ("qoi", qoi(), (2, 1)),
        ("dds", dds(), (4, 4)),
    ];
    for (name, file, (width, height)) in files {
        let (size, _) = encoded_image_size(&file, None).expect(name);
        assert_eq!((size.width, size.height), (width, height), "{name}");
        let image = decode_image_bytes(&file, None, TransparencyPolicy::KeepAlpha)
            .expect(name)
            .to_rgb8();
        assert_eq!(image.dimensions(), (width, height), "{name}");
        assert_eq!(image.get_pixel(0, 0).0, [255, 0, 0], "{name}");
        assert_eq!(
            image.get_pixel(width - 1, height - 1).0,
            [0, 0, 255],
            "{name}"
        );
    }
}

#[test]
fn a_container_the_reference_loader_does_not_read_is_refused() {
    let files = [
        ("farbfeld", farbfeld()),
        ("hdr", radiance_hdr()),
        ("exr", open_exr_signature()),
    ];
    for (name, file) in files {
        assert!(encoded_image_size(&file, None).is_err(), "{name}");
        let refused = decode_image_bytes(&file, None, TransparencyPolicy::KeepAlpha);
        assert!(
            matches!(
                refused,
                Err(MediaConnectorError::Image(image::ImageError::Unsupported(
                    _
                )))
            ),
            "{name}: {refused:?}"
        );
    }
}

#[test]
fn a_file_without_a_signature_is_refused() {
    let mut file = vec![0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 1, 0, 24, 0];
    file.extend_from_slice(&[0, 0, 255, 255, 0, 0]);
    assert!(encoded_image_size(&file, None).is_err());
    assert!(decode_image_bytes(&file, None, TransparencyPolicy::KeepAlpha).is_err());
}
