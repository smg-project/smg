use super::super::*;
use crate::buffer_pool::BufferPool;

#[test]
fn png_colour_type_comes_from_the_header_alone() {
    let mut png = PNG_SIGNATURE.to_vec();
    png.extend_from_slice(&[0, 0, 0, 13]);
    png.extend_from_slice(b"IHDR");
    png.extend_from_slice(&[0, 0, 0, 1, 0, 0, 0, 1, 8, 2, 0, 0, 0]);
    assert_eq!(png_colour_type(&png), Some(PNG_COLOUR_TYPE_TRUECOLOUR));
    assert_eq!(png_colour_type(&png[..20]), None);
    assert_eq!(png_colour_type(b"RIFF\0\0\0\0WEBPVP8 "), None);
}

#[test]
fn the_blend_is_the_reference_loader_s() {
    // Pillow's paste through the alpha mask over (255, 255, 255).
    let rgba = image::RgbaImage::from_raw(
        4,
        1,
        vec![
            10, 20, 30, 255, 10, 20, 30, 0, 10, 20, 30, 128, 200, 100, 0, 1,
        ],
    )
    .expect("4x1 RGBA");
    let rgb = composite_over_white(&rgba);
    assert_eq!(
        rgb.as_raw(),
        &[10, 20, 30, 255, 255, 255, 132, 137, 142, 255, 254, 254]
    );
}

#[test]
fn opaque_images_pass_through_untouched() {
    for policy in [
        TransparencyPolicy::KeepAlpha,
        TransparencyPolicy::CompositeOverWhite,
        TransparencyPolicy::DropAlpha,
    ] {
        let grey = image::DynamicImage::new_luma8(2, 2);
        assert!(matches!(
            apply_transparency(grey, &[], policy),
            image::DynamicImage::ImageLuma8(_)
        ));
    }
}

#[test]
fn each_policy_treats_a_transparent_pixel_its_own_way() {
    let rgba = || {
        image::DynamicImage::ImageRgba8(
            image::RgbaImage::from_raw(2, 1, vec![0, 0, 0, 0, 10, 20, 30, 255]).expect("2x1 RGBA"),
        )
    };
    let white = apply_transparency(rgba(), &[], TransparencyPolicy::CompositeOverWhite);
    assert_eq!(white.to_rgb8().as_raw(), &[255, 255, 255, 10, 20, 30]);
    assert!(!white.color().has_alpha());
    let dropped = apply_transparency(rgba(), &[], TransparencyPolicy::DropAlpha);
    assert_eq!(dropped.to_rgb8().as_raw(), &[0, 0, 0, 10, 20, 30]);
    assert!(!dropped.color().has_alpha());
    let kept = apply_transparency(rgba(), &[], TransparencyPolicy::KeepAlpha);
    assert!(kept.color().has_alpha());
}

/// A 2x1 8-bit truecolour PNG (colour type 2) with the pixels (85, 170, 0)
/// and (40, 50, 60) and a `tRNS` key of (85, 170, 0).
const RGB_WITH_KEY: [u8; 90] = [
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00, 0x7b, 0x40, 0xe8,
    0xdd, 0x00, 0x00, 0x00, 0x06, 0x74, 0x52, 0x4e, 0x53, 0x00, 0x55, 0x00, 0xaa, 0x00, 0x00, 0x4a,
    0xba, 0x9f, 0x9c, 0x00, 0x00, 0x00, 0x0f, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0x63, 0x08, 0x5d,
    0xc5, 0xa0, 0x61, 0x64, 0x03, 0x00, 0x06, 0x6f, 0x01, 0x96, 0x7e, 0xe2, 0xa4, 0xaf, 0x00, 0x00,
    0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
];

/// The compositing loader takes a truecolour image with a colour key to
/// RGBA before it flattens, so the key pixel is laid over white; dropping
/// the alpha keeps its stored colour.
#[test]
fn a_truecolour_pngs_key_is_laid_over_white() {
    let rgb = |policy| {
        decode_image_bytes(&RGB_WITH_KEY, None, policy)
            .expect("a PNG")
            .to_rgb8()
            .into_raw()
    };
    assert_eq!(
        rgb(TransparencyPolicy::CompositeOverWhite),
        [255, 255, 255, 40, 50, 60]
    );
    assert_eq!(rgb(TransparencyPolicy::DropAlpha), [85, 170, 0, 40, 50, 60]);
}

/// A 2x1 16-bit truecolour PNG with the pixels (0x0012, 0x0034, 0x0056) and
/// (0x1234, 0x5678, 0x9abc) and a black `tRNS` key.
const RGB16_WITH_BLACK_KEY: [u8; 96] = [
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x01, 0x10, 0x02, 0x00, 0x00, 0x00, 0x2b, 0xd0, 0x34,
    0x9e, 0x00, 0x00, 0x00, 0x06, 0x74, 0x52, 0x4e, 0x53, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x6e,
    0xa6, 0x07, 0x91, 0x00, 0x00, 0x00, 0x15, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0x63, 0x60, 0x10,
    0x62, 0x30, 0x61, 0x08, 0x13, 0x32, 0x09, 0xab, 0x98, 0xb5, 0x07, 0x00, 0x0b, 0x21, 0x03, 0x07,
    0x89, 0xa5, 0xf2, 0x0d, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
];

/// A 2x1 16-bit greyscale PNG with the samples 0x0030 and 0x0064 and a
/// `tRNS` key of 0x0130.
const GREY16_WITH_KEY: [u8; 84] = [
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x01, 0x10, 0x00, 0x00, 0x00, 0x00, 0x81, 0xd9, 0xfc,
    0x15, 0x00, 0x00, 0x00, 0x02, 0x74, 0x52, 0x4e, 0x53, 0x01, 0x30, 0x49, 0x51, 0xcc, 0xd5, 0x00,
    0x00, 0x00, 0x0d, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0x63, 0x60, 0x30, 0x60, 0x48, 0x01, 0x00,
    0x00, 0xf9, 0x00, 0x95, 0x74, 0x48, 0x6f, 0x91, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44,
    0xae, 0x42, 0x60, 0x82,
];

/// At 16 bits a sample the compositing loader matches the low bytes of the
/// key against the narrowed samples: the first pixel narrows to black, the
/// key's low bytes, so it is laid over white though the decoder keeps it.
#[test]
fn a_sixteen_bit_truecolour_key_is_matched_on_the_narrowed_samples() {
    let rgb = |policy| {
        decode_image_bytes(&RGB16_WITH_BLACK_KEY, None, policy)
            .expect("a PNG")
            .to_rgb8()
            .into_raw()
    };
    assert_eq!(
        rgb(TransparencyPolicy::CompositeOverWhite),
        [255, 255, 255, 18, 86, 154]
    );
    assert_eq!(rgb(TransparencyPolicy::DropAlpha), [0, 0, 0, 18, 86, 154]);
}

/// The same for greyscale: 0x0030 clips to 48, the low byte of the key.
#[test]
fn a_sixteen_bit_grey_key_is_matched_on_the_clipped_samples() {
    let rgb = |policy| {
        decode_image_bytes(&GREY16_WITH_KEY, None, policy)
            .expect("a PNG")
            .to_rgb8()
            .into_raw()
    };
    assert_eq!(
        rgb(TransparencyPolicy::CompositeOverWhite),
        [255, 255, 255, 100, 100, 100]
    );
    assert_eq!(
        rgb(TransparencyPolicy::DropAlpha),
        [48, 48, 48, 100, 100, 100]
    );
}

/// The reference's integer blend of one pixel over white.
fn blend(px: [u8; 4]) -> [u8; 3] {
    let alpha = u32::from(px[3]);
    [px[0], px[1], px[2]].map(|c| ((u32::from(c) * alpha + 255 * (255 - alpha) + 127) / 255) as u8)
}

/// A loop of the blend: `pixels` over white into `out`, three bytes a pixel.
type Blend = fn(&[[u8; 4]], &mut [u8]);

/// The two loops of the blend and the entry that selects between them, each
/// called directly, so that both loops hold whichever one this core selects:
/// the table read, the arithmetic of the AVX2 clone (built here for the
/// baseline target) and the selected clone.
const BLENDS: &[(&str, Blend)] = &[
    ("the table", blend_over_white_by_table),
    #[cfg(target_arch = "x86_64")]
    ("the arithmetic", blend_over_white_by_arithmetic),
    ("the selected clone", blend_over_white),
];

/// Each of [`BLENDS`] writes the reference's blend of `pixels`.
fn assert_each_blend(pixels: &[[u8; 4]]) {
    for (name, blend_into) in BLENDS {
        let mut out = vec![0; 3 * pixels.len()];
        blend_into(pixels, &mut out);
        for (rgb, px) in out.as_chunks::<3>().0.iter().zip(pixels) {
            assert_eq!(*rgb, blend(*px), "{px:?} of {} by {name}", pixels.len());
        }
    }
}

/// Every channel value at every alpha, 65,536 pixels, with the alpha of
/// each pixel apart from both its neighbors': value `i % 256`, alpha
/// `(i / 256 + 97 * value) % 256`. Red is the value and green its
/// complement, so each pixel has a channel at 127 or under, which a blend at
/// a neighbor's alpha moves by 48 or more.
#[cfg(target_arch = "x86_64")]
fn every_value_at_every_alpha_neighbors_apart() -> Vec<[u8; 4]> {
    (0..65_536_usize)
        .map(|i| {
            let value = (i % 256) as u8;
            let alpha = ((i / 256 + 97 * usize::from(value)) % 256) as u8;
            [value, !value, value ^ 0x5a, alpha]
        })
        .collect()
}

/// `want` blends `pixels` as `got` does, pixel by pixel, the first one apart
/// named with its place in its group of eight.
#[cfg(target_arch = "x86_64")]
fn assert_blended_alike(pixels: &[[u8; 4]], got: &[u8], want: &[u8], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    let pairs = got.as_chunks::<3>().0.iter().zip(want.as_chunks::<3>().0);
    for (i, ((got, want), px)) in pairs.zip(pixels).enumerate() {
        assert_eq!(got, want, "{px:?} at {i} (place {} of 8), {what}", i % 8);
    }
}

/// The 256-bit words of eight pixels: on a core with AVX2 (and a build
/// without it on for all of its code) they take every whole group of eight
/// and write the reference's blend of each of its pixels, and nothing behind
/// the last group; elsewhere they take none and write nothing. Every length
/// up to two groups and a tail from pixel 12,345 on, and two lengths that
/// hold every channel value at every alpha; neighbors' alphas differ
/// throughout.
#[cfg(target_arch = "x86_64")]
#[test]
fn the_words_of_eight_pixels_blend_every_whole_group() {
    let pixels = every_value_at_every_alpha_neighbors_apart();
    let kernel = std::arch::is_x86_feature_detected!("avx2") && !cfg!(target_feature = "avx2");
    for len in (0..=23).chain([pixels.len() - 5, pixels.len()]) {
        let start = (pixels.len() - len).min(12_345);
        let pixels = &pixels[start..start + len];
        let mut out = vec![0x5a; 3 * len];
        let done = blend_avx2::in_eights(pixels, &mut out);
        assert_eq!(done, if kernel { len / 8 * 8 } else { 0 }, "of {len}");
        let (blended, behind) = out.split_at(3 * done);
        let want: Vec<u8> = pixels[..done].iter().flat_map(|px| blend(*px)).collect();
        assert_blended_alike(pixels, blended, &want, &format!("of {len}"));
        assert!(
            behind.iter().all(|&byte| byte == 0x5a),
            "behind the groups of {len}"
        );
    }
}

/// The two forms of the blend are held equal on any core: the table, which
/// the clone without AVX2 reads, called directly, against the AVX2 clone's
/// form, the words of eight pixels and the arithmetic behind them (on a core
/// without AVX2 the words take no pixel, and the arithmetic alone is held to
/// the table). Every channel value at every alpha in each of the eight
/// places of a group, and every length from 0 to 40 from each place.
#[cfg(target_arch = "x86_64")]
#[test]
fn the_table_and_the_words_blend_alike_in_every_place() {
    let by_words = |pixels: &[[u8; 4]]| {
        let mut out = vec![0; 3 * pixels.len()];
        let done = blend_avx2::in_eights(pixels, &mut out);
        let (_, rest) = pixels.split_at(done);
        let (_, rest_out) = out.split_at_mut(3 * done);
        blend_over_white_by_arithmetic(rest, rest_out);
        out
    };
    let by_table = |pixels: &[[u8; 4]]| {
        let mut out = vec![0; 3 * pixels.len()];
        blend_over_white_by_table(pixels, &mut out);
        out
    };
    let mut pixels = every_value_at_every_alpha_neighbors_apart();
    for place in 0..8 {
        let (got, want) = (by_words(&pixels), by_table(&pixels));
        assert_blended_alike(&pixels, &got, &want, &format!("moved by {place}"));
        // Each pixel one place on in its group (65,536 is a multiple of 8).
        pixels.rotate_right(1);
    }
    for start in 0..8 {
        for len in 0..=40 {
            let pixels = &pixels[start..start + len];
            let what = format!("{len} from place {start}");
            assert_blended_alike(pixels, &by_words(pixels), &by_table(pixels), &what);
        }
    }
}

/// Every channel value at every alpha, 65,536 pixels: the composite and each
/// loop of the blend are the reference's blend.
#[test]
fn the_blend_holds_for_every_value_at_every_alpha() {
    let rgba = image::RgbaImage::from_fn(256, 256, |value, alpha| {
        image::Rgba([value as u8, !(value as u8), value as u8 ^ 0x5a, alpha as u8])
    });
    let rgb = composite_over_white(&rgba);
    let (blended, _) = rgb.as_raw().as_chunks::<3>();
    let (pixels, _) = rgba.as_raw().as_chunks::<4>();
    assert_eq!(blended.len(), pixels.len());
    for (out, px) in blended.iter().zip(pixels) {
        assert_eq!(*out, blend(*px), "{px:?}");
    }
    assert_each_blend(pixels);
}

/// Every row length from 1 to 131 pixels, the first pixel never opaque: the
/// pixels behind the last full vector of a row are blended like the rest, by
/// the composite and by each loop of the blend.
#[test]
fn the_blend_holds_in_the_tail_behind_full_vectors() {
    for width in 1..=131 {
        let rgba = image::RgbaImage::from_fn(width, 1, |x, _| {
            let value = (x * 7 + width) as u8;
            image::Rgba([value, !value, value ^ 0x5a, (x * 37 + width) as u8])
        });
        let rgb = composite_over_white(&rgba);
        let (blended, _) = rgb.as_raw().as_chunks::<3>();
        let (pixels, _) = rgba.as_raw().as_chunks::<4>();
        assert_eq!(blended.len(), pixels.len());
        for (out, px) in blended.iter().zip(pixels) {
            assert_eq!(*out, blend(*px), "{px:?} in a row of {width}");
        }
        assert_each_blend(pixels);
    }
}

/// The same four pixels in a container seven bytes longer than the image:
/// the composite ends at the image's pixels.
#[test]
fn the_blend_ends_at_the_images_pixels() {
    let mut container = vec![
        10, 20, 30, 255, 10, 20, 30, 0, 10, 20, 30, 128, 200, 100, 0, 1,
    ];
    container.extend_from_slice(&[9; 7]);
    let rgba = image::RgbaImage::from_raw(4, 1, container).expect("4x1 RGBA");
    let rgb = composite_over_white(&rgba);
    assert_eq!(
        rgb.as_raw(),
        &[10, 20, 30, 255, 255, 255, 132, 137, 142, 255, 254, 254]
    );
}

/// A 320x320 image, 307,200 bytes of output (the pool's 512 KiB class): the
/// composite is written into a buffer of the pool, where a debug build's
/// buffer arrives holding the sentinel, and the image returns that buffer.
#[test]
fn the_composite_is_written_into_a_pool_buffer() {
    static MINE: BufferPool = BufferPool::new();
    buffer_pool::with_pool(&MINE, || {
        let rgba = image::RgbaImage::from_fn(320, 320, |x, y| {
            image::Rgba([x as u8, y as u8, (x ^ y) as u8, (x + y) as u8])
        });
        let rgb = composite_over_white(&rgba);
        let (blended, _) = rgb.as_raw().as_chunks::<3>();
        let (pixels, _) = rgba.as_raw().as_chunks::<4>();
        assert_eq!(blended.len(), pixels.len());
        assert!(blended
            .iter()
            .zip(pixels)
            .all(|(out, px)| *out == blend(*px)));
        buffer_pool::recycle_image(image::DynamicImage::ImageRgb8(rgb));
        assert_eq!(MINE.held(), 512 << 10);
    });
}
