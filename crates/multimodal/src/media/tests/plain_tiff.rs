use image::{
    codecs::tiff::{TiffDecoder, TiffEncoder},
    ImageDecoder, ImageEncoder,
};

use super::super::*;
use crate::buffer_pool::BufferPool;

/// Encodes an RGB8 image using the `image` crate's `TiffEncoder`.
fn encode_tiff_rgb8(width: u32, height: u32) -> Vec<u8> {
    let pixels: Vec<u8> = (0..(width as usize) * (height as usize) * 3)
        .map(|i| ((i * 37 + 13) % 251) as u8)
        .collect();
    let mut out = std::io::Cursor::new(Vec::new());
    TiffEncoder::new(&mut out)
        .write_image(&pixels, width, height, image::ExtendedColorType::Rgb8)
        .expect("encode RGB8 TIFF");
    out.into_inner()
}

/// Appends one classic 32-bit TIFF IFD and its strip data to `out`, returning its `next_ifd` offset.
fn append_ifd(
    out: &mut Vec<u8>,
    big_endian: bool,
    (width, height): (u32, u32),
    rows_per_strip: u32,
    orientation: Option<u16>,
    extra_tags: &[(u16, u16, u32, u32)],
    next_ifd: u32,
) -> usize {
    let w16 = |buf: &mut Vec<u8>, v: u16| {
        buf.extend_from_slice(&if big_endian {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        });
    };
    let w32 = |buf: &mut Vec<u8>, v: u32| {
        buf.extend_from_slice(&if big_endian {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        });
    };
    let inline16 = |v: u16| -> [u8; 4] {
        let b = if big_endian {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        };
        [b[0], b[1], 0, 0]
    };

    let row_bytes = width as usize * 3;
    let strip_count = (height.saturating_sub(1) / rows_per_strip + 1) as usize;
    let pixels: Vec<u8> = (0..row_bytes * height as usize)
        .map(|i| ((i * 29 + 7) % 251) as u8)
        .collect();

    // Base tags: 256, 257, 258, 259, 262, 273, [274], 277, 278, 279, 284 + extra_tags.
    let mut tags: Vec<(u16, u16, u32, [u8; 4])> = Vec::new();
    let ifd_start = out.len();
    let n_entries = 10 + usize::from(orientation.is_some()) + extra_tags.len();
    let data_start = ifd_start + 2 + n_entries * 12 + 4;
    let mut extra_buf = Vec::new();

    // BitsPerSample [8, 8, 8] out-of-line (6 bytes).
    let bps_off = (data_start + extra_buf.len()) as u32;
    w16(&mut extra_buf, 8);
    w16(&mut extra_buf, 8);
    w16(&mut extra_buf, 8);

    // Strip offsets and byte counts.
    let mut s_offs = Vec::with_capacity(strip_count);
    let mut s_cnts = Vec::with_capacity(strip_count);
    let mut off_table_pos = 0_u32;
    let mut cnt_table_pos = 0_u32;
    if strip_count > 1 {
        off_table_pos = (data_start + extra_buf.len()) as u32;
        extra_buf.resize(extra_buf.len() + strip_count * 4, 0);
        cnt_table_pos = (data_start + extra_buf.len()) as u32;
        extra_buf.resize(extra_buf.len() + strip_count * 4, 0);
    }

    let pixel_start = data_start + extra_buf.len();
    let mut rem = height;
    let mut cursor = pixel_start;
    for _ in 0..strip_count {
        let rows = rows_per_strip.min(rem);
        let len = rows as usize * row_bytes;
        s_offs.push(cursor as u32);
        s_cnts.push(len as u32);
        cursor += len;
        rem -= rows;
    }

    if strip_count > 1 {
        let mut p = (off_table_pos as usize) - data_start;
        for &o in &s_offs {
            let b = if big_endian {
                o.to_be_bytes()
            } else {
                o.to_le_bytes()
            };
            extra_buf[p..p + 4].copy_from_slice(&b);
            p += 4;
        }
        let mut p = (cnt_table_pos as usize) - data_start;
        for &c in &s_cnts {
            let b = if big_endian {
                c.to_be_bytes()
            } else {
                c.to_le_bytes()
            };
            extra_buf[p..p + 4].copy_from_slice(&b);
            p += 4;
        }
    }

    let b32 = |v: u32| -> [u8; 4] {
        if big_endian {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        }
    };
    tags.push((256, 4, 1, b32(width)));
    tags.push((257, 4, 1, b32(height)));
    tags.push((258, 3, 3, b32(bps_off)));
    tags.push((259, 3, 1, inline16(1)));
    tags.push((262, 3, 1, inline16(2)));
    tags.push((
        273,
        4,
        strip_count as u32,
        b32(if strip_count == 1 {
            s_offs[0]
        } else {
            off_table_pos
        }),
    ));
    if let Some(orient) = orientation {
        tags.push((274, 3, 1, inline16(orient)));
    }
    tags.push((277, 3, 1, inline16(3)));
    tags.push((278, 4, 1, b32(rows_per_strip)));
    tags.push((
        279,
        4,
        strip_count as u32,
        b32(if strip_count == 1 {
            s_cnts[0]
        } else {
            cnt_table_pos
        }),
    ));
    tags.push((284, 3, 1, inline16(1)));
    for &(tag, ty, cnt, val) in extra_tags {
        let raw = if ty == 3 && cnt == 1 {
            inline16(val as u16)
        } else {
            b32(val)
        };
        tags.push((tag, ty, cnt, raw));
    }
    tags.sort_by_key(|t| t.0);

    w16(out, tags.len() as u16);
    for (tag, ty, cnt, raw) in tags {
        w16(out, tag);
        w16(out, ty);
        w32(out, cnt);
        out.extend_from_slice(&raw);
    }
    let next_ifd_pos = out.len();
    w32(out, next_ifd);
    assert_eq!(out.len(), data_start);
    out.extend_from_slice(&extra_buf);
    assert_eq!(out.len(), pixel_start);
    out.extend_from_slice(&pixels);
    next_ifd_pos
}

fn build_tiff(
    big_endian: bool,
    width: u32,
    height: u32,
    rows_per_strip: u32,
    orientation: Option<u16>,
    extra_tags: &[(u16, u16, u32, u32)],
    next_ifd: u32,
) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(if big_endian { b"MM" } else { b"II" });
    out.extend_from_slice(&if big_endian {
        42_u16.to_be_bytes()
    } else {
        42_u16.to_le_bytes()
    });
    out.extend_from_slice(&if big_endian {
        8_u32.to_be_bytes()
    } else {
        8_u32.to_le_bytes()
    });
    append_ifd(
        &mut out,
        big_endian,
        (width, height),
        rows_per_strip,
        orientation,
        extra_tags,
        next_ifd,
    );
    out
}

fn build_two_page_tiff() -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42_u16.to_le_bytes());
    out.extend_from_slice(&8_u32.to_le_bytes());
    let next_ifd_pos = append_ifd(&mut out, false, (5, 4), 4, None, &[], 0);
    if out.len() % 2 != 0 {
        out.push(0);
    }
    let ifd1 = out.len() as u32;
    out[next_ifd_pos..next_ifd_pos + 4].copy_from_slice(&ifd1.to_le_bytes());
    append_ifd(&mut out, false, (3, 2), 1, None, &[], 0);
    out
}

/// Decodes a TIFF through `image::codecs::tiff::TiffDecoder` with the same limits and orientation.
fn general_tiff(file: &[u8]) -> Result<image::DynamicImage, String> {
    let mut decoder = TiffDecoder::new(std::io::Cursor::new(file)).map_err(|e| e.to_string())?;
    let mut limits = image::Limits::default();
    limits
        .reserve(decoder.total_bytes())
        .map_err(|e| e.to_string())?;
    decoder.set_limits(limits).map_err(|e| e.to_string())?;
    let orientation = decoder
        .orientation()
        .unwrap_or(image::metadata::Orientation::NoTransforms);
    let img = image::DynamicImage::from_decoder(decoder).map_err(|e| e.to_string())?;
    let img = oriented(img, orientation);
    let img = clip_sixteen_bit_grey(img, file);
    Ok(narrow_sixteen_bit_colour(img))
}

fn decode_same_result(file: &[u8]) -> Result<image::DynamicImage, String> {
    decode_image_bytes(file, None, TransparencyPolicy::KeepAlpha).map_err(|e| match e {
        MediaConnectorError::Image(err) => err.to_string(),
        other => other.to_string(),
    })
}

/// Baseline uncompressed RGB8 TIFFs from `TiffEncoder`, both byte orders, multi-strip, and
/// orientation tags take the fast path and match `TiffDecoder` bit-for-bit.
#[test]
fn plain_tiff_fast_path_matches_general_decoder_across_sizes_byte_orders_strips_and_orientation() {
    for (w, h) in [
        (1, 1),
        (3, 5),
        (17, 19),
        (64, 48),
        (127, 93),
        (300, 300),
        (1024, 768),
    ] {
        let file = encode_tiff_rgb8(w, h);
        let expected = general_tiff(&file).expect("general");
        let direct = plain_tiff_into_pool(&file, (w, h), u64::MAX).expect("fast path");
        assert_eq!((direct.width(), direct.height()), (w, h));
        assert_eq!(direct.color(), image::ColorType::Rgb8);
        assert_eq!(direct.as_bytes(), expected.as_bytes(), "encoder {w}x{h}");
        let whole = decode_image_bytes(&file, None, TransparencyPolicy::KeepAlpha).expect("whole");
        assert_eq!(whole.as_bytes(), expected.as_bytes(), "whole {w}x{h}");
    }

    for big_endian in [false, true] {
        for rps in [1_u32, 2, 3, 7, u32::MAX] {
            for orient in [None, Some(1), Some(3), Some(6), Some(8)] {
                let file = build_tiff(big_endian, 9, 7, rps, orient, &[], 0);
                let expected = general_tiff(&file).expect("general");
                assert!(
                    plain_tiff_into_pool(&file, (9, 7), u64::MAX).is_some(),
                    "be={big_endian} rps={rps} orient={orient:?}"
                );
                let whole =
                    decode_image_bytes(&file, None, TransparencyPolicy::KeepAlpha).expect("whole");
                assert_eq!(
                    (whole.width(), whole.height(), whole.as_bytes()),
                    (expected.width(), expected.height(), expected.as_bytes()),
                    "be={big_endian} rps={rps} orient={orient:?}"
                );
            }
        }
    }
}

/// Non-baseline TIFF features (compression, predictor, tiles, planar, FillOrder 2, extra samples,
/// non-RGB8, BigTIFF, multi-IFD, SampleFormat != 1, short/overlapping/zero strips) fall back.
#[test]
fn non_plain_and_hostile_tiffs_fall_back_and_match_general_decoder() {
    // Non-RGB8 encoded via TiffEncoder: L8, RGBA8, RGB16.
    for (name, color, bpp) in [
        ("L8", image::ExtendedColorType::L8, 1_usize),
        ("RGBA8", image::ExtendedColorType::Rgba8, 4),
        ("RGB16", image::ExtendedColorType::Rgb16, 6),
    ] {
        let data = vec![42_u8; 8 * 6 * bpp];
        let mut cur = std::io::Cursor::new(Vec::new());
        TiffEncoder::new(&mut cur)
            .write_image(&data, 8, 6, color)
            .unwrap();
        let file = cur.into_inner();
        assert!(
            plain_tiff_into_pool(&file, (8, 6), u64::MAX).is_none(),
            "{name}"
        );
        let whole = decode_image_bytes(&file, None, TransparencyPolicy::KeepAlpha).expect(name);
        let expected = general_tiff(&file).expect(name);
        assert_eq!(whole.as_bytes(), expected.as_bytes(), "{name}");
    }

    for (name, file) in [
        (
            "unlisted_tag_65000",
            build_tiff(false, 5, 4, 4, None, &[(65000, 3, 1, 7)], 0),
        ),
        (
            "repeated_unlisted_tag_65000",
            build_tiff(
                false,
                5,
                4,
                4,
                None,
                &[(65000, 3, 1, 7), (65000, 3, 1, 9)],
                0,
            ),
        ),
    ] {
        let expected = general_tiff(&file).expect(name);
        let direct = plain_tiff_into_pool(&file, (5, 4), u64::MAX).expect(name);
        assert_eq!(direct.as_bytes(), expected.as_bytes(), "{name}");
        let whole = decode_image_bytes(&file, None, TransparencyPolicy::KeepAlpha).expect(name);
        assert_eq!(whole.as_bytes(), expected.as_bytes(), "{name} whole");
    }

    // Extra tags that must force fallback while `TiffDecoder` still decodes IFD0.
    let ok_fallback_cases = [
        (
            "fill_order_2",
            build_tiff(false, 5, 4, 4, None, &[(266, 3, 1, 2)], 0),
        ),
        (
            "predictor_2",
            build_tiff(false, 5, 4, 4, None, &[(317, 3, 1, 2)], 0),
        ),
        (
            "tile_width",
            build_tiff(false, 5, 4, 4, None, &[(322, 4, 1, 16)], 0),
        ),
        ("multi_ifd", build_two_page_tiff()),
        (
            "dup_comp",
            build_tiff(false, 5, 4, 4, None, &[(259, 3, 1, 1)], 0),
        ),
        (
            "unknown_field_type_0",
            build_tiff(false, 5, 4, 4, None, &[(65000, 0, 1, 0)], 0),
        ),
        (
            "unknown_field_type_14",
            build_tiff(false, 5, 4, 4, None, &[(65000, 14, 1, 0)], 0),
        ),
    ];
    for (name, file) in ok_fallback_cases {
        let want = general_tiff(&file).expect(name);
        assert_eq!((want.width(), want.height()), (5, 4), "{name}");
        assert!(
            plain_tiff_into_pool(&file, (5, 4), u64::MAX).is_none(),
            "{name}"
        );
        let got = decode_same_result(&file).expect(name);
        assert_eq!(got.as_bytes(), want.as_bytes(), "{name}");
    }

    let err_fallback_cases = [
        (
            "multi_ifd_self_cycle",
            build_tiff(false, 5, 4, 4, None, &[], 8),
        ),
        (
            "sample_fmt_2",
            build_tiff(false, 5, 4, 4, None, &[(339, 3, 1, 2)], 0),
        ),
        (
            "extra_samples_3spp",
            build_tiff(false, 5, 4, 4, None, &[(338, 3, 1, 1)], 0),
        ),
    ];
    for (name, file) in err_fallback_cases {
        assert!(
            plain_tiff_into_pool(&file, (5, 4), u64::MAX).is_none(),
            "{name}"
        );
        let want = general_tiff(&file).expect_err(name);
        let got = decode_same_result(&file).expect_err(name);
        assert_eq!(got, want, "{name}");
    }

    // BigTIFF magic (43) must fall back.
    let base = build_tiff(false, 5, 4, 2, None, &[], 0);
    assert!(plain_tiff_into_pool(&base, (5, 4), u64::MAX).is_some());
    let mut bigtiff = base.clone();
    bigtiff[2] = 43;
    assert!(plain_tiff_into_pool(&bigtiff, (5, 4), u64::MAX).is_none());

    // Truncated at every byte length of a small valid file matches general decoder error.
    let small = build_tiff(false, 4, 3, 2, None, &[], 0);
    for len in 0..small.len() {
        let trunc = &small[..len];
        assert!(plain_tiff_into_pool(trunc, (4, 3), u64::MAX).is_none());
        let want = general_tiff(trunc);
        let got = decode_same_result(trunc);
        assert!(want.is_err() && got.is_err(), "trunc len={len}");
    }

    let mut last_strip_base = build_tiff(false, 5, 4, 2, None, &[], 0);
    last_strip_base.push(0);
    let last_cnt_pos = 8 + 2 + 10 * 12 + 4 + 6 + 2 * 4 + 4;
    let expected_last = 2_u32 * 5 * 3;
    assert_eq!(
        u32::from_le_bytes(
            last_strip_base[last_cnt_pos..last_cnt_pos + 4]
                .try_into()
                .unwrap()
        ),
        expected_last
    );
    let expected_strip_img = general_tiff(&last_strip_base).expect("last_strip_base");
    let exact_limit = plain_tiff_into_pool(&last_strip_base, (5, 4), u64::from(expected_last))
        .expect("strip byte count equal to intermediate_limit must take fast path");
    assert_eq!(
        exact_limit.as_bytes(),
        expected_strip_img.as_bytes(),
        "intermediate_limit exact boundary"
    );
    assert!(
        plain_tiff_into_pool(&last_strip_base, (5, 4), u64::from(expected_last - 1)).is_none(),
        "strip byte count above intermediate_limit must fall back"
    );
    for (label, count) in [
        ("short_last_strip", expected_last - 1),
        ("zero_last_strip", 0),
        ("long_last_strip", expected_last + 1),
    ] {
        let mut mutated = last_strip_base.clone();
        mutated[last_cnt_pos..last_cnt_pos + 4].copy_from_slice(&count.to_le_bytes());
        assert!(
            plain_tiff_into_pool(&mutated, (5, 4), u64::MAX).is_none(),
            "{label}: fast path must refuse mismatched last-strip byte count {count}"
        );
        let want = general_tiff(&mutated).expect(label);
        let got = decode_same_result(&mutated).expect(label);
        assert_eq!(got.as_bytes(), want.as_bytes(), "{label}");
    }
}

/// Every single-byte mutation of header and IFD directory in three small valid files
/// (LE single-strip, BE single-strip, LE multi-strip) matches `TiffDecoder` pixels or error.
#[test]
fn every_single_byte_header_and_ifd_mutation_matches_general_decoder() {
    let files = [
        ("le_1strip", build_tiff(false, 4, 3, 3, None, &[], 0)),
        ("be_1strip", build_tiff(true, 4, 3, 3, None, &[], 0)),
        ("le_multistrip", build_tiff(false, 4, 3, 1, None, &[], 0)),
    ];
    for (name, base) in files {
        let dir_end = base.len() - 4 * 3 * 3;
        let (mut ok_count, mut err_count) = (0_usize, 0_usize);
        for at in 0..dir_end {
            for val in 0..=u8::MAX {
                if val == base[at] {
                    continue;
                }
                let mut mutated = base.clone();
                mutated[at] = val;
                if let Ok(dec) = TiffDecoder::new(std::io::Cursor::new(&mutated)) {
                    if dec.total_bytes() > 1 << 20 {
                        // Huge mutated dimensions on a ~180 B file must never enter fast path.
                        assert!(
                            plain_tiff_into_pool(&mutated, dec.dimensions(), u64::MAX).is_none(),
                            "{name} at={at} val={val} accepted huge dims"
                        );
                        continue;
                    }
                }
                let got = decode_same_result(&mutated);
                let want = general_tiff(&mutated);
                match (got, want) {
                    (Ok(a), Ok(b)) => {
                        ok_count += 1;
                        assert_eq!(
                            (a.color(), a.width(), a.height(), a.as_bytes()),
                            (b.color(), b.width(), b.height(), b.as_bytes()),
                            "{name} at={at} val={val}"
                        );
                    }
                    (Err(a), Err(b)) if at >= 4 => {
                        err_count += 1;
                        assert_eq!(a, b, "{name} at={at} val={val}: error text");
                    }
                    (Err(_), Err(_)) => {
                        err_count += 1;
                    }
                    (g, w) => panic!("{name} at={at} val={val}: got={g:?} want={w:?}"),
                }
            }
        }
        assert!(
            ok_count >= 5_000 && err_count >= 20_000,
            "{name}: {ok_count}/{err_count}"
        );
    }
}

/// Reusing an `0xA5`-poisoned pooled buffer overwrites every byte on single- and multi-strip TIFFs.
#[test]
fn plain_tiff_overwrites_every_byte_of_poisoned_pooled_buffer() {
    static MINE: BufferPool = BufferPool::new();
    buffer_pool::with_pool(&MINE, || {
        // 320x320 RGB8 = 307,200 B (the pool's 512 KiB class, >= buffer_pool::SMALLEST).
        for (name, file) in [
            ("single_strip", encode_tiff_rgb8(320, 320)),
            (
                "multi_strip_be",
                build_tiff(true, 320, 320, 37, None, &[], 0),
            ),
        ] {
            let expected = general_tiff(&file).expect(name);
            let total = 320 * 320 * 3;
            let mut poison = buffer_pool::take(total);
            poison.fill(0xA5);
            let ptr = poison.as_ptr();
            buffer_pool::recycle(poison);
            assert_eq!(
                MINE.held(),
                512 << 10,
                "{name}: poisoned buffer must sit in pool"
            );

            let got = plain_tiff_into_pool(&file, (320, 320), u64::MAX).expect(name);
            assert_eq!(
                got.as_bytes().as_ptr(),
                ptr,
                "{name}: must reuse poisoned buffer"
            );
            assert_eq!(got.as_bytes(), expected.as_bytes(), "{name}: pixel parity");
            buffer_pool::recycle_image(got);
        }
    });
}
