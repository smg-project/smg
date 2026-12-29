use std::borrow::Cow;

use super::super::*;

fn rgb_4px_chunks() -> usize {
    RGB_4PX_CHUNKS.with(std::cell::Cell::get)
}

fn rgb_pack_tables() -> usize {
    RGB_PACK_TABLES.with(std::cell::Cell::get)
}

const POLICIES: [TransparencyPolicy; 3] = [
    TransparencyPolicy::KeepAlpha,
    TransparencyPolicy::DropAlpha,
    TransparencyPolicy::CompositeOverWhite,
];

fn palette(colors: u8) -> Vec<u8> {
    (0..colors)
        .flat_map(|index| [index.wrapping_mul(37), !index, index ^ 0x5A])
        .collect()
}

fn frame(left: u16, top: u16, width: u16, height: u16, pattern: &[u8]) -> gif::Frame<'static> {
    let pixels = usize::from(width) * usize::from(height);
    gif::Frame {
        left,
        top,
        width,
        height,
        buffer: Cow::Owned(pattern.iter().copied().cycle().take(pixels).collect()),
        ..gif::Frame::default()
    }
}

fn encoded(width: u16, height: u16, global: &[u8], frames: &[gif::Frame<'_>]) -> Vec<u8> {
    let mut file = Vec::new();
    let mut encoder = gif::Encoder::new(&mut file, width, height, global).expect("a screen");
    for frame in frames {
        encoder.write_frame(frame).expect("a frame");
    }
    drop(encoder);
    file
}

fn without_global_table(mut file: Vec<u8>) -> Vec<u8> {
    let flags = file[10];
    if flags & 0x80 != 0 {
        let entries = 2_usize << (flags & 7);
        file.drain(13..13 + 3 * entries);
        file[10] = flags & 0x7F;
    }
    file
}

fn whole() -> Vec<u8> {
    let indices: Vec<u8> = (0..16).collect();
    encoded(64, 48, &palette(16), &[frame(0, 0, 64, 48, &indices)])
}

fn hostile() -> Vec<(String, Vec<u8>)> {
    let sixteen: Vec<u8> = (0..16).collect();
    let mut files = vec![("a whole frame".to_owned(), whole())];
    let mut add = |name: &str, file: Vec<u8>| files.push((name.to_owned(), file));
    add("a transparent index", {
        let mut shot = frame(0, 0, 64, 48, &sixteen);
        shot.transparent = Some(3);
        encoded(64, 48, &palette(16), &[shot])
    });
    add("a transparent index past the palette", {
        let mut shot = frame(0, 0, 20, 10, &[0, 1, 3]);
        shot.transparent = Some(3);
        encoded(20, 10, &palette(2), &[shot])
    });
    add("indices past the palette", {
        encoded(20, 10, &palette(2), &[frame(0, 0, 20, 10, &[0, 1, 2, 3])])
    });
    add("all 256 indices, the last transparent", {
        let all: Vec<u8> = (0..=u8::MAX).collect();
        let mut shot = frame(0, 0, 32, 16, &all);
        shot.transparent = Some(255);
        encoded(
            32,
            16,
            &palette(255)
                .into_iter()
                .chain([1, 2, 3])
                .collect::<Vec<_>>(),
            &[shot],
        )
    });
    add("a local palette and no global one", {
        let mut shot = frame(0, 0, 30, 20, &sixteen);
        shot.palette = Some(palette(16));
        without_global_table(encoded(30, 20, &palette(2), &[shot]))
    });
    add("a local palette beside a global one", {
        let mut shot = frame(0, 0, 30, 20, &sixteen);
        shot.palette = Some(palette(16).iter().map(|&value| !value).collect());
        encoded(30, 20, &palette(16), &[shot])
    });
    add("no palette at all", {
        without_global_table(encoded(
            30,
            20,
            &palette(16),
            &[frame(0, 0, 30, 20, &sixteen)],
        ))
    });
    add("an interlaced frame", {
        let mut shot = frame(0, 0, 37, 29, &[5, 1, 9, 14, 2]);
        shot.interlaced = true;
        encoded(37, 29, &palette(16), &[shot])
    });
    add("an interlaced frame between blank rows", {
        let mut shot = frame(0, 3, 37, 11, &[5, 1, 9, 14, 2]);
        shot.interlaced = true;
        encoded(37, 29, &palette(16), &[shot])
    });
    add("blank rows above and below", {
        encoded(40, 50, &palette(16), &[frame(0, 7, 40, 20, &sixteen)])
    });
    add(
        "blank rows below",
        encoded(40, 50, &palette(16), &[frame(0, 0, 40, 49, &sixteen)]),
    );
    add(
        "blank rows above",
        encoded(40, 50, &palette(16), &[frame(0, 1, 40, 49, &sixteen)]),
    );
    add(
        "a narrower frame",
        encoded(40, 50, &palette(16), &[frame(0, 0, 30, 50, &sixteen)]),
    );
    add("a frame off the left edge", {
        encoded(40, 50, &palette(16), &[frame(5, 0, 35, 50, &sixteen)])
    });
    add("a frame past the bottom", {
        encoded(40, 50, &palette(16), &[frame(0, 40, 40, 20, &sixteen)])
    });
    add("a frame wider than the screen", {
        encoded(40, 50, &palette(16), &[frame(0, 0, 60, 50, &sixteen)])
    });
    add("a frame taller than the screen", {
        encoded(40, 50, &palette(16), &[frame(0, 0, 40, 70, &sixteen)])
    });
    add("a frame inside the screen", {
        encoded(40, 50, &palette(16), &[frame(5, 7, 20, 30, &sixteen)])
    });
    add("a frame off the screen", {
        encoded(40, 50, &palette(16), &[frame(45, 60, 10, 10, &sixteen)])
    });
    add("an interlaced frame inside the screen", {
        let mut shot = frame(3, 4, 21, 13, &[5, 1, 9, 14, 2]);
        shot.interlaced = true;
        shot.transparent = Some(9);
        encoded(37, 29, &palette(16), &[shot])
    });
    add(
        "a frame of no pixels",
        encoded(40, 50, &palette(16), &[frame(0, 0, 0, 0, &[])]),
    );
    add(
        "a frame of no rows",
        encoded(40, 50, &palette(16), &[frame(0, 0, 40, 0, &[])]),
    );
    add(
        "a screen of no pixels",
        encoded(0, 0, &palette(16), &[frame(0, 0, 0, 0, &[])]),
    );
    add("a screen of no pixels and a frame", {
        encoded(0, 0, &palette(16), &[frame(0, 0, 10, 10, &sixteen)])
    });
    add("a screen of no rows and a frame", {
        encoded(10, 0, &palette(16), &[frame(0, 0, 10, 10, &sixteen)])
    });
    add("the 87a header", {
        let mut file = whole();
        file[3..6].copy_from_slice(b"87a");
        file
    });
    add("a background colour", {
        let mut file = encoded(40, 50, &palette(16), &[frame(0, 7, 40, 20, &sixteen)]);
        file[11] = 5;
        file
    });
    add("data behind the trailer", {
        let mut file = whole();
        file.extend(b"behind the end".iter().cycle().take(4000));
        file
    });
    add("no trailer", {
        let mut file = whole();
        file.pop();
        file
    });
    add("no frame", {
        let mut file = encoded(40, 50, &palette(16), &[]);
        file.push(0x3B);
        file
    });
    add("an animation", {
        encoded(
            40,
            50,
            &palette(16),
            &[frame(0, 0, 40, 50, &sixteen), frame(0, 0, 40, 50, &[7])],
        )
    });
    add("an animation whose second frame is cut", {
        let mut file = encoded(
            40,
            50,
            &palette(16),
            &[frame(0, 0, 40, 50, &sixteen), frame(0, 0, 40, 50, &[7, 3])],
        );
        file.truncate(file.len() - 20);
        file
    });
    add("an animation whose first frame is narrower", {
        encoded(
            40,
            50,
            &palette(16),
            &[frame(0, 0, 20, 50, &sixteen), frame(0, 0, 40, 50, &[7])],
        )
    });
    add("a screen past the allocation limit", {
        encoded(
            u16::MAX,
            u16::MAX,
            &palette(16),
            &[frame(0, 0, 4, 4, &sixteen)],
        )
    });
    add("a frame row past the allocation limit", {
        encoded(
            16_385,
            8_193,
            &palette(16),
            &[frame(0, 0, 16_385, 1, &sixteen)],
        )
    });
    for (width, height) in [(0, 0), (0, 5), (40, 0), (0, 50), (55, 0)] {
        for interlaced in [false, true] {
            for (left, top) in [(0, 0), (5, 7), (45, 60)] {
                for table in ["global", "local", "no"] {
                    for animated in [false, true] {
                        let mut shot = frame(left, top, width, height, &[]);
                        shot.interlaced = interlaced;
                        if table == "local" {
                            shot.palette = Some(palette(16));
                        }
                        let mut frames = vec![shot];
                        if animated {
                            frames.push(frame(0, 0, 40, 50, &sixteen));
                        }
                        let mut file = encoded(40, 50, &palette(16), &frames);
                        if table != "global" {
                            file = without_global_table(file);
                        }
                        files.push((
                            format!(
                                "empty frame {width}x{height} at {left},{top}, interlaced \
                                 {interlaced}, {table} table, animated {animated}"
                            ),
                            file,
                        ));
                    }
                }
            }
        }
    }
    for (width, height) in [(1, 1), (1, 50), (40, 1), (1, 7), (9, 1)] {
        for interlaced in [false, true] {
            for (left, top) in [(0, 0), (5, 7)] {
                let mut shot = frame(left, top, width, height, &sixteen);
                shot.interlaced = interlaced;
                files.push((
                    format!("thin frame {width}x{height} at {left},{top}, interlaced {interlaced}"),
                    encoded(40, 50, &palette(16), &[shot]),
                ));
            }
        }
    }
    let interlaced = {
        let mut shot = frame(0, 0, 37, 29, &[5, 1, 9, 14, 2]);
        shot.interlaced = true;
        encoded(37, 29, &palette(16), &[shot])
    };
    for (name, file) in [("whole", whole()), ("interlaced", interlaced)] {
        for end in 0..file.len() {
            files.push((
                format!("the {name} file cut at {end}"),
                file[..end].to_vec(),
            ));
        }
    }
    let file = whole();
    for at in 0..file.len() {
        for value in [0x00, 0x80, 0xFF] {
            let mut changed = file.clone();
            changed[at] = value;
            files.push((
                format!("byte {at} of the whole file set to {value}"),
                changed,
            ));
        }
    }
    files
}

fn by_the_image_decoder(
    file: &[u8],
    policy: TransparencyPolicy,
) -> Result<image::DynamicImage, MediaConnectorError> {
    let mut decoder = image::ImageReader::new(std::io::Cursor::new(file))
        .with_guessed_format()
        .map_err(MediaConnectorError::Io)?
        .into_decoder()?;
    let mut limits = image::Limits::default();
    limits.reserve(decoder.total_bytes())?;
    decoder.set_limits(limits)?;
    let image = image::DynamicImage::from_decoder(decoder)?;
    Ok(apply_transparency(image, file, policy))
}

fn assert_same_image(read: &image::DynamicImage, expected: &image::DynamicImage, what: &str) {
    assert_eq!(
        (read.width(), read.height()),
        (expected.width(), expected.height()),
        "{what}: the dimensions"
    );
    assert_eq!(read.color(), expected.color(), "{what}: the colour type");
    assert!(read.as_bytes() == expected.as_bytes(), "{what}: the bytes");
}

fn chain(error: &MediaConnectorError) -> Vec<String> {
    std::iter::successors(Some(error as &dyn std::error::Error), |error| {
        error.source()
    })
    .map(ToString::to_string)
    .collect()
}

#[test]
fn every_gif_decodes_as_the_image_decoder_decodes_it() {
    let mut refused = 0;
    let mut read_by_indices = 0;
    for (name, file) in hostile() {
        for policy in POLICIES {
            let expected = by_the_image_decoder(&file, policy);
            let decoded = decode_image_bytes(&file, None, policy);
            match (&decoded, &expected) {
                (Ok(decoded), Ok(expected)) => {
                    assert_eq!(decoded.color(), expected.color(), "{name}, {policy:?}");
                    assert_eq!(
                        (decoded.width(), decoded.height()),
                        (expected.width(), expected.height()),
                        "{name}, {policy:?}"
                    );
                    assert!(
                        decoded.as_bytes() == expected.as_bytes(),
                        "{name}, {policy:?}: the pixels"
                    );
                }
                (Err(decoded), Err(expected)) => {
                    assert_eq!(
                        format!("{decoded:?}"),
                        format!("{expected:?}"),
                        "{name}, {policy:?}"
                    );
                    assert_eq!(chain(decoded), chain(expected), "{name}, {policy:?}");
                    refused += 1;
                }
                _ => panic!("{name}, {policy:?}: {decoded:?} against {expected:?}"),
            }
            if matches!(gif_by_palette_indices(&file, policy), Ok(Some(_))) {
                read_by_indices += 1;
            }
        }
    }
    assert!(refused > 100, "{refused} refusals");
    assert!(
        read_by_indices > 100,
        "{read_by_indices} files read by indices"
    );
}

#[test]
fn a_gif_is_read_by_its_indices_and_a_frame_of_no_pixels_answers_as_the_image_decoder() {
    let by_indices = [
        "a whole frame",
        "a transparent index",
        "indices past the palette",
        "a local palette and no global one",
        "an interlaced frame between blank rows",
        "an interlaced frame inside the screen",
        "blank rows above and below",
        "blank rows below",
        "blank rows above",
        "a narrower frame",
        "a frame off the left edge",
        "a frame past the bottom",
        "a frame wider than the screen",
        "a frame taller than the screen",
        "a frame inside the screen",
        "a frame off the screen",
        "a screen of no pixels and a frame",
        "a screen of no rows and a frame",
        "the 87a header",
        "data behind the trailer",
        "an animation whose second frame is cut",
        "an animation whose first frame is narrower",
    ];
    let elsewhere = [
        "a frame of no pixels",
        "a frame of no rows",
        "a screen of no pixels",
    ];
    let files = hostile();
    let file = |wanted: &str| {
        files
            .iter()
            .find(|(name, _)| name == wanted)
            .map(|(_, file)| file.as_slice())
            .expect("a file of the set")
    };
    let empty: Vec<&str> = files
        .iter()
        .map(|(name, _)| name.as_str())
        .filter(|name| name.starts_with("empty frame"))
        .collect();
    assert_eq!(empty.len(), 180, "the frames of no pixels");
    for policy in POLICIES {
        for name in by_indices {
            let read = gif_by_palette_indices(file(name), policy).expect("read");
            assert!(read.is_some(), "{name}, {policy:?}");
        }
        for &name in elsewhere.iter().chain(&empty) {
            match (
                gif_by_palette_indices(file(name), policy),
                by_the_image_decoder(file(name), policy),
            ) {
                (Ok(Some(read)), Ok(expected)) => {
                    assert_same_image(&read, &expected, &format!("{name}, {policy:?}"));
                }
                (Err(read), Err(expected)) => {
                    assert_eq!(
                        format!("{read:?}"),
                        format!("{expected:?}"),
                        "{name}, {policy:?}"
                    );
                    assert_eq!(chain(&read), chain(&expected), "{name}, {policy:?}");
                }
                (read, expected) => panic!("{name}, {policy:?}: {read:?} against {expected:?}"),
            }
        }
    }
}

#[test]
fn a_frame_past_what_the_screen_left_of_the_limit_is_refused() {
    // A 9,000 by 9,000 screen and an 8,999 by 9,000 frame are each 324 MB of RGBA; the frame's
    // pixels are never read, so its descriptor states the size over a two-pixel frame.
    let mut file = encoded(9_000, 9_000, &palette(16), &[frame(1, 0, 2, 1, &[1])]);
    let descriptor = 13 + 3 * 16 + 8;
    assert_eq!(file[descriptor], 0x2C, "the frame's descriptor");
    file[descriptor + 5..descriptor + 9].copy_from_slice(&[0x27, 0x23, 0x28, 0x23]);
    for policy in POLICIES {
        let error = gif_by_palette_indices(&file, policy).expect_err("past the limit");
        assert!(
            matches!(
                error,
                MediaConnectorError::Image(image::ImageError::Limits(ref limit))
                    if limit.kind() == image::error::LimitErrorKind::InsufficientMemory
            ),
            "{error:?}"
        );
        let expected = by_the_image_decoder(&file, policy).expect_err("past the limit");
        assert_eq!(format!("{error:?}"), format!("{expected:?}"));
    }
}

/// The frame has no colour table, which the frame read refuses, so only the reservation before it
/// can produce this error.
#[test]
fn a_gif_past_the_allocation_limit_is_refused_before_its_frame_is_read() {
    let file = without_global_table(encoded(
        u16::MAX,
        u16::MAX,
        &palette(16),
        &[frame(0, 0, 4, 4, &[1])],
    ));
    for policy in POLICIES {
        let error = gif_by_palette_indices(&file, policy).expect_err("past the limit");
        assert!(
            matches!(
                error,
                MediaConnectorError::Image(image::ImageError::Limits(ref limit))
                    if limit.kind() == image::error::LimitErrorKind::InsufficientMemory
            ),
            "{error:?}"
        );
        let expected = by_the_image_decoder(&file, policy).expect_err("past the limit");
        assert_eq!(format!("{error:?}"), format!("{expected:?}"));
    }
}

#[test]
fn the_gif_requirement_resolves_to_the_one_gif_of_the_lock() {
    let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let lock = match std::fs::read_to_string(crate_dir.join("../../Cargo.lock")) {
        Ok(lock) => lock,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return,
        Err(error) => panic!("the workspace's lock cannot be read: {error}"),
    };
    let manifest = std::fs::read_to_string(crate_dir.join("Cargo.toml")).expect("the manifest");
    let requirement = gif_requirement(&manifest).unwrap_or_else(|| {
        panic!(
            "no gif requirement in crates/multimodal/Cargo.toml in a form this test reads: \
             `gif = \"0.14.2\"` or `gif = {{ version = \"0.14.2\", .. }}`"
        )
    });
    let versions: Vec<&str> = lock
        .split("[[package]]")
        .filter_map(|package| {
            let mut lines = package.lines().map(str::trim);
            lines.find(|line| *line == "name = \"gif\"")?;
            lines.find_map(|line| line.strip_prefix("version = \"")?.strip_suffix('"'))
        })
        .collect();
    let accepted = |version: &&str| caret_accepts(&requirement, version);
    assert!(
        versions.len() == 1 && versions.iter().all(accepted),
        "the lock holds the gif versions {versions:?} for the requirement {requirement}: \
         move the gif requirement in crates/multimodal/Cargo.toml to the version image \
         resolves, so the lock holds one gif"
    );
}

fn gif_requirement(manifest: &str) -> Option<String> {
    manifest.lines().find_map(|line| {
        let value = line
            .trim()
            .strip_prefix("gif")?
            .trim_start()
            .strip_prefix('=')?
            .trim();
        let quoted = match value.strip_prefix('{') {
            Some(table) => table
                .split_once("version")?
                .1
                .trim_start()
                .strip_prefix('=')?
                .trim_start(),
            None => value,
        };
        let version = quoted.strip_prefix('"')?.split('"').next()?;
        Some(version.trim_start_matches('^').to_owned())
    })
}

fn version_numbers(version: &str) -> [u64; 3] {
    let mut numbers = [0; 3];
    for (number, part) in numbers.iter_mut().zip(version.split('.')) {
        *number = part.parse().expect("a version number");
    }
    numbers
}

fn caret_accepts(requirement: &str, version: &str) -> bool {
    let wanted = version_numbers(requirement);
    let found = version_numbers(version);
    let fixed = wanted.iter().position(|&number| number != 0).unwrap_or(2);
    found[..=fixed] == wanted[..=fixed] && found >= wanted
}

#[test]
fn the_lock_test_reads_both_forms_of_a_requirement() {
    assert_eq!(
        gif_requirement("gif = \"0.14.2\"").as_deref(),
        Some("0.14.2")
    );
    assert_eq!(gif_requirement("gif = \"0.14\"").as_deref(), Some("0.14"));
    assert_eq!(
        gif_requirement("gif = { version = \"0.14.2\", default-features = false }").as_deref(),
        Some("0.14.2")
    );
    assert_eq!(gif_requirement("gifski = \"1.0\""), None);
    assert!(caret_accepts("0.14", "0.14.2"));
    assert!(caret_accepts("0.14.2", "0.14.9"));
    assert!(!caret_accepts("0.14.3", "0.14.2"));
    assert!(!caret_accepts("0.14", "0.15.0"));
    assert!(!caret_accepts("0.14", "0.13.3"));
}

fn empty_frame(width: u16, height: u16) -> Vec<u8> {
    encoded(width, height, &palette(16), &[frame(0, 0, 0, 1, &[])])
}

#[test]
fn a_refusal_of_a_frame_of_no_pixels_repeats_and_leaves_good_decodes_alone() {
    let refused = [empty_frame(40, 50), empty_frame(1, 1), empty_frame(300, 7)];
    let good = whole();
    let policy = TransparencyPolicy::CompositeOverWhite;
    let expected_good = by_the_image_decoder(&good, policy).expect("decodes");
    let check_refused = |file: &[u8]| {
        let read = decode_image_bytes(file, None, policy).expect_err("refused");
        let expected = by_the_image_decoder(file, policy).expect_err("refused");
        assert_eq!(format!("{read:?}"), format!("{expected:?}"));
        assert_eq!(chain(&read), chain(&expected));
        assert_eq!(
            chain(&read).len(),
            5,
            "five links, as the image crate's decoder's refusal of this file has"
        );
    };
    let check_good = || {
        let read = decode_image_bytes(&good, None, policy).expect("decodes");
        assert_same_image(&read, &expected_good, "the good file");
    };
    check_good();
    for _ in 0..3 {
        for file in &refused {
            check_refused(file);
        }
        check_good();
    }
}

#[test]
fn a_refusal_of_a_frame_of_no_pixels_is_the_same_on_every_thread() {
    std::thread::scope(|scope| {
        for thread in 0..4 {
            scope.spawn(move || {
                let policy = POLICIES[thread % POLICIES.len()];
                let refused = empty_frame(40, 50);
                let good = whole();
                for round in 0..20 {
                    if (round + thread) % 2 == 0 {
                        let read = decode_image_bytes(&refused, None, policy).expect_err("refused");
                        let expected = by_the_image_decoder(&refused, policy).expect_err("refused");
                        assert_eq!(format!("{read:?}"), format!("{expected:?}"));
                        assert_eq!(chain(&read), chain(&expected));
                    } else {
                        let read = decode_image_bytes(&good, None, policy).expect("decodes");
                        let expected = by_the_image_decoder(&good, policy).expect("decodes");
                        assert_same_image(&read, &expected, "the good file");
                    }
                }
            });
        }
    });
}

#[test]
fn every_policy_leaves_its_own_output_as_it_is() {
    for policy in POLICIES {
        // Exhaustive on purpose: a new policy breaks the build here, by the `POLICIES` it joins.
        match policy {
            TransparencyPolicy::KeepAlpha
            | TransparencyPolicy::CompositeOverWhite
            | TransparencyPolicy::DropAlpha => {}
        }
    }
    let files = hostile();
    for name in [
        "a whole frame",
        "a transparent index",
        "blank rows above and below",
    ] {
        let (_, file) = files
            .iter()
            .find(|(found, _)| found == name)
            .expect("a file of the set");
        for policy in POLICIES {
            let once = gif_by_palette_indices(file, policy)
                .expect("decodes")
                .expect("read by indices");
            let twice = apply_transparency(once.clone(), file, policy);
            assert_same_image(&twice, &once, &format!("{name}, {policy:?}"));
        }
    }
}

#[test]
#[should_panic(expected = "the dimensions")]
fn the_image_comparison_tells_a_10x0_image_from_a_0x0_one() {
    let wide = image::DynamicImage::ImageRgb8(image::RgbImage::new(10, 0));
    let none = image::DynamicImage::ImageRgb8(image::RgbImage::new(0, 0));
    assert_eq!(wide.as_bytes(), none.as_bytes(), "no bytes either way");
    assert_same_image(&wide, &none, "10x0 against 0x0");
}

#[test]
fn rgb_packed_run_matches_palette_across_widths_tails_bounds_and_palettes() {
    let make_colors = |live: usize| -> [[u8; 3]; 257] {
        std::array::from_fn(|i| {
            if i < live {
                [
                    (i.wrapping_mul(37) & 0xff) as u8,
                    (!i & 0xff) as u8,
                    ((i ^ 0x5A) & 0xff) as u8,
                ]
            } else {
                [0xFF, 0xFF, 0xFF]
            }
        })
    };

    for (label, colors) in [("2-color", make_colors(2)), ("256-color", make_colors(256))] {
        let palette = PackedRgbPalette::new(&colors);
        for width in 0..=70_usize {
            let idxs: Vec<u8> = (0..width)
                .map(|i| match i % 5 {
                    0 => 0,
                    1 => 1,
                    2 => 2,
                    3 => 255,
                    _ => ((i * 29 + 7) & 0xff) as u8,
                })
                .collect();
            let mut got = vec![0xA5_u8; width * 3];
            let before = rgb_4px_chunks();
            palette.write_run(&mut got, &idxs);
            let chunks = rgb_4px_chunks() - before;
            assert_eq!(
                chunks,
                width / 4,
                "{label} width={width}: 4-pixel chunk count must match width / 4"
            );
            let expected: Vec<u8> = idxs
                .iter()
                .flat_map(|&idx| colors[usize::from(idx)])
                .collect();
            assert_eq!(got, expected, "{label} width={width}: RGB bytes");
        }

        for (case, dst_len, idx_len) in [
            ("short_dst", 7 * 3, 19),
            ("oversized_dst", 8 * 3, 7),
            ("misaligned_dst", 7 * 3 + 1, 7),
        ] {
            let mut dst = vec![0xA5_u8; dst_len];
            let idxs: Vec<u8> = (0..idx_len).map(|i| i as u8).collect();
            let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                palette.write_run(&mut dst, &idxs);
            }));
            assert!(
                unwound.is_err(),
                "{label} {case} (dst={dst_len}, idxs={idx_len}): write_run must panic"
            );
        }
    }
}

#[test]
fn rgb_pack_threshold_and_compose_offset_match_scalar_at_511_and_512_pixels() {
    let table: Vec<u8> = (0..257_usize)
        .flat_map(|i| {
            [
                (i.wrapping_mul(41) & 0xff) as u8,
                (i.wrapping_mul(73).wrapping_add(13) & 0xff) as u8,
                ((i ^ 0xA5) & 0xff) as u8,
            ]
        })
        .collect();

    for (count, want_chunks) in [(511_usize, 0_usize), (512, 127), (571, 142), (574, 143)] {
        let idxs: Vec<u8> = (0..count).map(|i| ((i * 17 + 3) & 0xff) as u8).collect();
        let mut fast = vec![0xA5_u8; count * 3];
        let mut slow = vec![0xA5_u8; count * 3];
        fast[count * 2..].copy_from_slice(&idxs);
        slow[count * 2..].copy_from_slice(&idxs);
        let (mut fa, mut fb) = (vec![0x11_u8; 9], vec![0x22_u8; 15]);
        let (mut sa, mut sb) = (vec![0x11_u8; 9], vec![0x22_u8; 15]);

        let before = rgb_4px_chunks();
        spread_indices_in_place_rgb(&table, &mut fast, [&mut fa, &mut fb]);
        let chunks = rgb_4px_chunks() - before;
        spread_indices_in_place::<3>(&table, &mut slow, [&mut sa, &mut sb]);

        assert_eq!(fast, slow, "in-place spread count={count}");
        assert_eq!((fa, fb), (sa, sb), "outside blank fill count={count}");
        assert_eq!(chunks, want_chunks, "in-place 4-px chunks count={count}");
    }

    for (screen_w, screen_h, left, top, w, rows, want_tables, want_chunks) in [
        (
            80_usize, 20_usize, 1_usize, 1_usize, 73_usize, 7_usize, 0_usize, 0_usize,
        ),
        (10, 180, 2, 3, 3, 171, 0, 0),
        (10, 40, 7, 2, 17, 32, 0, 0),
        (10, 140, 2, 3, 4, 128, 1, 128),
        (12, 40, 7, 2, 17, 32, 1, 32),
        (10, 20, 15, 2, 32, 16, 0, 0),
        (40, 10, 2, 5, 32, 16, 1, 40),
        (0, 10, 0, 0, 32, 16, 0, 0),
    ] {
        let idxs: Vec<u8> = (0..w * rows).map(|i| ((i * 31 + 5) & 0xff) as u8).collect();
        let place = FramePlace {
            left,
            top,
            width: w,
            rows,
        };
        let mut fast = vec![0xA5_u8; screen_w * screen_h * 3];
        let mut slow = vec![0xA5_u8; screen_w * screen_h * 3];
        let tables_before = rgb_pack_tables();
        let before = rgb_4px_chunks();
        compose_indices_rgb(&table, &idxs, &mut fast, screen_w, place);
        let tables = rgb_pack_tables() - tables_before;
        let chunks = rgb_4px_chunks() - before;
        compose_indices::<3>(&table, &idxs, &mut slow, screen_w, place);
        assert_eq!(
            fast, slow,
            "compose {screen_w}x{screen_h} frame {w}x{rows}@({left},{top})"
        );
        assert_eq!(
            tables, want_tables,
            "compose packed table build count for {screen_w}x{screen_h} frame {w}x{rows}@({left},{top})"
        );
        assert_eq!(
            chunks, want_chunks,
            "compose 4-px chunks for {screen_w}x{screen_h} frame {w}x{rows}@({left},{top})"
        );
    }

    let composed_sub = {
        let mut shot = frame(3, 2, 32, 16, &(0..16).collect::<Vec<_>>());
        shot.transparent = Some(3);
        encoded(40, 20, &palette(16), &[shot])
    };
    for (name, bytes) in [
        (
            "2-color out-of-range 32x16",
            encoded(
                32,
                16,
                &palette(2),
                &[frame(0, 0, 32, 16, &[0, 1, 2, 3, 255])],
            ),
        ),
        (
            "256-color 33x17 last-row end",
            encoded(
                33,
                17,
                &palette(255)
                    .into_iter()
                    .chain([9, 8, 7])
                    .collect::<Vec<_>>(),
                &[frame(0, 0, 33, 17, &(0..=u8::MAX).collect::<Vec<_>>())],
            ),
        ),
        ("composed transparent 32x16 on 40x20", composed_sub),
    ] {
        for policy in POLICIES {
            let before = rgb_4px_chunks();
            let got = gif_by_palette_indices(&bytes, policy)
                .unwrap_or_else(|e| panic!("{name} {policy:?} decode failed: {e}"))
                .unwrap_or_else(|| panic!("{name} {policy:?} expected indexed decode"));
            let chunks = rgb_4px_chunks() - before;
            let want = apply_transparency(
                image::load_from_memory_with_format(&bytes, image::ImageFormat::Gif)
                    .unwrap_or_else(|e| panic!("{name} {policy:?} ref decode failed: {e}")),
                &bytes,
                policy,
            );
            assert_same_image(&got, &want, &format!("{name} {policy:?}"));
            if matches!(policy, TransparencyPolicy::KeepAlpha) {
                assert_eq!(chunks, 0, "{name} {policy:?} must stay on RGBA road");
            } else {
                assert!(chunks > 0, "{name} {policy:?} must enter packed 4-px road");
            }
        }
    }
}

#[test]
fn outside_fill_uses_blank_slot_256_not_palette_entry_255_on_both_roads_and_gates() {
    let mut pal = palette(255);
    pal.extend_from_slice(&[0x10, 0x90, 0xE0]);

    let cases: [(&str, u16, u16, u16, u16, u16, u16); 4] = [
        ("in-place <512", 16, 14, 0, 2, 16, 10),
        ("in-place >=512", 32, 20, 0, 2, 32, 16),
        ("composed <512", 16, 14, 2, 2, 10, 10),
        ("composed >=512", 40, 20, 3, 2, 32, 16),
    ];

    for (name, sw, sh, left, top, fw, fh) in cases {
        let bytes = encoded(
            sw,
            sh,
            &pal,
            &[frame(left, top, fw, fh, &(0..=u8::MAX).collect::<Vec<_>>())],
        );
        for policy in POLICIES {
            let got = gif_by_palette_indices(&bytes, policy)
                .unwrap_or_else(|e| panic!("{name} {policy:?} decode failed: {e}"))
                .unwrap_or_else(|| panic!("{name} {policy:?} expected indexed decode"));
            let want_outside: &[u8] = match policy {
                TransparencyPolicy::KeepAlpha => &[0, 0, 0, 0],
                TransparencyPolicy::DropAlpha => &[0, 0, 0],
                TransparencyPolicy::CompositeOverWhite => &[255, 255, 255],
            };
            let stride = want_outside.len();
            let raw = got.as_bytes();
            let (sw_u, sh_u) = (usize::from(sw), usize::from(sh));
            let (l_u, t_u, r_u, b_u) = (
                usize::from(left),
                usize::from(top),
                usize::from(left + fw),
                usize::from(top + fh),
            );
            for y in 0..sh_u {
                for x in 0..sw_u {
                    if y < t_u || y >= b_u || x < l_u || x >= r_u {
                        let off = (y * sw_u + x) * stride;
                        assert_eq!(
                            &raw[off..off + stride],
                            want_outside,
                            "{name} {policy:?} outside pixel ({x},{y}) must equal policy blank, not palette[255]"
                        );
                    }
                }
            }
            let want = apply_transparency(
                image::load_from_memory_with_format(&bytes, image::ImageFormat::Gif)
                    .unwrap_or_else(|e| panic!("{name} {policy:?} ref decode failed: {e}")),
                &bytes,
                policy,
            );
            assert_same_image(&got, &want, &format!("{name} {policy:?}"));
        }
    }
}
