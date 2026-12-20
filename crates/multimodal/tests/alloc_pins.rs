//! Allocation pins of the media pipeline, per image class and stage: what the decode,
//! a copy of the decoded frame (the gateway borrows its frames and makes none; the pin
//! holds what one costs a caller that makes it), the one-pass preprocess into
//! the wire's dtype and the move of the wire bytes allocate today, counted by a global
//! allocator. A pin holds the count where it stands, so a copy that comes back (or a new
//! one) fails the test; it is lowered on purpose when a copy goes.
//!
//! The counts are exact for the stages the crate owns outright (the copy, the preprocess
//! and the move). Every task runs inline on the test thread, because a window counts
//! what its own thread allocates: work handed to a pool thread would allocate there
//! and the pin would read low. The decode's own calls depend on which decoder is loaded
//! (TurboJPEG and libwebp are runtime bindings; their C allocations never reach this
//! allocator), so the decode pin counts the large buffers only, per decoder: the TurboJPEG
//! binding decodes a frame of 256 KiB or more into a buffer from the pool, and the fallback
//! decoder's eight-bit frame comes from it too. A PNG of an eight-bit layout decodes into a
//! pool buffer under either, and an alpha channel composited over white is written into one.
//! The warm pass returns its buffers the way a request does (the frame dropped, the wire
//! payload sent), so the pins hold the steady state of the buffer pool: a decoded frame or a
//! wire the pool serves counts no large buffer.
//! A separate executable, so it can declare the counting allocator.
//!
//! `MM_PINS_RECORD=1 cargo test -p llm-multimodal --test alloc_pins -- --nocapture`
//! prints the table instead of asserting, for re-pinning after a change that moves a
//! count on purpose. The preprocess calls are pinned per resize row path (the torch module's
//! plain loops or NEON rows on the targets that run them, the Pillow-exact passes' portable
//! rows, AVX2 arm or AVX-512 arm on x86-64): a re-pin records each count on its own path
//! (`row_path` names this host's), and a failing run prints its table with the failure.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::print_stdout)]

mod common;

use std::{
    io::Cursor,
    path::Path,
    sync::{Arc, Barrier, Mutex, MutexGuard},
};

use bytes::Bytes;
use common::counting_alloc::{Counting, LARGE, OWN};
use image::{DynamicImage, ImageReader, RgbImage, Rgba, RgbaImage};
use llm_multimodal::{
    buffer_pool::{self, recycled_bytes},
    configure_parallelism,
    encoder_inputs::{EncoderDtype, EncoderInput, ModelSpecificValue, PreprocessedEncoderInputs},
    jpeg_turbo::turbojpeg_available,
    minimax_resize::SGLANG_RESIZE_KEY,
    types::{ImageDetail, ImageFrame, ImageSize, ImageSource, TransparencyPolicy},
    vision::{
        preprocessor_config::PreProcessorConfig,
        processors::{
            nemotron_omni::NemotronGeometry, DeepseekV41Processor, Gemma4Processor,
            Inkling2ImageProcessor, InklingImageProcessor, MiniMaxM3VisionProcessor,
            MuseSparkVisionProcessor, NemotronOmniProcessor, Qwen3VLProcessor, Step3VLProcessor,
        },
        transforms::{resize_bicubic_pil, resize_bilinear_pil, resize_lanczos_pil},
        TransformError, VideoClipOptions, VisionPreProcessor,
    },
    MediaConnector, Modality, ModelMetadata, ModelRegistry, Parallelism, RgbFrameRef, Tokenizer,
    VideoSamplingInfo,
};

#[global_allocator]
static GLOBAL: Counting = Counting;

/// A window counts its own thread alone, but what a path allocates depends on what the
/// process holds (its buffer pool, its parallelism mode) and libtest runs tests on
/// parallel threads: every measured window holds this lock.
static WINDOW: Mutex<()> = Mutex::new(());

fn window() -> MutexGuard<'static, ()> {
    WINDOW
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Count {
    calls: usize,
    bytes: usize,
    large: usize,
}

fn counted<T>(work: impl FnOnce() -> T) -> (T, Count) {
    let [calls, bytes, large] = OWN.get();
    let value = work();
    let [calls_after, bytes_after, large_after] = OWN.get();
    let count = Count {
        calls: calls_after - calls,
        bytes: bytes_after - bytes,
        large: large_after - large,
    };
    (value, count)
}

/// A window reads what its own thread allocates: a thread that allocates beside it, as
/// the test harness and a test that starts or ends do, adds nothing to it.
#[test]
fn a_counted_window_reads_its_own_thread_alone() {
    let _window = window();
    let (start, done) = (Barrier::new(2), Barrier::new(2));
    std::thread::scope(|scope| {
        scope.spawn(|| {
            start.wait();
            for _ in 0..1000 {
                drop(std::hint::black_box(Vec::<u8>::with_capacity(64)));
            }
            done.wait();
        });
        let ((), count) = counted(|| {
            start.wait();
            done.wait();
        });
        assert_eq!(
            count,
            Count {
                calls: 0,
                bytes: 0,
                large: 0
            },
            "a thread beside the window allocated 1,000 times"
        );
    });
}

/// A slice of a 1-D value allocates its copy of the rows and nothing beside it.
#[test]
fn a_one_dim_slice_allocates_its_copy_alone() {
    let _window = window();
    let values = [
        ModelSpecificValue::IntVec(vec![4, 5, 6]),
        ModelSpecificValue::UintVec(vec![4, 5, 6]),
        ModelSpecificValue::FloatVec(vec![4.0, 5.0, 6.0]),
        ModelSpecificValue::TupleVec(vec![(1, 2), (3, 4), (5, 6)]),
    ];
    for value in &values {
        let (sliced, count) = counted(|| value.slice_first_dim(1, 2));
        let sliced = sliced.unwrap();
        assert_eq!(count.calls, 1, "{value:?} sliced to {sliced:?}");
    }
}

/// The Qwen3-VL family's image preprocessing settings (its checkpoint's
/// `preprocessor_config.json`): 16-pixel patches merged two by two, 65,536 to 16,777,216
/// pixels, bicubic.
const CONFIG: &str = r#"{"do_convert_rgb": true, "do_normalize": true, "do_rescale": true, "do_resize": true,
 "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "merge_size": 2, "patch_size": 16,
 "resample": 3, "rescale_factor": 0.00392156862745098, "size": {"longest_edge": 16777216, "shortest_edge": 65536},
 "temporal_patch_size": 2}"#;

/// The encoded bytes of one class.
struct Class {
    name: &'static str,
    bytes: Vec<u8>,
}

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/images")
            .join(name),
    )
    .expect("fixture")
}

/// A 640x480 RGBA PNG with a soft alpha ramp, made here: the fixtures carry no RGBA image.
fn rgba_png() -> Vec<u8> {
    let image = RgbaImage::from_fn(640, 480, |x, y| {
        Rgba([
            (x % 256) as u8,
            (y % 256) as u8,
            ((x + y) % 256) as u8,
            (x / 3 % 256) as u8,
        ])
    });
    let mut out = Vec::new();
    DynamicImage::ImageRgba8(image)
        .write_to(&mut Cursor::new(&mut out), image::ImageFormat::Png)
        .expect("png");
    out
}

/// A 640x480 GIF of one frame over the whole screen, of 256 colours, the first index
/// transparent, made here: the decode reads it by its palette indices. Its size is the RGBA
/// PNG's, so the processor is handed the same RGB8 frame.
fn gif() -> Vec<u8> {
    let image = RgbaImage::from_fn(640, 480, |x, y| {
        let index = ((x / 40) + 16 * (y / 30)) as u8;
        Rgba([
            index,
            !index,
            index ^ 0x5A,
            if index == 0 { 0 } else { 255 },
        ])
    });
    let mut out = Vec::new();
    DynamicImage::ImageRgba8(image)
        .write_to(&mut Cursor::new(&mut out), image::ImageFormat::Gif)
        .expect("gif");
    out
}

fn classes() -> Vec<Class> {
    vec![
        Class {
            name: "jpeg-large",
            bytes: fixture("large.jpg"),
        },
        Class {
            name: "jpeg-small",
            bytes: fixture("small.jpg"),
        },
        Class {
            name: "jpeg-grayscale",
            bytes: fixture("grayscale.jpg"),
        },
        Class {
            name: "jpeg-cmyk",
            bytes: fixture("cmyk_adobe_16x16.jpg"),
        },
        Class {
            name: "png-rgb",
            bytes: fixture("deepseek_v41_carrots.png"),
        },
        Class {
            name: "png-rgba",
            bytes: rgba_png(),
        },
        Class {
            name: "gif",
            bytes: gif(),
        },
    ]
}

/// The frame as the gateway builds it from fetched bytes: the header read for the size,
/// the pixels still encoded.
fn frame(bytes: &[u8]) -> Arc<ImageFrame> {
    let (width, height) = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .expect("format")
        .into_dimensions()
        .expect("dimensions");
    Arc::new(
        ImageFrame::encoded(
            Bytes::copy_from_slice(bytes),
            ImageDetail::Auto,
            ImageSource::InlineBytes,
            String::new(),
            ImageSize::new(width, height),
            None,
        )
        .with_transparency(TransparencyPolicy::CompositeOverWhite),
    )
}

/// What one class allocates at every stage.
struct Measured {
    decode: Count,
    copy: Count,
    preprocess: Count,
    serialize: Count,
    decoded_bytes: usize,
    wire_bytes: usize,
}

fn measure(processor: &dyn VisionPreProcessor, class: &Class) -> Measured {
    // Warm: the first pass pays for the decoder binding, the thread-local scratch and the
    // processor's one-time tables, the second keeps the resize kernels of the sizes it
    // meets again; the pins hold the steady state.
    for _ in 0..2 {
        let warm = frame(&class.bytes);
        ImageFrame::decode_all(std::slice::from_ref(&warm)).expect("decode");
        let image = warm.image().expect("image").clone();
        let inputs = processor
            .preprocess_wire(&[&image], EncoderDtype::BFloat16)
            .expect("one-pass")
            .expect("preprocess");
        // The wire payload returns its buffer once sent, as in the gateway; the
        // warm frame returns its pixels when it drops at the end of this block.
        drop(recycled_bytes(
            inputs
                .encoder_input
                .into_bytes_as(EncoderDtype::BFloat16)
                .expect("wire"),
        ));
    }
    let frame = frame(&class.bytes);
    let ((), decode) =
        counted(|| ImageFrame::decode_all(std::slice::from_ref(&frame)).expect("decode"));
    let (image, copy) = counted(|| frame.image().expect("image").clone());
    let decoded_bytes = image.as_bytes().len();
    let (inputs, preprocess) = counted(|| {
        processor
            .preprocess_wire(&[&image], EncoderDtype::BFloat16)
            .expect("one-pass")
            .expect("preprocess")
    });
    let (wire, serialize) = counted(|| {
        inputs
            .encoder_input
            .into_bytes_as(EncoderDtype::BFloat16)
            .expect("wire")
    });
    Measured {
        decode,
        copy,
        preprocess,
        serialize,
        decoded_bytes,
        wire_bytes: wire.len(),
    }
}

/// The pins: per class, the decode's large buffers, the copy's calls and large buffers,
/// the preprocess's calls and large buffers, the move's calls. Today's values, with the
/// copy that each large buffer is.
///
/// - decode: the large buffers of the decode (the decoded frame, the decoder's own planes,
///   a copy of a large encoded file; a small input decodes under the threshold), per
///   decoder (`Frames`): each takes an eight-bit frame of 256 KiB or more from the buffer
///   pool, where the warm pass left one. The calls are not pinned: they differ between the
///   two decoders in their bookkeeping.
/// - copy: one call, one large buffer: a clone of the decoded frame, made by this test.
///   The gateway borrows the frame's own pixels and makes no such copy; the pin holds
///   what one costs a caller that makes it.
/// - preprocess: the calls of the resize, the layout and the wire write of one image, one
///   count per resize row path (`Calls`), and the large buffers among them (the same
///   under either decoder and on either path: both hand the processor RGB8 pixels). The
///   Pillow-exact passes, which run these resizes on x86-64, keep the kernels of the
///   resizes the process met again, so the counted pass builds none behind the warm ones:
///   four calls fewer an axis that changes, and the width taps of the AVX2 or AVX-512 arm.
/// - serialize: zero: the wire bytes move.
struct Pin {
    class: &'static str,
    decode_large: Frames,
    copy: (usize, usize),
    preprocess_calls: Calls,
    preprocess_large: Large,
    serialize_calls: usize,
}

/// A large-buffer count per decoder: the TurboJPEG binding when it is loaded, the fallback
/// decoder otherwise.
struct Frames {
    fallback: usize,
    turbo: usize,
}

impl Frames {
    fn here(&self) -> usize {
        if turbojpeg_available() {
            self.turbo
        } else {
            self.fallback
        }
    }
}

/// A call count per resize row path. On the targets that run `vision/torch_resample.rs`
/// the rows are its plain loops (`scalar`) or its NEON rows (`neon`: the vector width pass
/// collects wide taps and a scratch row of its own, and its height pass skips the scalar
/// path's sums buffer); on x86-64 they are the Pillow-exact passes of
/// `vision/transforms.rs` (`portable`, or the `avx2` and `avx512` arms with a scratch row
/// per band; on the `avx2` arm taps that fit 16 bits allocate no high halves, and a width
/// pass over them holds two tables more: a second layout of the taps and where every four
/// outputs start), so a class counts a few calls more or fewer per path. Every count is
/// recorded on its own path (the other arms forced off on a host that has them); CI runs
/// this test on each architecture.
struct Calls {
    scalar: usize,
    neon: usize,
    portable: usize,
    avx2: usize,
    avx512: usize,
}

impl Calls {
    fn here(&self) -> usize {
        match row_path() {
            "neon" => self.neon,
            "portable" => self.portable,
            "avx2" => self.avx2,
            "avx512" => self.avx512,
            _ => self.scalar,
        }
    }
}

/// A large-buffer count of the preprocess per architecture: on x86-64 the banded passes take
/// a resized photo's bytes from the pool, which serves them in the steady state; the torch
/// module's rows elsewhere allocate their own.
struct Large {
    x86_64: usize,
    other: usize,
}

impl Large {
    fn here(&self) -> usize {
        if cfg!(target_arch = "x86_64") {
            self.x86_64
        } else {
            self.other
        }
    }
}

/// The rows this host resizes through, the way the crate decides them: on x86-64 the
/// AVX-512 arm needs the five features `transforms::avx512::detected` reads, else AVX2, else
/// the portable rows; on AArch64 the NEON rows or the plain loops; the plain loops elsewhere.
fn row_path() -> &'static str {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            "neon"
        } else {
            "scalar"
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
            && std::arch::is_x86_feature_detected!("avx512vbmi")
        {
            "avx512"
        } else if std::arch::is_x86_feature_detected!("avx2") {
            "avx2"
        } else {
            "portable"
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        "scalar"
    }
}

const PINS: &[Pin] = &[
    Pin {
        class: "jpeg-large",
        // With TurboJPEG loaded this stage makes no large buffer: the one it
        // made belonged to the decoder the header read built, and the header
        // walk builds none.
        decode_large: Frames {
            fallback: 1,
            turbo: 0,
        },
        copy: (1, 1),
        preprocess_calls: Calls {
            scalar: 23,
            neon: 22,
            portable: 17,
            avx2: 17,
            avx512: 17,
        },
        preprocess_large: Large {
            x86_64: 1,
            other: 2,
        },
        serialize_calls: 0,
    },
    Pin {
        class: "jpeg-small",
        decode_large: Frames {
            fallback: 0,
            turbo: 0,
        },
        copy: (1, 0),
        preprocess_calls: Calls {
            scalar: 28,
            neon: 29,
            portable: 17,
            avx2: 18,
            avx512: 18,
        },
        preprocess_large: Large {
            x86_64: 0,
            other: 0,
        },
        serialize_calls: 0,
    },
    Pin {
        class: "jpeg-grayscale",
        decode_large: Frames {
            fallback: 0,
            turbo: 0,
        },
        copy: (1, 1),
        preprocess_calls: Calls {
            scalar: 28,
            neon: 29,
            portable: 16,
            avx2: 17,
            avx512: 17,
        },
        preprocess_large: Large {
            x86_64: 0,
            other: 2,
        },
        serialize_calls: 0,
    },
    Pin {
        class: "jpeg-cmyk",
        decode_large: Frames {
            fallback: 0,
            turbo: 0,
        },
        copy: (1, 0),
        preprocess_calls: Calls {
            scalar: 28,
            neon: 29,
            portable: 17,
            avx2: 18,
            avx512: 18,
        },
        preprocess_large: Large {
            x86_64: 0,
            other: 0,
        },
        serialize_calls: 0,
    },
    Pin {
        class: "png-rgb",
        decode_large: Frames {
            fallback: 1,
            turbo: 1,
        },
        copy: (1, 1),
        preprocess_calls: Calls {
            scalar: 22,
            neon: 21,
            portable: 16,
            avx2: 16,
            avx512: 16,
        },
        preprocess_large: Large {
            x86_64: 0,
            other: 1,
        },
        serialize_calls: 0,
    },
    Pin {
        class: "png-rgba",
        decode_large: Frames {
            fallback: 1,
            turbo: 1,
        },
        copy: (1, 1),
        preprocess_calls: Calls {
            scalar: 15,
            neon: 15,
            portable: 15,
            avx2: 15,
            avx512: 15,
        },
        preprocess_large: Large {
            x86_64: 0,
            other: 0,
        },
        serialize_calls: 0,
    },
    // The GIF's palette indices and its pixels both come from the pool, where the warm pass
    // left them.
    Pin {
        class: "gif",
        decode_large: Frames {
            fallback: 0,
            turbo: 0,
        },
        copy: (1, 1),
        preprocess_calls: Calls {
            scalar: 15,
            neon: 15,
            portable: 15,
            avx2: 15,
            avx512: 15,
        },
        preprocess_large: Large {
            x86_64: 0,
            other: 0,
        },
        serialize_calls: 0,
    },
];

#[test]
fn every_stage_allocates_what_it_allocates_today() {
    let _window = window();
    // Every task on this thread: a window counts its own thread alone, so work handed to a
    // pool thread would go uncounted and the pin would read low.
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let config = PreProcessorConfig::from_json(CONFIG).expect("config");
    let processor = Qwen3VLProcessor::from_preprocessor_config(&config);
    let record = std::env::var_os("MM_PINS_RECORD").is_some_and(|value| value == "1");
    let mut failures = Vec::new();
    println!("resize rows: {}", row_path());
    println!("class | stage | calls | bytes | large");
    for class in classes() {
        let measured = measure(&processor, &class);
        for (stage, count) in [
            ("decode", measured.decode),
            ("copy", measured.copy),
            ("preprocess", measured.preprocess),
            ("serialize", measured.serialize),
        ] {
            println!(
                "{} | {stage} | {} | {} | {}",
                class.name, count.calls, count.bytes, count.large
            );
        }
        println!(
            "{} | decoded {} B, wire {} B",
            class.name, measured.decoded_bytes, measured.wire_bytes
        );
        if record {
            continue;
        }
        let pin = PINS
            .iter()
            .find(|pin| pin.class == class.name)
            .expect("a pin per class");
        let checks = [
            (
                "decode large buffers",
                measured.decode.large,
                pin.decode_large.here(),
            ),
            ("copy calls", measured.copy.calls, pin.copy.0),
            ("copy large buffers", measured.copy.large, pin.copy.1),
            (
                "preprocess calls",
                measured.preprocess.calls,
                pin.preprocess_calls.here(),
            ),
            (
                "preprocess large buffers",
                measured.preprocess.large,
                pin.preprocess_large.here(),
            ),
            (
                "serialize calls",
                measured.serialize.calls,
                pin.serialize_calls,
            ),
        ];
        for (what, got, want) in checks {
            if got != want {
                failures.push(format!("{}: {what} = {got}, pinned at {want}", class.name));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "allocation pins moved (a copy came back, or one went: re-pin on purpose with MM_PINS_RECORD=1):\n{}",
        failures.join("\n")
    );
}

/// A GIF of an 11,000 by 11,000 screen (484 MB of RGBA, under the allocation limit) whose
/// first frame has no columns: the decode refuses it before it takes a buffer of the
/// screen's size, where the `image` crate's decoder takes one, zeroed, before refusing it.
/// The pool is trimmed first, so a buffer it keeps idle cannot serve the take unseen.
#[test]
fn a_gif_frame_of_no_pixels_is_refused_before_a_large_buffer_is_taken() {
    let _window = window();
    let mut file = b"GIF89a".to_vec();
    file.extend(11_000_u16.to_le_bytes());
    file.extend(11_000_u16.to_le_bytes());
    file.extend([0x80, 0, 0, 0, 0, 0, 255, 255, 255]);
    file.extend([0x2C, 0, 0, 0, 0, 0, 0, 1, 0, 0, 2, 0, 0x3B]);
    let frame = frame(&file);
    let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
    let (decoded, decode) = counted(|| ImageFrame::decode_all(std::slice::from_ref(&frame)));
    assert!(decoded.is_err(), "a frame of no pixels is refused");
    assert_eq!(decode.large, 0, "no large buffer before the refusal");
}

/// A refusal of a GIF frame of no pixels allocates what a refusal made at the same point
/// of the same file for another reason does (no colour table): the decoder's own reads of
/// the request's file, and nothing for the refusal itself, which is made once a process
/// and shared (a refusal made anew takes a decoder of its 32-byte file and its 8 KiB
/// reader).
#[test]
fn a_gif_refusal_of_a_frame_of_no_pixels_does_not_make_its_refusal_again() {
    let _window = window();
    let gif = |table: bool| {
        let mut file = b"GIF89a".to_vec();
        file.extend(40_u16.to_le_bytes());
        file.extend(50_u16.to_le_bytes());
        if table {
            file.extend([0x80, 0, 0, 0, 0, 0, 255, 255, 255]);
        } else {
            file.extend([0, 0, 0]);
        }
        file.extend([0x2C, 0, 0, 0, 0, 0, 0, 1, 0, 0, 2, 0, 0x3B]);
        file
    };
    let refuse = |file: &[u8]| {
        let frame = frame(file);
        counted(|| ImageFrame::decode_all(std::slice::from_ref(&frame)))
    };
    let (empty, no_table) = (gif(true), gif(false));
    // Warm both: the first refusal of a frame of no pixels in the process makes the
    // shared refusal.
    assert!(
        refuse(&empty).0.is_err() && refuse(&no_table).0.is_err(),
        "both refused"
    );
    let (_, refused) = refuse(&empty);
    let (_, reference) = refuse(&no_table);
    assert!(
        refused.bytes <= reference.bytes + 1024,
        "a refusal of a frame of no pixels takes {} bytes, a refusal at the same point {}",
        refused.bytes,
        reference.bytes
    );
}

/// Every transparency policy. The `match` stops compiling when a policy is added, so the
/// list beside it cannot be left short.
fn every_policy() -> [TransparencyPolicy; 3] {
    let policies = [
        TransparencyPolicy::KeepAlpha,
        TransparencyPolicy::CompositeOverWhite,
        TransparencyPolicy::DropAlpha,
    ];
    for policy in policies {
        match policy {
            TransparencyPolicy::KeepAlpha
            | TransparencyPolicy::CompositeOverWhite
            | TransparencyPolicy::DropAlpha => {}
        }
    }
    policies
}

/// A 1024x768 GIF of one frame at (`left`, `top`), `width` by `height`, of 16 colours,
/// index 0 transparent, interlaced or not.
fn placed_gif(left: u16, top: u16, width: u16, height: u16, interlaced: bool) -> Vec<u8> {
    let palette: Vec<u8> = (0..16_u8)
        .flat_map(|index| [index * 16, !index, index ^ 0x5A])
        .collect();
    let mut out = Vec::new();
    let mut encoder = gif::Encoder::new(&mut out, 1024, 768, &palette).expect("a screen");
    let pixels = usize::from(width) * usize::from(height);
    let frame = gif::Frame {
        left,
        top,
        width,
        height,
        transparent: Some(0),
        interlaced,
        buffer: std::borrow::Cow::Owned((0..pixels).map(|pixel| (pixel % 16) as u8).collect()),
        ..gif::Frame::default()
    };
    encoder.write_frame(&frame).expect("a frame");
    drop(encoder);
    out
}

/// The most bytes of buffers of [`LARGE`] bytes or more the calling thread holds at once
/// while `work` runs, over what it held before, with the pool trimmed first.
fn peak_large_bytes(work: impl FnOnce()) -> usize {
    use common::counting_alloc::HELD_BYTES;
    let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
    let [held, _] = HELD_BYTES.get();
    HELD_BYTES.set([held, held]);
    work();
    let [_, most] = HELD_BYTES.get();
    most - held
}

/// A GIF's decode holds, at its peak, no more bytes of large buffers than the `image`
/// crate's decoder and the policy after it hold for the same file, and no more than that
/// decoder reserves against the allocation limit, under each policy, for a whole frame, a
/// frame of whole rows between blank rows and a frame apart from the screen, each
/// interlaced and not. The `image` crate's decoder holds the RGBA screen (a buffer of the
/// pool's class), the frame's own RGBA buffer where it reads the frame apart, the `gif`
/// crate's index scratch (all of a frame's indices where the frame is not interlaced: a
/// byte a pixel beyond its reservation) and the flattened copy where the policy drops
/// alpha; its reservation is the screen's RGBA image, as the pool holds it, and the
/// frame's where it is read apart.
#[test]
fn a_gif_decode_holds_no_more_than_the_image_decoder_and_its_reservation() {
    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the peak is the calling thread's: this test must own the process's mode"
    );
    let screen_pixels = 1024 * 768;
    for (name, (left, top, width, height), interlaced) in [
        ("whole", (0, 0, 1024, 768), false),
        ("whole interlaced", (0, 0, 1024, 768), true),
        ("rows", (0, 100, 1024, 500), false),
        ("rows interlaced", (0, 100, 1024, 500), true),
        ("apart", (10, 20, 800, 500), false),
        ("apart interlaced", (10, 20, 800, 500), true),
    ] {
        let file = placed_gif(left, top, width, height, interlaced);
        let frame_pixels = usize::from(width) * usize::from(height);
        let apart = name.starts_with("apart");
        // What the decoder reserves, as the pool holds the screen's share (a buffer of its
        // class).
        let reserved = buffer_pool::allocation_capacity(4 * screen_pixels)
            + if apart { 4 * frame_pixels } else { 0 };
        for policy in every_policy() {
            let decoded = Arc::new(
                ImageFrame::encoded(
                    Bytes::copy_from_slice(&file),
                    ImageDetail::Auto,
                    ImageSource::InlineBytes,
                    String::new(),
                    ImageSize::new(1024, 768),
                    None,
                )
                .with_transparency(policy),
            );
            let ours = peak_large_bytes(|| {
                ImageFrame::decode_all(std::slice::from_ref(&decoded)).expect("decodes");
            });
            drop(decoded);
            // The general arm's road through the `image` crate's decoder, with the buffers it
            // takes: the RGBA screen from the pool (a buffer of the pool's class), the
            // decoder's own, and the flattened copy (from the pool for the composite, a plain
            // vector for alpha dropped).
            let theirs = peak_large_bytes(|| {
                use image::ImageDecoder as _;
                let decoder = ImageReader::new(Cursor::new(&file))
                    .with_guessed_format()
                    .expect("format")
                    .into_decoder()
                    .expect("a decoder");
                let total = usize::try_from(decoder.total_bytes()).expect("a size");
                let mut screen = vec![0_u8; buffer_pool::allocation_capacity(total)];
                decoder.read_image(&mut screen[..total]).expect("decodes");
                let flattened = match policy {
                    TransparencyPolicy::KeepAlpha => Vec::new(),
                    TransparencyPolicy::CompositeOverWhite => {
                        vec![0_u8; buffer_pool::allocation_capacity(3 * screen_pixels)]
                    }
                    TransparencyPolicy::DropAlpha => vec![0_u8; 3 * screen_pixels],
                };
                drop((screen, flattened));
            });
            assert!(
                ours <= theirs && ours <= reserved,
                "{name}, {policy:?}: the decode holds {ours} bytes at its peak, the image \
                 decoder and the policy {theirs}, its reservation {reserved}"
            );
        }
    }
}

/// The clip's output returns its buffer to the pool, as a sent request's does.
fn returned(inputs: PreprocessedEncoderInputs) {
    match inputs.encoder_input {
        EncoderInput::U8 { patches, .. } => {
            buffer_pool::recycle(patches.into_raw_vec_and_offset().0);
        }
        EncoderInput::Wire { bytes, .. } => buffer_pool::recycle(bytes),
        EncoderInput::SharedWire { bytes, .. } => bytes.recycle(),
        EncoderInput::F32(_) => {}
    }
}

/// The 64-bit FNV-1a hash of `bytes`: the clip's output, read across two trees.
fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// Frame `index` of a synthetic 1920 x 1080 clip: a gradient that moves with the index.
fn clip_frame(index: usize) -> DynamicImage {
    let shift = (index * 7) as u32;
    DynamicImage::ImageRgb8(RgbImage::from_fn(1920, 1080, |x, y| {
        let shade = (x + 3 * y + shift) % 256;
        image::Rgb([shade as u8, (shade / 2) as u8, (255 - shade) as u8])
    }))
}

/// Frames of a 1080p clip through the video path: every frame resized to the grid
/// (1080 rows round to 1088) and the frames patchified two by two into one pooled
/// buffer. The allocation calls and the large buffers are pinned for a four-frame
/// clip; a copy of a frame that comes back raises the large count by one per frame.
/// The calls are pinned per resize row path, as the image classes' are: the height
/// pass's scalar rows allocate a sums row the vector rows do not.
/// `MM_VIDEO_FRAMES=<n>` reads a clip of `n` frames instead (printed, not pinned).
/// The output's fingerprint prints with the counts, for a reading across two trees.
#[test]
fn a_clip_s_frames_allocate_what_they_allocate_today() {
    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let config = PreProcessorConfig::from_json(CONFIG).expect("config");
    let processor = Qwen3VLProcessor::from_config_for(&config, Modality::Video);
    let clip = VideoClipOptions::sampled_at(2.0);
    let frame_count = std::env::var("MM_VIDEO_FRAMES").ok().map(|value| {
        value
            .parse::<usize>()
            .expect("MM_VIDEO_FRAMES is a frame count")
    });
    let frames: Vec<DynamicImage> = (0..frame_count.unwrap_or(VIDEO_FRAMES))
        .map(clip_frame)
        .collect();
    // Warm: the first clip pays for the thread-local scratch and the pool's buffer.
    returned(
        processor
            .preprocess_video(&frames, &clip)
            .expect("warm clip"),
    );
    let (inputs, count) = counted(|| processor.preprocess_video(&frames, &clip).expect("clip"));
    let fingerprint = match &inputs.encoder_input {
        EncoderInput::U8 { patches, .. } => {
            fnv1a(patches.as_slice_memory_order().expect("contiguous patches"))
        }
        other => panic!("the video path writes byte patches, got {other:?}"),
    };
    println!(
        "video {}x1920x1080 | preprocess | {} | {} | {} | fingerprint {fingerprint:016x}",
        frames.len(),
        count.calls,
        count.bytes,
        count.large
    );
    returned(inputs);
    if frame_count.is_some() || std::env::var_os("MM_PINS_RECORD").is_some_and(|v| v == "1") {
        return;
    }
    assert_eq!(
        (count.calls, count.large),
        (VIDEO_CALLS.here(), VIDEO_LARGE),
        "allocation calls and large buffers per four-frame 1080p clip (re-pin on purpose with MM_PINS_RECORD=1)"
    );
}

/// The four-frame clip's pins: the calls per resize row path and the large buffers
/// of its preprocess. A path's count is recorded with the other rows forced off (a
/// host without the vector unit records the plain loops' count as it stands). On
/// x86-64 the clip takes the kernels of the resize from the process's kept sets, which
/// the warm clip filled, so it builds none and a frame behind the first adds a handful
/// of calls; on the other targets every frame builds its own kernel, four calls.
const VIDEO_FRAMES: usize = 4;
const VIDEO_CALLS: Calls = Calls {
    scalar: 41,
    neon: 37,
    portable: 21,
    avx2: 21,
    avx512: 21,
};
const VIDEO_LARGE: usize = 4;

/// A Gemma 4 clip writes every frame straight into the one patch tensor of the clip:
/// four frames already at the size of the resize rule take no resize, and the one large
/// buffer the clip allocates is that tensor, with no float buffer a frame beside it.
#[test]
fn a_gemma4_clip_writes_its_frames_into_one_tensor() {
    let _window = window();
    let processor =
        Gemma4Processor::from_config_for(&PreProcessorConfig::default(), Modality::Video)
            .expect("video processor");
    let clip = VideoClipOptions::sampled_at(2.0);
    // 384 x 384 holds 576 patches of the 630 the video budget allows: the rule keeps it.
    let (side, frames) = (384_usize, 4);
    let frame_bytes = side * side * 3;
    let data: Vec<u8> = (0..frame_bytes * frames)
        .map(|index| (index % 251) as u8)
        .collect();
    let views: Vec<RgbFrameRef<'_>> = data
        .chunks_exact(frame_bytes)
        .map(|data| RgbFrameRef {
            width: side as u32,
            height: side as u32,
            data,
        })
        .collect();
    let (inputs, count) = counted(|| processor.preprocess_video_rgb(&views, &clip).expect("clip"));
    let tensor = size_of_val(floats(&inputs));
    assert_eq!(count.large, 1, "the clip tensor alone: {count:?}");
    assert!(
        count.bytes < tensor + tensor / 8,
        "{count:?} for a tensor of {tensor} bytes"
    );
}

/// A malformed first Gemma 4 video frame fails with `ShapeError` before building resize kernels.
#[test]
fn a_malformed_gemma4_video_frame_builds_no_resize_kernels() {
    let _window = window();
    let _ = buffer_pool::trim_if_quiet();
    let _ = buffer_pool::trim_if_quiet();
    let processor =
        Gemma4Processor::from_config_for(&PreProcessorConfig::default(), Modality::Video)
            .expect("video processor");
    let clip = VideoClipOptions::sampled_at(2.0);
    // 200_000 x 1 -> 3360 x 48 would allocate ~8 MiB of kernel weights if built before `rgb()`.
    let bad = RgbFrameRef {
        width: 200_000,
        height: 1,
        data: &[0_u8; 3],
    };
    let batch_tensor_bytes = 2 * 630 * 768 * size_of::<f32>();
    let (result, count) = counted(|| processor.preprocess_video_rgb(&[bad, bad], &clip));
    assert!(
        matches!(result, Err(TransformError::ShapeError(ref msg)) if msg.contains("has 3 bytes")),
        "{result:?}"
    );
    assert!(
        count.large <= 1 && count.bytes < batch_tensor_bytes + 2_048,
        "malformed frame must allocate no resize kernels or writer table: {count:?}"
    );
}

/// A batch that trips both output reservation and frame validation returns `ReserveRefused`.
#[test]
fn gemma4_reserve_refusal_precedes_malformed_frame_shape_error() {
    use common::counting_alloc::refuse;

    let _window = window();
    let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
    let clip = VideoClipOptions::sampled_at(2.0);
    let bad = RgbFrameRef {
        width: 64,
        height: 64,
        data: &[],
    };
    let zero = RgbFrameRef {
        width: 0,
        height: 16,
        data: &[],
    };

    // 70 * 3 * patch^2 * 4 fits `usize` and exceeds `isize::MAX`, guaranteeing `CapacityOverflow`.
    #[cfg(target_pointer_width = "64")]
    const OVERFLOW_PATCH: usize = 1 << 27;
    #[cfg(target_pointer_width = "32")]
    const OVERFLOW_PATCH: usize = 1 << 11;
    let huge_cfg = PreProcessorConfig::from_json(&format!(
        r#"{{"patch_size":{OVERFLOW_PATCH},"pooling_kernel_size":1,"max_soft_tokens":70,"video_processor_type":"Gemma4VideoProcessor"}}"#
    ))
    .expect("huge cfg");
    let huge_proc = Gemma4Processor::from_config_for(&huge_cfg, Modality::Video).expect("proc");
    let over_res = huge_proc.preprocess_video_rgb(&[bad], &clip);
    assert!(
        matches!(
            over_res,
            Err(TransformError::ReserveRefused(ref msg))
                if msg.contains("exceeded the collection's maximum")
        ),
        "over-cap reservation must fail with CapacityOverflow ahead of frame bytes, got {over_res:?}"
    );

    let processor =
        Gemma4Processor::from_config_for(&PreProcessorConfig::default(), Modality::Video)
            .expect("video processor");
    let batch_bytes = 2 * 630 * 768 * size_of::<f32>();
    for (label, frames) in [("short_bytes", [bad, bad]), ("empty_dims", [zero, zero])] {
        let _guard = refuse(batch_bytes);
        let res = processor.preprocess_video_rgb(&frames, &clip);
        drop(_guard);
        assert!(
            matches!(res, Err(TransformError::ReserveRefused(_))),
            "{label}: expected ReserveRefused before frame ShapeError, got {res:?}"
        );
    }
}

/// A refused Gemma 4 batch returns its pooled `f32` buffer so the next valid batch stays warm.
#[test]
fn gemma4_refused_clip_returns_pooled_output_buffer_for_next_valid_clip() {
    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    // Empty the process-wide float shelf and byte pool before warm-up so earlier pins cannot
    // mask a dropped warm buffer.
    let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
    let good: Vec<u8> = (0..48 * 48 * 3)
        .map(|i| ((i * 19 + 7) % 251) as u8)
        .collect();
    let short = vec![11_u8; 48 * 48 * 3 - 3];
    std::thread::scope(|scope| {
        scope
            .spawn(|| {
                let processor = Gemma4Processor::from_config_for(
                    &PreProcessorConfig::default(),
                    Modality::Video,
                )
                .expect("video processor");
                let clip = VideoClipOptions::sampled_at(2.0);
                let ok_frame = RgbFrameRef {
                    width: 48,
                    height: 48,
                    data: &good,
                };
                let bad_frame = RgbFrameRef {
                    width: 48,
                    height: 48,
                    data: &short,
                };
                // Warm the thread's F32_LOCAL pool with a 2-frame output buffer.
                let warm = processor
                    .preprocess_video_rgb(&[ok_frame, ok_frame], &clip)
                    .expect("warm clip");
                drop(
                    warm.encoder_input
                        .into_bytes_as(EncoderDtype::Float32)
                        .expect("return warm"),
                );

                // Baseline: valid clip right after a valid clip reuses the warm buffer.
                let (ok_out, ok_count) = counted(|| {
                    processor
                        .preprocess_video_rgb(&[ok_frame, ok_frame], &clip)
                        .expect("valid after valid")
                });
                let ok_ptr = match &ok_out.encoder_input {
                    EncoderInput::F32(arr) => arr.as_ptr() as usize,
                    _ => panic!("expected F32"),
                };
                let ok_bytes = ok_out
                    .encoder_input
                    .into_bytes_as(EncoderDtype::Float32)
                    .expect("return ok");
                let batch_tensor_bytes = 2 * 630 * 768 * size_of::<f32>();
                assert!(
                    ok_count.bytes < batch_tensor_bytes,
                    "warm valid clip must reuse batch tensor: {ok_count:?}"
                );

                // Refused clip takes the pooled buffer and must hand it back on error.
                let err = processor.preprocess_video_rgb(&[ok_frame, bad_frame], &clip);
                assert!(matches!(err, Err(TransformError::ShapeError(_))), "{err:?}");

                // Next valid clip must reuse the same warm buffer with identical allocation count.
                let (after_out, after_count) = counted(|| {
                    processor
                        .preprocess_video_rgb(&[ok_frame, ok_frame], &clip)
                        .expect("valid after refused")
                });
                let after_ptr = match &after_out.encoder_input {
                    EncoderInput::F32(arr) => arr.as_ptr() as usize,
                    _ => panic!("expected F32"),
                };
                let after_bytes = after_out
                    .encoder_input
                    .into_bytes_as(EncoderDtype::Float32)
                    .expect("return after");
                assert_eq!(
                    after_count.large, ok_count.large,
                    "refused clip dropped warm buffer: ok={ok_count:?} after={after_count:?}"
                );
                assert_eq!(
                    after_count.bytes, ok_count.bytes,
                    "valid-after-refused allocated differently: ok={ok_count:?} after={after_count:?}"
                );
                assert_eq!(after_ptr, ok_ptr, "must reuse the same warm f32 buffer");
                assert_eq!(after_bytes, ok_bytes, "bytes must match valid-after-valid");
            })
            .join()
            .expect("warm refusal thread");
    });
}

/// Larger refused clips with fresh len-0 reservations must not evict a warm pooled output buffer.
#[test]
fn gemma4_larger_refused_clips_do_not_evict_warm_pooled_output_buffer() {
    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    // The refused 3- and 4-frame clips miss this thread's pool and read the process's shelf
    // before they reserve: empty it so they reserve fresh storage as the pin assumes.
    let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
    let good: Vec<u8> = (0..48 * 48 * 3)
        .map(|i| ((i * 19 + 7) % 251) as u8)
        .collect();
    let short = vec![11_u8; 48 * 48 * 3 - 3];
    std::thread::scope(|scope| {
        scope
            .spawn(|| {
                let processor = Gemma4Processor::from_config_for(
                    &PreProcessorConfig::default(),
                    Modality::Video,
                )
                .expect("video processor");
                let clip = VideoClipOptions::sampled_at(2.0);
                let ok_frame = RgbFrameRef {
                    width: 48,
                    height: 48,
                    data: &good,
                };
                let bad_frame = RgbFrameRef {
                    width: 48,
                    height: 48,
                    data: &short,
                };
                // Warm the thread's two-slot F32_LOCAL pool with a populated 2-frame output buffer.
                let warm = processor
                    .preprocess_video_rgb(&[ok_frame, ok_frame], &clip)
                    .expect("warm 2-frame clip");
                drop(
                    warm.encoder_input
                        .into_bytes_as(EncoderDtype::Float32)
                        .expect("return warm"),
                );
                let (ok_out, ok_count) = counted(|| {
                    processor
                        .preprocess_video_rgb(&[ok_frame, ok_frame], &clip)
                        .expect("baseline 2-frame clip")
                });
                let ok_ptr = match &ok_out.encoder_input {
                    EncoderInput::F32(arr) => arr.as_ptr() as usize,
                    _ => panic!("expected F32"),
                };
                let ok_bytes = ok_out
                    .encoder_input
                    .into_bytes_as(EncoderDtype::Float32)
                    .expect("return baseline");

                // Refused 3-frame then 4-frame clips miss the 2-frame slot and allocate fresh len-0
                // reservations; dropping them leaves the warm 2-frame buffer intact in F32_LOCAL.
                let err3 = processor.preprocess_video_rgb(&[ok_frame, ok_frame, bad_frame], &clip);
                assert!(
                    matches!(err3, Err(TransformError::ShapeError(_))),
                    "{err3:?}"
                );
                let err4 = processor
                    .preprocess_video_rgb(&[ok_frame, ok_frame, ok_frame, bad_frame], &clip);
                assert!(
                    matches!(err4, Err(TransformError::ShapeError(_))),
                    "{err4:?}"
                );

                let (after_out, after_count) = counted(|| {
                    processor
                        .preprocess_video_rgb(&[ok_frame, ok_frame], &clip)
                        .expect("2-frame clip after larger refusals")
                });
                let after_ptr = match &after_out.encoder_input {
                    EncoderInput::F32(arr) => arr.as_ptr() as usize,
                    _ => panic!("expected F32"),
                };
                let after_bytes = after_out
                    .encoder_input
                    .into_bytes_as(EncoderDtype::Float32)
                    .expect("return after");
                assert_eq!(
                    after_ptr, ok_ptr,
                    "larger refused clips evicted warm 2-frame buffer from F32_LOCAL"
                );
                assert_eq!(
                    after_count.large, ok_count.large,
                    "larger refusals changed large allocs: ok={ok_count:?} after={after_count:?}"
                );
                assert_eq!(
                    after_count.bytes, ok_count.bytes,
                    "larger refusals changed alloc bytes: ok={ok_count:?} after={after_count:?}"
                );
                assert_eq!(after_bytes, ok_bytes, "bytes must match baseline");
            })
            .join()
            .expect("eviction refusal thread");
    });
}

/// Five Gemma 4 images of distinct sizes (including shared-width and shared-height pairs)
/// never evict kept resize kernel sets from `KEPT_KERNELS`.
#[test]
fn gemma4_mixed_size_image_batch_evicts_no_kept_kernels() {
    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let rgb = |w: u32, h: u32| -> Vec<u8> {
        (0..(w as usize) * (h as usize) * 3)
            .map(|i| (i % 251) as u8)
            .collect()
    };
    let img =
        |w: u32, h: u32| DynamicImage::ImageRgb8(RgbImage::from_raw(w, h, rgb(w, h)).expect("rgb"));
    // Prime all four kept slots with unique sizes via two calls each, then read cache-hit calls.
    let kept_sizes = [
        (503_u32, 317_u32, 256_u32, 160_u32),
        (509, 311, 256, 160),
        (521, 307, 256, 160),
        (523, 293, 256, 160),
    ];
    let kept_imgs: Vec<DynamicImage> = kept_sizes.iter().map(|&(w, h, _, _)| img(w, h)).collect();
    let mut hit_calls = [0_usize; 4];
    for (idx, (&(w, h, ow, oh), src)) in kept_sizes.iter().zip(&kept_imgs).enumerate() {
        let first = counted(|| resize_bicubic_pil(src, ow, oh)).1.calls;
        drop(resize_bicubic_pil(src, ow, oh));
        let third = counted(|| resize_bicubic_pil(src, ow, oh)).1.calls;
        assert!(
            third < first,
            "slot {idx} ({w}x{h}) must be cached: {first} -> {third}"
        );
        hit_calls[idx] = third;
    }

    // Five distinct sizes (with a same-width pair and a same-height pair) must not evict slots.
    let processor = Gemma4Processor::new();
    let pictures = [
        img(601, 401),
        img(601, 409),
        img(617, 409),
        img(631, 431),
        img(641, 433),
    ];
    let refs: Vec<&DynamicImage> = pictures.iter().collect();
    drop(processor.preprocess(&refs).expect("mixed-size batch"));

    for (idx, (&(w, h, ow, oh), src)) in kept_sizes.iter().zip(&kept_imgs).enumerate() {
        let after = counted(|| resize_bicubic_pil(src, ow, oh)).1.calls;
        assert_eq!(
            after, hit_calls[idx],
            "kept slot {idx} ({w}x{h}) was evicted by mixed-size image batch: expected {} calls, got {after}",
            hit_calls[idx]
        );
    }
}

/// A Gemma 4 video clip whose frame 0 is valid and whose frame 1 lacks bytes evicts no kept
/// resize kernel set from `KEPT_KERNELS`.
#[test]
fn gemma4_good_then_bad_video_clip_evicts_no_kept_kernels() {
    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let rgb = |w: u32, h: u32| -> Vec<u8> {
        (0..(w as usize) * (h as usize) * 3)
            .map(|i| (i % 251) as u8)
            .collect()
    };
    let img =
        |w: u32, h: u32| DynamicImage::ImageRgb8(RgbImage::from_raw(w, h, rgb(w, h)).expect("rgb"));
    let kept_sizes = [
        (541_u32, 331_u32, 256_u32, 160_u32),
        (547, 337, 256, 160),
        (557, 347, 256, 160),
        (563, 349, 256, 160),
    ];
    let kept_imgs: Vec<DynamicImage> = kept_sizes.iter().map(|&(w, h, _, _)| img(w, h)).collect();
    let mut hit_calls = [0_usize; 4];
    for (idx, (&(w, h, ow, oh), src)) in kept_sizes.iter().zip(&kept_imgs).enumerate() {
        let first = counted(|| resize_bicubic_pil(src, ow, oh)).1.calls;
        drop(resize_bicubic_pil(src, ow, oh));
        let third = counted(|| resize_bicubic_pil(src, ow, oh)).1.calls;
        assert!(
            third < first,
            "slot {idx} ({w}x{h}) must be cached: {first} -> {third}"
        );
        hit_calls[idx] = third;
    }

    let processor =
        Gemma4Processor::from_config_for(&PreProcessorConfig::default(), Modality::Video)
            .expect("video processor");
    let clip = VideoClipOptions::sampled_at(2.0);
    for (label, w, h, bad_len) in [
        ("empty_f1", 653_u32, 439_u32, 0_usize),
        ("short_f1", 659, 443, 659 * 443 * 3 - 3),
    ] {
        let good = rgb(w, h);
        let bad = vec![11_u8; bad_len];
        let frames = [
            RgbFrameRef {
                width: w,
                height: h,
                data: &good,
            },
            RgbFrameRef {
                width: w,
                height: h,
                data: &bad,
            },
        ];
        let res = processor.preprocess_video_rgb(&frames, &clip);
        assert!(
            matches!(res, Err(TransformError::ShapeError(_))),
            "{label}: expected ShapeError, got {res:?}"
        );
        for (idx, (&(kw, kh, ow, oh), src)) in kept_sizes.iter().zip(&kept_imgs).enumerate() {
            let after = counted(|| resize_bicubic_pil(src, ow, oh)).1.calls;
            assert_eq!(
                after, hit_calls[idx],
                "{label}: kept slot {idx} ({kw}x{kh}) evicted by good-then-bad clip: expected {}, got {after}",
                hit_calls[idx]
            );
        }
    }
}

/// Wide (> 4 MiB) Gemma 4 kernels share across adjacent equal-size runs and drop before any
/// non-matching size so peak live bytes stay at the one-off peak on every target.
#[test]
fn gemma4_shared_wide_kernel_drops_before_unrelated_later_images() {
    use common::counting_alloc::HELD_BYTES;
    #[cfg(target_arch = "x86_64")]
    use common::counting_alloc::{record, recorded};

    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let config = PreProcessorConfig::from_json(r#"{"max_soft_tokens":70}"#).expect("config");
    let processor = Gemma4Processor::from_config_for(&config, Modality::Image).expect("processor");
    let wide = |w: u32| {
        let raw: Vec<u8> = (0..(w as usize) * 3).map(|i| (i % 251) as u8).collect();
        DynamicImage::ImageRgb8(RgbImage::from_raw(w, 1, raw).expect("rgb"))
    };
    // 300_000x1 -> 3360x48 exceeds KEPT_BYTES (4 MiB) even on portable width rows.
    let (a, b, c, d, e) = (
        wide(300_000),
        wide(299_999),
        wide(299_998),
        wide(299_997),
        wide(299_996),
    );
    // For N <= 4 frames, the batch tensor is <= 7.74 MB (< 8 MiB), while each wide kernel
    // allocates >= 1 buffer >= 8 MiB (the ~9.65 MB f64 weights, plus SIMD tables if active).
    let measure = |batch: &[&DynamicImage]| -> (Vec<u8>, usize, Count, usize) {
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    let [held, _] = HELD_BYTES.get();
                    HELD_BYTES.set([held, held]);
                    #[cfg(target_arch = "x86_64")]
                    let _rec = (batch.len() <= 4).then(record);
                    let (inputs, count) =
                        counted(|| processor.preprocess(batch).expect("wide batch"));
                    #[cfg(target_arch = "x86_64")]
                    let big = if batch.len() <= 4 {
                        let (sizes, seen) = recorded();
                        assert!(seen <= sizes.len(), "recorded {seen} > {}", sizes.len());
                        sizes.iter().filter(|&&n| n >= 8 << 20).count()
                    } else {
                        0
                    };
                    #[cfg(not(target_arch = "x86_64"))]
                    let big = 0;
                    let out = inputs
                        .encoder_input
                        .into_bytes_as(EncoderDtype::Float32)
                        .expect("f32 bytes");
                    let [_, peak] = HELD_BYTES.get();
                    (out, peak.saturating_sub(held), count, big)
                })
                .join()
                .expect("peak thread")
        })
    };
    let (single_a_bytes, _, _, single_big) = measure(&[&a]);
    let single_bytes = |img: &DynamicImage| {
        processor
            .preprocess(&[img])
            .expect("single wide")
            .encoder_input
            .into_bytes_as(EncoderDtype::Float32)
            .expect("f32")
    };
    let single_b_bytes = single_bytes(&b);
    let single_c_bytes = single_bytes(&c);
    let (aaa_bytes, aaa_peak, aaa_count, aaa_big) = measure(&[&a, &a, &a]);
    let (_, abc_peak, abc_count, abc_big) = measure(&[&a, &b, &c]);
    assert!(
        aaa_peak <= abc_peak + 256 * 1024,
        "[A, A, A] peak {aaa_peak} exceeded [A, B, C] peak {abc_peak} by > 256 KiB"
    );
    assert!(
        aaa_bytes == [single_a_bytes.as_slice(); 3].concat(),
        "[A, A, A] bytes must match single-image calls"
    );
    #[cfg(target_arch = "x86_64")]
    {
        assert!(single_big >= 1, "expected wide kernel alloc >= 8 MiB");
        assert_eq!(aaa_big, single_big, "[A, A, A] must build 1 kernel, not 3");
        assert_eq!(abc_big, 3 * single_big, "[A, B, C] must build 3 kernels");
        assert!(
            aaa_count.large < abc_count.large && aaa_count.bytes + 2 * (8 << 20) <= abc_count.bytes,
            "[A, A, A] ({aaa_count:?}) must share kernel vs [A, B, C] ({abc_count:?})"
        );
    }

    let (_, one_off_peak, one_off_count, one_off_big) = measure(&[&a, &b, &c, &d]);
    #[cfg(target_arch = "x86_64")]
    assert_eq!(
        one_off_big,
        4 * single_big,
        "[A, B, C, D] must build 4 kernels"
    );
    for (label, expected_builds, batch) in [
        ("[A, A, B, C]", 3_usize, [&a, &a, &b, &c]),
        ("[A, A, B, B]", 2, [&a, &a, &b, &b]),
        ("[A, B, A, C]", 4, [&a, &b, &a, &c]),
        ("[A, B, B, A]", 3, [&a, &b, &b, &a]),
    ] {
        let (bytes, peak, count, big) = measure(&batch);
        assert!(
            peak <= one_off_peak + 256 * 1024,
            "{label} peak {peak} exceeded one-off peak {one_off_peak} by > 256 KiB"
        );
        #[cfg(target_arch = "x86_64")]
        {
            assert_eq!(
                big,
                expected_builds * single_big,
                "{label} must build {expected_builds} kernels"
            );
            if expected_builds < 4 {
                assert!(
                    count.large < one_off_count.large
                        && count.bytes + (8 << 20) <= one_off_count.bytes,
                    "{label} ({count:?}) must share kernels vs one-off ({one_off_count:?})"
                );
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = (expected_builds, count, big);
        if label == "[A, A, B, C]" {
            let expected = [
                single_a_bytes.as_slice(),
                single_a_bytes.as_slice(),
                single_b_bytes.as_slice(),
                single_c_bytes.as_slice(),
            ]
            .concat();
            assert!(
                bytes == expected,
                "{label} bytes must match single-image calls"
            );
        } else if label == "[A, B, A, C]" {
            let expected = [
                single_a_bytes.as_slice(),
                single_b_bytes.as_slice(),
                single_a_bytes.as_slice(),
                single_c_bytes.as_slice(),
            ]
            .concat();
            assert!(
                bytes == expected,
                "{label} bytes must match single-image calls"
            );
        }
    }
    let (_, one_off_5, one_off_5_count, _) = measure(&[&a, &b, &c, &d, &e]);
    let (_, abcaa_peak, abcaa_count, _) = measure(&[&a, &b, &c, &a, &a]);
    assert!(
        abcaa_peak <= one_off_5 + 256 * 1024,
        "[A, B, C, A, A] peak {abcaa_peak} exceeded 5-image one-off peak {one_off_5} by > 256 KiB"
    );
    #[cfg(target_arch = "x86_64")]
    assert!(
        abcaa_count.large < one_off_5_count.large
            && abcaa_count.bytes + (8 << 20) <= one_off_5_count.bytes,
        "[A, B, C, A, A] ({abcaa_count:?}) must share trailing A vs one-off ({one_off_5_count:?})"
    );
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (
        single_big,
        aaa_count,
        aaa_big,
        abc_count,
        abc_big,
        one_off_count,
        one_off_big,
        one_off_5_count,
        abcaa_count,
    );
}

/// Retrying the same malformed `[good, short]` Gemma 4 clip resizes no frame and evicts no
/// kept kernel set from `KEPT_KERNELS` on any target.
#[test]
fn gemma4_retried_malformed_clip_evicts_no_kept_kernels() {
    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let rgb = |w: u32, h: u32| -> Vec<u8> {
        (0..(w as usize) * (h as usize) * 3)
            .map(|i| (i % 251) as u8)
            .collect()
    };
    let img =
        |w: u32, h: u32| DynamicImage::ImageRgb8(RgbImage::from_raw(w, h, rgb(w, h)).expect("rgb"));
    let kept_sizes = [(569_u32, 353_u32), (571, 359), (577, 367), (587, 373)];
    let kept_imgs: Vec<DynamicImage> = kept_sizes.iter().map(|&(w, h)| img(w, h)).collect();
    let mut hit_calls = [0_usize; 4];
    for (idx, (&(w, h), src)) in kept_sizes.iter().zip(&kept_imgs).enumerate() {
        let first = counted(|| resize_bicubic_pil(src, 256, 160)).1.calls;
        drop(resize_bicubic_pil(src, 256, 160));
        let third = counted(|| resize_bicubic_pil(src, 256, 160)).1.calls;
        assert!(third < first, "slot {idx} ({w}x{h}) must be cached");
        hit_calls[idx] = third;
    }

    let processor =
        Gemma4Processor::from_config_for(&PreProcessorConfig::default(), Modality::Video)
            .expect("video processor");
    let clip = VideoClipOptions::sampled_at(2.0);
    let batch_tensor_bytes = 2 * 630 * 768 * size_of::<f32>();
    let good = rgb(677, 461);
    let short = vec![11_u8; 677 * 461 * 3 - 3];
    let bad_clip = [
        RgbFrameRef {
            width: 677,
            height: 461,
            data: &good,
        },
        RgbFrameRef {
            width: 677,
            height: 461,
            data: &short,
        },
    ];
    for attempt in 1..=3 {
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        let (res, count) = counted(|| processor.preprocess_video_rgb(&bad_clip, &clip));
        assert!(
            matches!(res, Err(TransformError::ShapeError(_))),
            "attempt {attempt}: expected ShapeError, got {res:?}"
        );
        assert!(
            count.large <= 1 && count.bytes < batch_tensor_bytes + 2_048,
            "attempt {attempt}: malformed clip resized a frame or built kernels: {count:?}"
        );
        for (idx, (&(w, h), src)) in kept_sizes.iter().zip(&kept_imgs).enumerate() {
            let after = counted(|| resize_bicubic_pil(src, 256, 160)).1.calls;
            assert_eq!(
                after, hit_calls[idx],
                "attempt {attempt}: kept slot {idx} ({w}x{h}) evicted: expected {}, got {after}",
                hit_calls[idx]
            );
        }
    }
}

/// The Inkling processor's rescaled path walks the resized image where the resize left it:
/// it allocates what the resize and the plain preprocess of the resized image allocate,
/// less the one copy the plain path takes of an RGB8 image, three bytes a pixel.
#[test]
fn an_inkling_rescale_copies_no_resized_image() {
    use llm_multimodal::vision::processors::InklingImageProcessor;

    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let plain = InklingImageProcessor::new();
    let config = PreProcessorConfig::from_json(r#"{"rescale_image_frac": 2.0}"#).expect("config");
    let rescaled = InklingImageProcessor::from_preprocessor_config(&config).expect("processor");
    let small = DynamicImage::ImageRgb8(RgbImage::from_fn(320, 240, |x, y| {
        image::Rgb([(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8])
    }));
    let resized = resize_lanczos_pil(&small, 640, 480);
    // Warm: the first pass pays for whatever the thread keeps.
    drop(rescaled.preprocess(&[&small]).expect("warm"));
    drop(plain.preprocess(&[&resized]).expect("warm"));
    let whole = counted(|| rescaled.preprocess(&[&small]).expect("preprocess")).1;
    let resize = counted(|| resize_lanczos_pil(&small, 640, 480)).1;
    let walk = counted(|| plain.preprocess(&[&resized]).expect("preprocess")).1;
    assert_eq!(
        (
            resize.calls + walk.calls - whole.calls,
            resize.bytes + walk.bytes - whole.bytes
        ),
        (1, 3 * 640 * 480),
        "the rescaled preprocess allocates no copy of the resized image"
    );
}

/// A Pillow-style resize builds the taps of an axis at once, not an output row or column at a
/// time: it takes fewer allocations than its output has rows.
#[test]
fn a_pillow_resize_takes_fewer_allocations_than_its_output_has_rows() {
    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let image = DynamicImage::ImageRgb8(RgbImage::from_fn(1000, 600, |x, y| {
        image::Rgb([(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8])
    }));
    // The first call fills what the thread keeps; the second is counted.
    drop(resize_bicubic_pil(&image, 640, 480));
    let resize = counted(|| resize_bicubic_pil(&image, 640, 480)).1;
    assert!(
        resize.calls < 480,
        "a Pillow resize to 480 rows took {} allocations: its kernel allocates the taps an \
         output row or column at a time",
        resize.calls
    );
}

/// A processor that composites the alpha channel itself reads an RGBA8 image where it
/// stands: against the same pixels given as RGB8, its preprocess allocates the composited
/// bytes and nothing else, one call of three bytes a pixel.
#[test]
fn an_alpha_composite_allocates_its_output_alone() {
    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let processor = NemotronOmniProcessor::new();
    // Opaque everywhere, so the composite is the image's own RGB and the two inputs give
    // the processor the same pixels.
    let rgba = RgbaImage::from_fn(640, 480, |x, y| {
        Rgba([(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8, 255])
    });
    let rgb = DynamicImage::ImageRgb8(DynamicImage::ImageRgba8(rgba.clone()).to_rgb8());
    let rgba = DynamicImage::ImageRgba8(rgba);
    let mut counts = Vec::new();
    for image in [&rgb, &rgba] {
        // Warm: the first pass pays for the thread-local scratch and the pool's buffers.
        returned(processor.preprocess(&[image]).expect("warm"));
        let (inputs, count) = counted(|| processor.preprocess(&[image]).expect("preprocess"));
        returned(inputs);
        counts.push(count);
    }
    assert_eq!(
        (
            counts[1].calls - counts[0].calls,
            counts[1].bytes - counts[0].bytes
        ),
        (1, 3 * 640 * 480),
        "the composite of an RGBA8 image allocates its output alone"
    );
}

#[cfg(target_endian = "little")]
#[test]
fn one_llava_image_is_its_own_batch() {
    // Only this pin uses the processor: its import is gated with the pin.
    use llm_multimodal::vision::processors::LlavaProcessor;

    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let processor = LlavaProcessor::new();
    // The size the processor takes as it stands: no resize, one tensor of 1.3 MiB.
    let image = DynamicImage::ImageRgb8(RgbImage::from_fn(336, 336, |x, y| {
        image::Rgb([x as u8, y as u8, (x ^ y) as u8])
    }));
    // Warm: the first pass pays for the thread-local scratch.
    drop(processor.preprocess(&[&image]).expect("warm"));
    empty_the_float_shelf();
    let (inputs, count) = counted(|| processor.preprocess(&[&image]).expect("preprocess"));
    assert_eq!(inputs.encoder_input.shape(), [1, 3, 336, 336]);
    assert_eq!(
        count.large, 1,
        "one image is its batch: its tensor is the one large buffer, with no copy beside it"
    );
}

/// The tensor goes out as a sent request's does: its storage returns to the scratch pool
/// of the thread that preprocessed it.
fn sent(inputs: PreprocessedEncoderInputs) {
    drop(recycled_bytes(
        inputs
            .encoder_input
            .into_bytes_as(EncoderDtype::BFloat16)
            .expect("wire"),
    ));
}

fn floats(inputs: &PreprocessedEncoderInputs) -> &[f32] {
    match &inputs.encoder_input {
        EncoderInput::F32(array) => array.as_slice(),
        _ => None,
    }
    .expect("a float tensor in its own layout")
}

/// A call takes the storage of the tensor a sent request returned: against a call that
/// finds none it allocates one buffer less, the tensor's own, and it writes the same
/// values into the storage it took. Every road of a processor that appends its tensor,
/// and one view, a batch of several views written back to back and a batch whose wide
/// images add crops beside their views, and one image of each processor that reserves its
/// tensor whole before it writes it. The batch of views alone allocates less than two
/// tensors beside the storage it took, so no view is copied into it.
#[test]
fn a_call_takes_the_tensor_storage_a_sent_request_returned() {
    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    // Nothing on the float pool's shelf for a call to take: the call a host makes on a
    // period, twice in a row.
    let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
    let geometry = |vision: serde_json::Value| {
        NemotronGeometry::from_model_config(&serde_json::json!({
            "patch_size": 16, "downsample_ratio": 0.5, "force_image_size": 512,
            "use_thumbnail": true, "norm_mean": [0.5, 0.5, 0.5], "norm_std": [0.5, 0.5, 0.5],
            "vision_config": vision
        }))
        .expect("geometry")
    };
    let packed = NemotronOmniProcessor::new();
    let tiled = NemotronOmniProcessor::reference(geometry(serde_json::json!({"args": {}})));
    let dynamic = NemotronOmniProcessor::reference(geometry(serde_json::json!({
        "args": {"min_num_patches": 1024, "max_num_patches": 13312},
        "video_target_num_patches": 1024, "video_temporal_patch_size": 2,
        "video_maintain_aspect_ratio": true
    })));
    let step3 = Step3VLProcessor::new();
    let deepseek = DeepseekV41Processor::new();
    let gemma4 = Gemma4Processor::new();
    let inkling = InklingImageProcessor::new();
    let inkling2 = Inkling2ImageProcessor::new();
    let image = DynamicImage::ImageRgb8(RgbImage::from_fn(640, 480, |x, y| {
        image::Rgb([(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8])
    }));
    // Wide enough that each image adds crops beside its view.
    let wide = DynamicImage::ImageRgb8(RgbImage::from_fn(1000, 600, |x, y| {
        image::Rgb([(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8])
    }));
    let frames = [vec![10_u8; 64 * 64 * 3], vec![240_u8; 64 * 64 * 3]];
    let frames = frames.each_ref().map(|data| RgbFrameRef {
        width: 64,
        height: 64,
        data,
    });
    let clip = VideoClipOptions::sampled_at(30.0);
    let sampling = VideoSamplingInfo {
        source_fps: 30.0,
        frame_indices: vec![0, 15],
    };
    type Road<'a> = (&'a str, Box<dyn Fn() -> PreprocessedEncoderInputs + 'a>);
    let roads: [Road<'_>; 12] = [
        (
            "packed image",
            Box::new(|| packed.preprocess(&[&image]).expect("preprocess")),
        ),
        (
            "packed clip",
            Box::new(|| {
                packed
                    .preprocess_video_rgb(&frames, &clip)
                    .expect("preprocess")
            }),
        ),
        (
            "tiles",
            Box::new(|| tiled.preprocess(&[&image]).expect("preprocess")),
        ),
        (
            "patches",
            Box::new(|| dynamic.preprocess(&[&image]).expect("preprocess")),
        ),
        (
            "clip",
            Box::new(|| {
                dynamic
                    .preprocess_video_rgb_sampled(&frames, &clip, Some(&sampling))
                    .expect("preprocess")
            }),
        ),
        (
            "one view",
            Box::new(|| step3.preprocess(&[&image]).expect("preprocess")),
        ),
        (
            "two views in one batch",
            Box::new(|| step3.preprocess(&[&image, &image]).expect("preprocess")),
        ),
        (
            "two views and their crops in one batch",
            Box::new(|| step3.preprocess(&[&wide, &wide]).expect("preprocess")),
        ),
        (
            "deepseek_v41 image",
            Box::new(|| deepseek.preprocess(&[&image]).expect("preprocess")),
        ),
        (
            "gemma4 image",
            Box::new(|| gemma4.preprocess(&[&image]).expect("preprocess")),
        ),
        (
            "inkling image",
            Box::new(|| inkling.preprocess(&[&image]).expect("preprocess")),
        ),
        (
            "inkling2 image",
            Box::new(|| inkling2.preprocess(&[&image]).expect("preprocess")),
        ),
    ];
    let mut failures = Vec::new();
    println!("road | tensor bytes | calls, bytes with the storage | calls, bytes without it");
    for (road, run) in &roads {
        // The process keeps the resize kernels of the sizes it meets a second time: a
        // call ahead of the first keeps them, so both counted calls run over them.
        drop(run());
        let first = run();
        let values = floats(&first).to_vec();
        let tensor = size_of_val(values.as_slice());
        sent(first);
        let (second, with) = counted(run);
        let same = floats(&second) == values.as_slice();
        // `second` holds the storage until it drops: the third call finds none.
        let (third, without) = counted(run);
        drop((second, third));
        println!(
            "{road} | {tensor} | {}, {} | {}, {}",
            with.calls, with.bytes, without.calls, without.bytes
        );
        if !same {
            failures.push(format!("{road}: the values differ on the storage it took"));
        }
        if (without.calls, without.bytes) != (with.calls + 1, with.bytes + tensor) {
            failures.push(format!(
                "{road}: {} calls and {} bytes with the returned storage, {} and {} without: \
                 the difference is not the tensor's one buffer of {tensor} bytes",
                with.calls, with.bytes, without.calls, without.bytes
            ));
        }
        // Written once: a batch filled by a copy out of buffers of its own allocates its
        // tensor a second time beside the storage it took.
        if *road == "two views in one batch" && with.bytes >= 2 * tensor {
            failures.push(format!(
                "{road}: {} bytes with the returned storage, two tensors of {tensor} or more: \
                 a view is copied into the batch",
                with.bytes
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "a call does not take the storage a sent tensor returned:\n{}",
        failures.join("\n")
    );
}

/// A torch-style resize allocates the weights of an axis at once, not an output
/// row or column at a time: a step3 view, which that resize writes, takes fewer
/// allocations than the view has rows.
#[test]
fn a_torch_resized_view_takes_fewer_allocations_than_it_has_rows() {
    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let step3 = Step3VLProcessor::new();
    let image = DynamicImage::ImageRgb8(RgbImage::from_fn(640, 480, |x, y| {
        image::Rgb([(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8])
    }));
    // The first call fills what the thread keeps; the second is counted.
    drop(step3.preprocess(&[&image]).expect("preprocess"));
    let (view, count) = counted(|| step3.preprocess(&[&image]).expect("preprocess"));
    let EncoderInput::F32(array) = &view.encoder_input else {
        panic!("a float tensor");
    };
    let rows = array.shape()[array.ndim() - 2];
    assert!(
        count.calls < rows,
        "a step3 view of {rows} rows took {} allocations: the resize allocates its weights \
         an output row or column at a time",
        count.calls
    );
}

/// The Pillow-exact resize keeps the kernels of a size from the second time it meets it.
/// The first call of a size builds its kernels for itself alone and makes the calls `main`
/// makes for the resize (`FIRST_CALLS`, recorded on `main` per row path); the second builds
/// the same kernels and keeps them, one call more, the block they are shared through; from
/// the third on a call builds no kernel, fewer calls than the first. The counted calls
/// follow a warm call of the transposed size, so the output's room and the pool are warm
/// and the kernels are new to the process.
/// The calls of the first resize of a size, per row path, as `main` makes them; a path
/// this repository has no host to record on reads `None`.
const FIRST_CALLS: FirstCalls = FirstCalls {
    portable: Some(11),
    avx2: Some(15),
    avx512: None,
    other: None,
};

/// A count per row path that may be unrecorded: the x86-64 arms, and every other path.
struct FirstCalls {
    portable: Option<usize>,
    avx2: Option<usize>,
    avx512: Option<usize>,
    other: Option<usize>,
}

impl FirstCalls {
    fn here(&self) -> Option<usize> {
        match row_path() {
            "portable" => self.portable,
            "avx2" => self.avx2,
            "avx512" => self.avx512,
            _ => self.other,
        }
    }
}

#[test]
fn a_size_keeps_its_kernels_on_its_second_call_and_builds_none_from_its_third() {
    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let image = |width, height| {
        DynamicImage::ImageRgb8(RgbImage::from_fn(width, height, |x, y| {
            image::Rgb([(x % 251) as u8, (y % 241) as u8, ((x * y) % 239) as u8])
        }))
    };
    // Sizes no other test resizes.
    let (width, height, out_w, out_h) = (613, 419, 287, 203);
    drop(resize_bicubic_pil(&image(height, width), out_h, out_w));
    let source = image(width, height);
    let calls = [(); 4].map(|()| {
        counted(|| resize_bicubic_pil(&source, out_w, out_h))
            .1
            .calls
    });
    let [first, second, third, fourth] = calls;
    if let Some(on_main) = FIRST_CALLS.here() {
        assert_eq!(
            first, on_main,
            "calls {calls:?}: a size met once makes the calls it makes on main"
        );
    }
    assert_eq!(
        second,
        first + 1,
        "calls {calls:?}: keeping a set adds one call"
    );
    assert!(
        third < first,
        "calls {calls:?}: a kept set builds no kernel"
    );
    assert_eq!(fourth, third, "calls {calls:?}");
}

/// A batch whose crops outweigh its views, behind a sent batch whose returned storage holds
/// either buffer, gives that storage to its crops: against a call that finds none it
/// allocates one buffer less, the crops' own, so the buffer it allocates is the smaller.
#[test]
fn a_batch_gives_the_storage_a_sent_request_returned_to_its_larger_buffer() {
    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let step3 = Step3VLProcessor::new();
    let pixels = |width, height| {
        DynamicImage::ImageRgb8(RgbImage::from_fn(width, height, |x, y| {
            image::Rgb([(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8])
        }))
    };
    let small = pixels(640, 480);
    // The views of the small images sent first return storage that holds the crops of
    // the next image, four or eight crops of 504 x 504 beside its one view.
    for (sent_images, width, height, crops) in [(2, 1024, 768, 4), (4, 1920, 1080, 8)] {
        let next = pixels(width, height);
        // The process keeps the resize kernels of the sizes it meets a second time: two
        // calls ahead of the two counted ones keep them, so both counted calls run over
        // them.
        for _ in 0..2 {
            drop(step3.preprocess(&[&next]).expect("preprocess"));
        }
        // Nothing on the float pool's shelf ahead of the sent batch.
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        let crops_bytes = crops * 3 * 504 * 504 * size_of::<f32>();
        let batch = vec![&small; sent_images];
        sent(step3.preprocess(&batch).expect("preprocess"));
        let (with_storage, with) = counted(|| step3.preprocess(&[&next]).expect("preprocess"));
        // `with_storage` holds the storage until it drops: the next call finds none.
        let (without_storage, without) =
            counted(|| step3.preprocess(&[&next]).expect("preprocess"));
        let views_bytes = size_of_val(floats(&with_storage));
        drop((with_storage, without_storage));
        assert!(
            crops_bytes > views_bytes,
            "{width}x{height}: its crops outweigh its views"
        );
        assert_eq!(
            (without.calls, without.bytes),
            (with.calls + 1, with.bytes + crops_bytes),
            "{width}x{height} behind {sent_images} sent views: the call allocates its crops of \
             {crops_bytes} bytes beside the returned storage, not its views of {views_bytes}"
        );
    }
}

/// The Inkling2 processor reads an RGBA8 image where it stands: against the same pixels
/// given as RGB8, its preprocess allocates nothing more.
#[test]
fn an_inkling2_rgba_image_is_read_where_it_stands() {
    use llm_multimodal::vision::processors::Inkling2ImageProcessor;

    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let processor = Inkling2ImageProcessor::new();
    // Opaque everywhere, so the two inputs give the processor the same pixels.
    let rgba = RgbaImage::from_fn(640, 480, |x, y| {
        Rgba([(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8, 255])
    });
    let rgb = DynamicImage::ImageRgb8(DynamicImage::ImageRgba8(rgba.clone()).to_rgb8());
    let rgba = DynamicImage::ImageRgba8(rgba);
    let mut counts = Vec::new();
    for image in [&rgb, &rgba] {
        // Warm: the first pass pays for whatever the thread and the pool keep.
        returned(processor.preprocess(&[image]).expect("warm"));
        let (inputs, count) = counted(|| processor.preprocess(&[image]).expect("preprocess"));
        returned(inputs);
        counts.push(count);
    }
    assert_eq!(
        (counts[1].calls, counts[1].bytes),
        (counts[0].calls, counts[0].bytes),
        "an RGBA8 image is read where it stands"
    );
}

/// The Pillow-exact resizes of a decoded image read an RGB8 image where it stands: against
/// the same pixels given as RGBA8, a resize saves the copy to RGB8, one call of three bytes
/// a pixel.
#[test]
fn a_pillow_resize_copies_no_rgb8_image() {
    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let rgba = RgbaImage::from_fn(640, 480, |x, y| {
        Rgba([(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8, 255])
    });
    let rgb = DynamicImage::ImageRgb8(DynamicImage::ImageRgba8(rgba.clone()).to_rgb8());
    let rgba = DynamicImage::ImageRgba8(rgba);
    for resize in [resize_bicubic_pil, resize_lanczos_pil, resize_bilinear_pil] {
        let mut counts = Vec::new();
        for image in [&rgb, &rgba] {
            // Warm: the first pass pays for the thread-local scratch, the second keeps
            // the resize kernels.
            for _ in 0..2 {
                drop(resize(image, 320, 240));
            }
            counts.push(counted(|| resize(image, 320, 240)).1);
        }
        assert_eq!(
            (
                counts[1].calls - counts[0].calls,
                counts[1].bytes - counts[0].bytes
            ),
            (1, 3 * 640 * 480),
            "the resize of an RGB8 image allocates no copy of it"
        );
    }
}

/// A clip of RGB8 frames through the frame entry of the processor that resizes a clip
/// by its own rule: the frames are read where they stand, so the entry allocates no
/// large buffer the borrowed entry does not, and both entries write the same bytes. A
/// copy of every frame that comes back raises the large count by one per frame.
#[test]
fn a_resized_clip_reads_its_rgb8_frames_where_they_stand() {
    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let config = PreProcessorConfig::from_json(&format!(
        r#"{{"do_resize": true, "do_normalize": true, "{SGLANG_RESIZE_KEY}": true}}"#
    ))
    .expect("config");
    let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(&config).expect("processor");
    let clip = VideoClipOptions::sampled_at(2.0);
    let frames: Vec<DynamicImage> = (0..VIDEO_FRAMES).map(clip_frame).collect();
    let refs: Vec<RgbFrameRef<'_>> = frames
        .iter()
        .map(|frame| {
            let rgb = frame.as_rgb8().expect("an RGB8 frame");
            RgbFrameRef {
                width: rgb.width(),
                height: rgb.height(),
                data: rgb.as_raw(),
            }
        })
        .collect();
    let by_frames = || processor.preprocess_video(&frames, &clip).expect("frames");
    let by_refs = || processor.preprocess_video_rgb(&refs, &clip).expect("refs");
    // Warm: the first clip of each entry pays for the scratch and the pool's buffer.
    returned(by_frames());
    returned(by_refs());
    let (borrowed, borrowed_count) = counted(by_refs);
    returned(borrowed);
    let (owned, owned_count) = counted(by_frames);
    println!(
        "resized video {}x1920x1080 | frame entry | {} | {} | {} | borrowed entry | {} | {} | {}",
        frames.len(),
        owned_count.calls,
        owned_count.bytes,
        owned_count.large,
        borrowed_count.calls,
        borrowed_count.bytes,
        borrowed_count.large
    );
    let again = by_refs();
    assert!(
        owned.encoder_input == again.encoder_input,
        "both entries write the same bytes"
    );
    returned(owned);
    returned(again);
    assert_eq!(
        owned_count.large, borrowed_count.large,
        "the frame entry allocates a large buffer the borrowed entry does not: {owned_count:?} against {borrowed_count:?}"
    );
    // A grey clip is converted once, to the bytes of the image library's conversion.
    let grey: Vec<DynamicImage> = frames
        .iter()
        .map(|frame| DynamicImage::ImageLuma8(frame.to_luma8()))
        .collect();
    let spread: Vec<RgbImage> = grey.iter().map(DynamicImage::to_rgb8).collect();
    let spread_refs: Vec<RgbFrameRef<'_>> = spread
        .iter()
        .map(|rgb| RgbFrameRef {
            width: rgb.width(),
            height: rgb.height(),
            data: rgb.as_raw(),
        })
        .collect();
    let of_grey = processor
        .preprocess_video(&grey, &clip)
        .expect("grey frames");
    let of_spread = processor
        .preprocess_video_rgb(&spread_refs, &clip)
        .expect("spread refs");
    assert!(
        of_grey.encoder_input == of_spread.encoder_input,
        "a grey clip writes the bytes of its RGB8 conversion"
    );
    returned(of_grey);
    returned(of_spread);
}

/// The frame the gateway plans from a picture's bytes: its hash, its size and its
/// orientation tag from the header, the pixels still encoded.
fn planned(bytes: Bytes) -> Arc<ImageFrame> {
    MediaConnector::decode_image(
        bytes,
        ImageDetail::Auto,
        None,
        TransparencyPolicy::CompositeOverWhite,
        ImageSource::InlineBytes,
    )
    .expect("a frame")
}

/// Planning a JPEG picture (its hash, its size, its orientation tag) copies
/// nothing of the file's size: the header is read from the part before the
/// first scan. The `image` crate's JPEG decoder copies all it is handed before
/// it reads the header, which was one large buffer for every file of 256 KiB
/// or more, and the whole file's bytes for every smaller one.
#[test]
fn a_jpeg_s_header_read_copies_no_file() {
    let _window = window();
    // Every task on this thread: a window counts its own thread alone, so work handed to a
    // pool thread would go uncounted and the pin would read low.
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let file = Bytes::from(fixture("large.jpg"));
    assert!(file.len() >= LARGE, "a large buffer: {} bytes", file.len());
    // Warm: the first read pays for what the process keeps.
    drop(planned(file.clone()));
    let (frame, count) = counted(|| planned(file.clone()));
    assert_eq!(frame.raw_bytes().len(), file.len());
    assert_eq!(
        count.large, 0,
        "the header read of a JPEG allocates no large buffer: {count:?}"
    );
    assert!(
        count.bytes < file.len() / 8,
        "the header read of a JPEG allocates a fraction of the file: {count:?} for {} bytes",
        file.len()
    );
}

/// The allocation calls of one planned JPEG whose header the walk reads: the
/// same for every such file, where a built decoder adds its own.
const JPEG_PLAN_CALLS: usize = 3;

/// Planning a JPEG picture whose header keeps the rules of the `image` crate's
/// decoder builds no decoder: the walk of the header states the size and the
/// orientation tag, so the plan allocates for the frame alone, the same for a
/// header of any length. That decoder, built for the same two answers, copies
/// the header it is handed and allocates for the tables it parses.
#[test]
fn a_jpeg_s_header_read_builds_no_decoder() {
    let _window = window();
    // Every task on this thread: a window counts its own thread alone, so work handed to a
    // pool thread would go uncounted and the pin would read low.
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let calls = ["small.jpg", "odd_dims.jpg", "large.jpg"].map(|name| {
        let file = Bytes::from(fixture(name));
        // Warm: the first read pays for what the process keeps.
        drop(planned(file.clone()));
        let (frame, count) = counted(|| planned(file.clone()));
        assert_eq!(frame.raw_bytes().len(), file.len());
        count.calls
    });
    assert_eq!(
        calls, [JPEG_PLAN_CALLS; 3],
        "the plan of a JPEG allocates for its frame alone, whatever its header holds"
    );
}

/// A float tensor asked as `float32` is its own wire: the consuming write hands the
/// tensor's storage out and allocates nothing, where a copy takes a buffer of the wire's
/// size; the payload over it costs its owner record alone, and holds the bytes a write
/// copies out. Pinned on a little-endian target alone: elsewhere the write copies.
#[cfg(target_endian = "little")]
#[test]
fn a_float_tensor_s_float32_wire_is_the_tensor_s_own_storage() {
    let _window = window();
    // Every task on this thread: no pool thread allocates into a measured window.
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    // Five tiles of 336 by 336 in three channels: the float batch of a tiled processor.
    let tensor = ndarray::Array4::from_shape_fn((5, 3, 336, 336), |(n, c, y, x)| {
        (n * 7 + c * 5 + y * 3 + x) as f32 * 0.125 - 40.0
    });
    let storage = tensor.as_ptr().cast::<u8>();
    let input = EncoderInput::from(tensor);
    let written = input.write_as(EncoderDtype::Float32);
    let (wire, write) = counted(|| {
        input
            .into_wire_bytes_as(EncoderDtype::Float32)
            .expect("wire")
    });
    assert_eq!(
        (write.calls, write.large),
        (0, 0),
        "the float32 write of a float tensor allocates no wire"
    );
    assert_eq!(wire.as_ptr(), storage, "the wire is the tensor's storage");
    let (payload, send) = counted(|| wire.into_payload());
    assert_eq!(
        (send.calls, send.large),
        (1, 0),
        "the payload costs its owner record alone"
    );
    assert_eq!(payload.as_ptr(), storage);
    assert!(
        payload.as_ref() == written.as_slice(),
        "the payload differs from the written bytes"
    );
    buffer_pool::recycle(written);
    // This thread keeps no float buffer: the payload's drop lays the storage on the float
    // pool's shelf, which is emptied here so that a later pin finds nothing on it.
    drop(payload);
    empty_the_float_shelf();
}

/// Empties the float pool's shelf by the call a host makes on a period: the second call
/// in a row frees what the first set aside (the buffer pool's idle buffers with it).
#[cfg(target_endian = "little")]
fn empty_the_float_shelf() -> usize {
    buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet()
}

/// A tiled float batch that is preprocessed on one thread and sent from another comes
/// round: the sending thread keeps no float buffer, so its drop of the payload lays the
/// batch's storage on the float pool's shelf, and the next batch of the preprocessing
/// thread is written into that storage where it allocated its own. The call a host
/// makes on a period empties the shelf: two of them in a row free the shelved batch.
/// Pinned on a little-endian target alone: elsewhere the batch is copied into its wire.
#[cfg(target_endian = "little")]
#[test]
fn a_float_batch_sent_from_another_thread_is_the_storage_of_the_next() {
    // Only this pin uses the processor: its import is gated with the pin.
    use llm_multimodal::vision::processors::LlavaNextProcessor;

    let _window = window();
    // Every task on this thread: no pool thread allocates into a measured window.
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    empty_the_float_shelf();
    let processor = LlavaNextProcessor::default();
    // Five tiles of 336 by 336 in three channels: a float batch of 6.5 MiB.
    let image = DynamicImage::ImageRgb8(RgbImage::from_fn(1080, 1080, |x, y| {
        image::Rgb([x as u8, y as u8, (x ^ y) as u8])
    }));
    let batch = || {
        processor
            .preprocess(&[&image])
            .expect("preprocess")
            .encoder_input
    };
    // The batch leaves as its own wire and ends as a sent request's does: its payload is
    // dropped on a thread that never preprocesses. Returns where its storage stood.
    let sent = |input: EncoderInput| {
        let payload = input
            .into_wire_bytes_as(EncoderDtype::Float32)
            .expect("wire")
            .into_payload();
        let (storage, len) = (payload.as_ptr() as usize, payload.len());
        std::thread::spawn(move || drop(payload))
            .join()
            .expect("the sending thread");
        (storage, len)
    };
    // The warm pass ends by a plain drop, so the counted pass behind it finds no float
    // buffer kept anywhere and allocates its batch.
    drop(batch());
    let (first, alone) = counted(batch);
    let (storage, len) = sent(first);
    let (second, behind) = counted(batch);
    assert_eq!(
        behind.large,
        alone.large - 1,
        "the batch behind a sent one allocates no storage of its own"
    );
    // Nothing is idle behind two trims, so what the next two free is the shelf's alone.
    empty_the_float_shelf();
    assert_eq!(
        empty_the_float_shelf(),
        0,
        "nothing is idle while the batch is out"
    );
    assert_eq!(
        sent(second),
        (storage, len),
        "it is the sent batch's storage"
    );
    assert_eq!(
        empty_the_float_shelf(),
        len,
        "two trims in a row free the shelved batch"
    );
}

fn pixel_bytes(inputs: &PreprocessedEncoderInputs) -> &[u8] {
    match &inputs.encoder_input {
        EncoderInput::U8 { patches, .. } => patches.as_slice(),
        _ => None,
    }
    .expect("a byte tensor in its own layout")
}

/// A batch of same-size images that stays bytes takes the storage of the tensor a sent
/// request returned: against a call that finds none it allocates one buffer less, the
/// tensor's own at the capacity its pool keeps, and it writes every byte of the storage
/// it took, which held another image. Two images and three, and two whose batch is
/// shorter than the pool's smallest class, which that class serves and keeps.
#[test]
fn a_byte_batch_takes_the_tensor_storage_a_sent_request_returned() {
    use llm_multimodal::vision::processors::PixtralProcessor;

    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let processor = PixtralProcessor::new();
    let mut failures = Vec::new();
    println!(
        "size, images | tensor bytes | calls, bytes with the storage | calls, bytes without it"
    );
    for (width, height, images, short) in [
        (640_u32, 480_u32, 2_usize, false),
        (640, 480, 3, false),
        (128, 128, 2, true),
    ] {
        let image = DynamicImage::ImageRgb8(RgbImage::from_fn(width, height, |x, y| {
            image::Rgb([(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8])
        }));
        // The same size with another value at every byte.
        let other = DynamicImage::ImageRgb8(RgbImage::from_fn(width, height, |x, y| {
            image::Rgb([
                255 - (x % 256) as u8,
                255 - (y % 256) as u8,
                255 - ((x + y) % 256) as u8,
            ])
        }));
        let list = vec![&image; images];
        let others = vec![&other; images];
        let run = || processor.preprocess(&list).expect("preprocess");
        // Nothing idle in the byte pool for a call to take: the call a host makes on a
        // period, twice in a row.
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        // The bytes a call writes, out of storage of its own that is freed here.
        let values = pixel_bytes(&run()).to_vec();
        let tensor = values.len();
        // The storage the next call takes held the other image: a byte that call leaves
        // unwritten differs in every build profile.
        sent(processor.preprocess(&others).expect("preprocess"));
        let (second, with) = counted(run);
        let same = pixel_bytes(&second) == values.as_slice();
        // `second` holds the storage until it drops: the third call finds none.
        let (third, without) = counted(run);
        drop((second, third));
        println!(
            "{width}x{height}, {images} | {tensor} | {}, {} | {}, {}",
            with.calls, with.bytes, without.calls, without.bytes
        );
        if (tensor < buffer_pool::SMALLEST) != short {
            failures.push(format!(
                "{width}x{height}, {images}: a tensor of {tensor} bytes is on the other side of \
                 the pool's smallest class"
            ));
        }
        if !same {
            failures.push(format!(
                "{width}x{height}, {images}: the bytes differ on the storage it took"
            ));
        }
        // A batch shorter than the smallest class is kept at that class's capacity.
        let kept = buffer_pool::allocation_capacity(tensor.max(buffer_pool::SMALLEST));
        if (without.calls, without.bytes) != (with.calls + 1, with.bytes + kept) {
            failures.push(format!(
                "{width}x{height}, {images}: {} calls and {} bytes with the returned storage, \
                 {} and {} without: the difference is not the tensor's one buffer of {kept} bytes",
                with.calls, with.bytes, without.calls, without.bytes
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "a byte batch does not take the storage a sent tensor returned:\n{}",
        failures.join("\n")
    );
}

/// One image's byte tensor holds exactly its length, whatever the byte pool holds: a
/// cache that charges an entry its length can keep it. With storage of its class idle
/// in the pool and with none, the call allocates the same: the tensor itself, at its
/// length and not at a class of the pool.
#[test]
fn a_single_image_byte_tensor_holds_its_exact_length() {
    use llm_multimodal::vision::processors::PixtralProcessor;

    /// More than a call allocates beside its tensor, less than a class adds to a length.
    const BESIDE: usize = 4096;

    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let processor = PixtralProcessor::new();
    let mut failures = Vec::new();
    println!("size | tensor bytes | calls, bytes with idle storage | calls, bytes with none");
    for (width, height) in [(640_u32, 480_u32), (256, 256), (16, 16)] {
        let image = DynamicImage::ImageRgb8(RgbImage::from_fn(width, height, |x, y| {
            image::Rgb([(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8])
        }));
        let one = vec![&image; 1];
        let run = || processor.preprocess(&one).expect("preprocess");
        let tensor = pixel_bytes(&run()).len();
        // Storage of the class a pooled take of the tensor is served from, idle in the pool.
        let class = buffer_pool::allocation_capacity(tensor.max(buffer_pool::SMALLEST));
        buffer_pool::recycle(Vec::with_capacity(class));
        let (first, with) = counted(run);
        drop(first);
        // Nothing idle in the byte pool: the call a host makes on a period, twice in a row.
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        let (second, without) = counted(run);
        drop(second);
        println!(
            "{width}x{height} | {tensor} | {}, {} | {}, {}",
            with.calls, with.bytes, without.calls, without.bytes
        );
        if (with.calls, with.bytes) != (without.calls, without.bytes) {
            failures.push(format!(
                "{width}x{height}: {} calls and {} bytes with idle storage in the pool, {} and \
                 {} with none: the tensor's storage depends on the pool",
                with.calls, with.bytes, without.calls, without.bytes
            ));
        }
        if !(tensor..tensor + BESIDE).contains(&without.bytes) {
            failures.push(format!(
                "{width}x{height}: {} bytes for a tensor of {tensor}: not the tensor at its length",
                without.bytes
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "one image's byte tensor does not hold its exact length:\n{}",
        failures.join("\n")
    );
}

/// A clip resizes its frames into one buffer: behind a sent request a call of eight
/// frames allocates less than the floats of two frames, where a buffer a frame would
/// allocate eight.
#[test]
fn a_clip_resizes_its_frames_into_one_buffer() {
    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let dynamic = NemotronOmniProcessor::reference(
        NemotronGeometry::from_model_config(&serde_json::json!({
            "patch_size": 16, "downsample_ratio": 0.5, "force_image_size": 512,
            "use_thumbnail": true, "norm_mean": [0.5, 0.5, 0.5], "norm_std": [0.5, 0.5, 0.5],
            "vision_config": {
                "args": {"min_num_patches": 1024, "max_num_patches": 13312},
                "video_target_num_patches": 1024, "video_temporal_patch_size": 2,
                "video_maintain_aspect_ratio": true
            }
        }))
        .expect("geometry"),
    );
    let data: Vec<Vec<u8>> = (0..8_u8).map(|i| vec![i * 30; 64 * 64 * 3]).collect();
    let frames: Vec<_> = data
        .iter()
        .map(|data| RgbFrameRef {
            width: 64,
            height: 64,
            data,
        })
        .collect();
    let clip = VideoClipOptions::sampled_at(30.0);
    let sampling = VideoSamplingInfo {
        source_fps: 30.0,
        frame_indices: (0..frames.len()).map(|i| i * 15).collect(),
    };
    let run = || {
        dynamic
            .preprocess_video_rgb_sampled(&frames, &clip, Some(&sampling))
            .expect("clip")
    };
    let first = run();
    let frame_bytes = size_of_val(floats(&first)) / frames.len();
    sent(first);
    let (second, with) = counted(run);
    drop(second);
    assert!(
        with.bytes < 2 * frame_bytes,
        "a clip of {} frames allocated {} bytes beside the storage it took; a frame is {frame_bytes}",
        frames.len(),
        with.bytes
    );
}

struct NoTokenizer;

impl Tokenizer for NoTokenizer {
    fn token_to_id(&self, _token: &str) -> Option<u32> {
        None
    }

    fn id_to_token(&self, _id: u32) -> Option<String> {
        None
    }

    fn encode_text(&self, _text: &str) -> Option<Vec<u32>> {
        None
    }
}

/// An image whose planned whole target or thumbnail holds more patches than a
/// tile is refused before the patch reservation and the resize allocate
/// anything large: on the float path, and on the one-pass wire path in each
/// float dtype, which answers with the refusal before its pooled wire is
/// taken. Each call is counted with nothing idle in the pool, so a take ahead
/// of the refusal would be an allocation the count sees.
#[test]
fn an_lfm2_vl_target_past_a_tile_is_refused_before_it_is_resized() {
    let _window = window();
    let config = serde_json::json!({ "model_type": "lfm2_vl" });
    let metadata = ModelMetadata {
        model_id: "lfm2-vl",
        tokenizer: &NoTokenizer,
        config: &config,
    };
    let registry = ModelRegistry::new();
    let spec = registry.lookup(&metadata).expect("the lfm2_vl spec");
    let processor = spec
        .vision_processor(&config, &PreProcessorConfig::default(), Modality::Image)
        .expect("the lfm2_vl processor");
    let narrow = DynamicImage::ImageRgb8(RgbImage::new(1, 10_000));
    // Split in 1 x 10 tiles, with a thumbnail of 14,308 patches.
    let long = DynamicImage::ImageRgb8(RgbImage::new(2, 100_000));
    for image in [&narrow, &long] {
        // Nothing idle in the byte pool or on the float shelf: a buffer another
        // test left there would serve a take without an allocation to count.
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        let (result, count) = counted(|| processor.preprocess(&[image]).map(drop));
        assert!(result.is_err());
        assert_eq!(count.large, 0, "{count:?}");
        for dtype in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float16,
            EncoderDtype::Float32,
        ] {
            let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
            let (result, count) = counted(|| {
                processor
                    .preprocess_wire(&[image], dtype)
                    .map(|answer| answer.map(drop))
            });
            assert!(
                matches!(result, Some(Err(_))),
                "{dtype}: the wire path answers with the refusal"
            );
            assert_eq!(count.large, 0, "{dtype}: {count:?}");
        }
    }
}

/// A Nemotron-H Omni image takes its one-pass wire as the one large buffer, in `bfloat16`
/// and in `float32`, the dtypes it writes in one pass: no float tensor of the patches is
/// made beside it, for an image on its patch grid (640x480, read from its bytes) and for
/// one a row shorter, which the resize walk feeds to the wire a strip at a time (a
/// resize into a whole-image buffer would be a second large one). An image too thin for a patch
/// grid is refused on the float path and on the one-pass wire path before anything large
/// is allocated. Each call is counted with nothing idle in the pool, so the wire's take
/// is an allocation the count sees, as a take ahead of the refusal would be; each image is
/// measured on a thread of its own, unwarmed, so no float scratch a two-pass writer gave
/// back to its thread could serve the tensor it takes.
#[test]
fn a_nemotron_omni_image_takes_its_wire_alone_and_a_thin_one_nothing() {
    use common::counting_alloc::{record, recorded};

    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let processor = NemotronOmniProcessor::new();
    let rgb = |width: u32, height: u32| {
        DynamicImage::ImageRgb8(RgbImage::from_fn(width, height, |x, y| {
            image::Rgb([(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8])
        }))
    };
    // On its grid, and a row shorter: the plan takes both to 30x40 patches.
    let images = [rgb(640, 480), rgb(640, 479)];
    // Too thin for a grid: its rows round to more patches than an image may hold, its
    // columns then to none.
    let thin = DynamicImage::ImageRgb8(RgbImage::new(1, 300_000));
    let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
    let (result, count) = counted(|| processor.preprocess(&[&thin]).map(drop));
    assert!(result.is_err());
    assert_eq!(count.large, 0, "{count:?}");
    for dtype in [EncoderDtype::BFloat16, EncoderDtype::Float32] {
        for image in &images {
            // Nothing idle in the byte pool or on the float shelf: a buffer another test
            // or the image before left there would serve a take without an allocation
            // to count.
            let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
            // A thread of its own holds no float scratch, so a float tensor taken beside
            // the wire is an allocation the count sees, not storage an earlier call kept.
            let (inputs, count, sizes) = std::thread::scope(|scope| {
                scope
                    .spawn(|| {
                        let recording = record();
                        let (inputs, count) = counted(|| {
                            processor
                                .preprocess_wire(&[image], dtype)
                                .expect("the dtype is written in one pass")
                                .expect("preprocess")
                        });
                        drop(recording);
                        (inputs, count, recorded())
                    })
                    .join()
                    .expect("the measured thread")
            });
            assert!(
                matches!(&inputs.encoder_input, EncoderInput::Wire { dtype: own, .. } if *own == dtype),
                "{dtype}"
            );
            returned(inputs);
            assert_eq!(
                count.large,
                1,
                "{dtype}, {} rows: the wire is the one large buffer, with no float tensor or \
                 whole-image resize beside it: {count:?}, large requests {sizes:?}",
                image.height()
            );
        }
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        let (result, count) = counted(|| {
            processor
                .preprocess_wire(&[&thin], dtype)
                .map(|answer| answer.map(drop))
        });
        assert!(
            matches!(result, Some(Err(_))),
            "{dtype}: the wire path answers with the refusal"
        );
        assert_eq!(count.large, 0, "{dtype}: {count:?}");
    }
}

/// A Nemotron-H Omni image whose planned grid is its own size (640x480, 30x40 patches)
/// builds no resize weights: on the float path, on the one-pass wire in `bfloat16` and
/// `float32`, and as the frames of a clip (576x448, 28x36 patches), its call makes fewer
/// allocations than the same call on an image one row shorter, which the plan takes to the
/// same grid by a resize that keeps the width. A caller that resized the kept image would
/// make at least as many (the one-pass wire makes one more). The kept call also asks for
/// no more than the tensor or wire it hands back and `KEPT_SLACK` bytes: weights built
/// and dropped, a row window or a strip would each be more. Both calls make one large
/// buffer, so the resize walk still feeds the tensor or the wire a strip at a time.
/// Each call runs on a thread of its own with nothing idle in the pool, as the pins above.
#[test]
fn a_nemotron_omni_image_on_its_grid_builds_no_resize_weights() {
    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let processor = NemotronOmniProcessor::new();
    let rgb = |width: u32, height: u32| {
        RgbImage::from_fn(width, height, |x, y| {
            image::Rgb([(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8])
        })
    };
    // What a kept call may ask for beside what it hands back: its shapes and sizes, a
    // few hundred bytes; the weights of these resizes alone are several times this.
    const KEPT_SLACK: usize = 4 * 1024;
    // The bytes of the tensor or the wire a call hands back, as the allocator gave them.
    let held = |inputs: &PreprocessedEncoderInputs| match &inputs.encoder_input {
        EncoderInput::F32(patches) => size_of_val(
            patches
                .as_slice()
                .expect("the patches are one contiguous run"),
        ),
        EncoderInput::Wire { bytes, .. } => bytes.capacity(),
        _ => 0,
    };
    // A call's count and the bytes it handed back.
    let alone = |work: &(dyn Fn() -> usize + Sync)| {
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        std::thread::scope(|scope| {
            scope
                .spawn(|| counted(work))
                .join()
                .expect("the call's thread")
        })
    };
    let check = |what: &str, (handed, on_grid): (usize, Count), (_, resized): (usize, Count)| {
        assert!(
            on_grid.calls < resized.calls,
            "{what}: on its grid {on_grid:?}, one row shorter {resized:?}"
        );
        assert!(
            handed > 0 && on_grid.bytes <= handed + KEPT_SLACK,
            "{what}: on its grid {on_grid:?}, of which {handed} bytes are handed back"
        );
        assert_eq!(
            (on_grid.large, resized.large),
            (1, 1),
            "{what}: on its grid {on_grid:?}, one row shorter {resized:?}"
        );
    };
    let (kept, shorter) = (
        DynamicImage::ImageRgb8(rgb(640, 480)),
        DynamicImage::ImageRgb8(rgb(640, 479)),
    );
    assert_eq!(processor.calculate_num_tokens(640, 480).unwrap(), 300);
    assert_eq!(processor.calculate_num_tokens(640, 479).unwrap(), 300);
    for dtype in [
        None,
        Some(EncoderDtype::BFloat16),
        Some(EncoderDtype::Float32),
    ] {
        let call = |image: &DynamicImage| {
            let inputs = match dtype {
                None => processor.preprocess(&[image]),
                Some(dtype) => processor
                    .preprocess_wire(&[image], dtype)
                    .expect("the dtype is written in one pass"),
            }
            .expect("served");
            assert_eq!(inputs.encoder_input.shape(), [1200, 768], "{dtype:?}");
            let handed = held(&inputs);
            returned(inputs);
            handed
        };
        check(
            &format!("{dtype:?}"),
            alone(&|| call(&kept)),
            alone(&|| call(&shorter)),
        );
    }
    let frames = |height: u32| {
        let frame = rgb(576, height);
        vec![frame.clone(), frame]
    };
    let (kept, shorter) = (frames(448), frames(447));
    assert_eq!(processor.plan_video_size(576, 448), (448, 576));
    assert_eq!(processor.plan_video_size(576, 447), (448, 576));
    let clip = |frames: &[RgbImage]| {
        let refs: Vec<_> = frames
            .iter()
            .map(|frame| RgbFrameRef {
                width: frame.width(),
                height: frame.height(),
                data: frame.as_raw(),
            })
            .collect();
        let inputs = processor
            .preprocess_video_rgb(&refs, &VideoClipOptions::sampled_at(2.0))
            .expect("served");
        let handed = held(&inputs);
        returned(inputs);
        handed
    };
    check("clip", alone(&|| clip(&kept)), alone(&|| clip(&shorter)));
}

/// A Nemotron-H Omni image whose float tensor (the float path) or one-pass wire (in
/// `bfloat16` and `float32`) the allocator refuses is the request's `ReserveRefused`, as
/// the error it returns: a reserve taken by an infallible allocation would meet the refusal
/// in the allocation error handler, which aborts this test binary. The image is 640x480,
/// 1,200 patches. Each call runs on a thread of its own, with nothing idle in the pool, so
/// the reserve is an allocation and not a buffer an earlier call kept; the unrefused call
/// shows the refused size is the call's one request of it.
#[test]
fn a_refused_nemotron_omni_tensor_or_wire_is_reserve_refused() {
    use common::counting_alloc::{record, recorded, refuse};

    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let processor = NemotronOmniProcessor::new();
    let image = DynamicImage::ImageRgb8(RgbImage::from_fn(640, 480, |x, y| {
        image::Rgb([(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8])
    }));
    let call = |dtype: Option<EncoderDtype>| match dtype {
        None => processor.preprocess(&[&image]),
        Some(dtype) => processor
            .preprocess_wire(&[&image], dtype)
            .expect("the dtype is written in one pass"),
    };
    let alone = |work: &(dyn Fn() -> Result<usize, TransformError> + Sync)| {
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        std::thread::scope(|scope| scope.spawn(work).join().expect("the call's thread"))
    };
    let values = 1200 * 768;
    for (dtype, what, bytes) in [
        (
            None,
            "cannot reserve 1200 Nemotron-H Omni patches: ",
            values * 4,
        ),
        (
            Some(EncoderDtype::BFloat16),
            "cannot reserve the wire of 1200 Nemotron-H Omni patches: ",
            values * 2,
        ),
        (
            Some(EncoderDtype::Float32),
            "cannot reserve the wire of 1200 Nemotron-H Omni patches: ",
            values * 4,
        ),
    ] {
        let size = alone(&|| {
            let recording = record();
            let inputs = call(dtype).expect("served");
            drop(recording);
            let shape = inputs.encoder_input.shape().to_vec();
            returned(inputs);
            assert_eq!(shape, [1200, 768], "{dtype:?}");
            let (sizes, seen) = recorded();
            assert!(seen <= sizes.len(), "{dtype:?}: {seen} large requests");
            // The pool serves a wire from the class that holds its bytes.
            let reserve: Vec<_> = sizes
                .iter()
                .filter(|&&size| (bytes..2 * bytes).contains(&size))
                .collect();
            assert_eq!(reserve.len(), 1, "{dtype:?}: {sizes:?}");
            Ok(*reserve[0])
        })
        .unwrap();
        let answer = alone(&|| {
            let refusal = refuse(size);
            let answer = call(dtype).map(|inputs| inputs.encoder_input.shape()[0]);
            drop(refusal);
            answer
        });
        assert!(
            matches!(&answer, Err(TransformError::ReserveRefused(reason)) if reason.starts_with(what)),
            "{dtype:?}, {size} bytes refused: {answer:?}"
        );
    }
}

/// One image's planes are taken behind its resize, so the resize's own buffers (its
/// band rows among them) are gone by then: the thread holds at most two buffers of the
/// image's scale at once, the resized image and the planes.
#[test]
fn one_pixtral_image_takes_its_planes_behind_its_resize() {
    use common::counting_alloc::HELD;
    use llm_multimodal::vision::processors::PixtralProcessor;

    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let processor = PixtralProcessor::new();
    let image = clip_frame(0);
    let [held, _] = HELD.get();
    HELD.set([held, held]);
    let output = processor.preprocess(&[&image]).expect("one image");
    let [_, most] = HELD.get();
    drop(output);
    assert!(
        most - held <= 2,
        "buffers of the image's scale held at once: {}",
        most - held
    );
}

/// A glm53_flash plan past the image decoder's limit is refused before any buffer
/// of the image's scale is taken, by `preprocess` and by the one-pass wire in each
/// float dtype.
#[test]
fn a_glm53_flash_plan_past_the_decoder_limit_is_refused_before_a_buffer_is_taken() {
    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let config = serde_json::json!({ "model_type": "glm53_flash" });
    let metadata = ModelMetadata {
        model_id: "glm-5.3-flash",
        tokenizer: &NoTokenizer,
        config: &config,
    };
    let registry = ModelRegistry::new();
    let spec = registry.lookup(&metadata).expect("the glm53_flash spec");
    // A pixel floor this large plans an ordinary image far past the decoder's limit.
    let budget =
        PreProcessorConfig::from_json(r#"{"min_image_tokens":1000000,"max_image_tokens":2000000}"#)
            .unwrap();
    let processor = spec
        .vision_processor(&config, &budget, Modality::Image)
        .expect("the glm53_flash processor");
    let image = DynamicImage::ImageRgb8(RgbImage::new(640, 480));
    let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
    let (result, count) = counted(|| processor.preprocess(&[&image]).map(drop));
    assert!(result.is_err());
    assert_eq!(count.large, 0, "{count:?}");
    for dtype in [
        EncoderDtype::BFloat16,
        EncoderDtype::Float16,
        EncoderDtype::Float32,
    ] {
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        let (result, count) = counted(|| {
            processor
                .preprocess_wire(&[&image], dtype)
                .map(|answer| answer.map(drop))
        });
        assert!(
            matches!(result, Some(Err(_))),
            "{dtype}: the wire path answers with the refusal"
        );
        assert_eq!(count.large, 0, "{dtype}: {count:?}");
    }
}

/// With the glm53_flash band scratch refused (three planes of a 512 x 512 patch, a size
/// no other request of the call has), the one-pass wire answers `ReserveRefused` naming
/// the planes, in each float dtype; with the refusal lifted the same call gives the
/// two-pass bytes. The test owns the process's mode as `Inline`, under which the writer
/// takes one band on the calling thread, where the refusal applies, whatever the patch
/// count; the path of several bands reserves its scratch on that thread too, before
/// dispatch, through the same closure, and is not run here. A scratch taken by an
/// infallible allocation again would meet the refusal in the allocation error handler,
/// which aborts this test binary: that is how such a return shows.
#[test]
fn a_refused_glm53_flash_band_scratch_is_reserve_refused() {
    use common::counting_alloc::{record, recorded, refuse};

    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let config = serde_json::json!({ "model_type": "glm53_flash" });
    let metadata = ModelMetadata {
        model_id: "glm-5.3-flash",
        tokenizer: &NoTokenizer,
        config: &config,
    };
    let registry = ModelRegistry::new();
    let spec = registry.lookup(&metadata).expect("the glm53_flash spec");
    let large_patch = PreProcessorConfig::from_json(
        r#"{"do_resize":false,"patch_size":512,"merge_size":1,"temporal_patch_size":1,
        "patch_expand_factor":1,"min_pixels":1,"max_pixels":4194304}"#,
    )
    .unwrap();
    let processor = spec
        .vision_processor(&config, &large_patch, Modality::Image)
        .expect("the glm53_flash processor");
    let image = DynamicImage::ImageRgb8(RgbImage::from_fn(1024, 1024, |x, y| {
        image::Rgb([x as u8, y as u8, (x ^ y) as u8])
    }));
    let scratch = 3 * 512 * 512;
    let two_pass = processor.preprocess(&[&image]).unwrap().encoder_input;
    for dtype in [
        EncoderDtype::BFloat16,
        EncoderDtype::Float16,
        EncoderDtype::Float32,
    ] {
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        let recording = record();
        drop(processor.preprocess_wire(&[&image], dtype));
        drop(recording);
        let (sizes, seen) = recorded();
        assert!(seen <= sizes.len(), "{dtype}: {seen} large requests");
        assert_eq!(
            sizes.iter().filter(|&&size| size == scratch).count(),
            1,
            "{dtype}: the scratch is the call's one request of its size: {sizes:?}"
        );
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        let refusal = refuse(scratch);
        let answer = processor.preprocess_wire(&[&image], dtype);
        drop(refusal);
        assert!(
            matches!(
                &answer,
                Some(Err(TransformError::ReserveRefused(reason))) if reason.contains("planes")
            ),
            "{dtype}: {:?}",
            answer.map(|answer| answer.map(drop))
        );
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        let wire = processor
            .preprocess_wire(&[&image], dtype)
            .expect("a float dtype is written in one pass")
            .unwrap()
            .encoder_input
            .into_bytes_as(dtype)
            .unwrap();
        assert!(
            wire == two_pass.clone().into_bytes_as(dtype).unwrap(),
            "{dtype}"
        );
    }
}

/// LLaVA-NeXT's one-pass wire of a 1080 x 720 image (five samples of 336 by 336) takes
/// the same large buffers in each float dtype, counted with nothing idle in the pool
/// ahead of each call, each call on a thread of its own so that no scratch an earlier
/// call left on the thread serves it. A buffer added to the write, such as a sample's
/// planes split out before they are converted, raises the count and fails here.
#[test]
fn a_llava_next_one_pass_wire_takes_the_same_large_buffers_in_each_dtype() {
    // Only this pin uses the processor: its import is kept inside it.
    use llm_multimodal::vision::processors::LlavaNextProcessor;

    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let processor = LlavaNextProcessor::default();
    let image = DynamicImage::ImageRgb8(RgbImage::from_fn(1080, 720, |x, y| {
        image::Rgb([x as u8, y as u8, (x ^ y) as u8])
    }));
    for dtype in [
        EncoderDtype::BFloat16,
        EncoderDtype::Float16,
        EncoderDtype::Float32,
    ] {
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        let (shape, count) = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    let (inputs, count) = counted(|| {
                        processor
                            .preprocess_wire(&[&image], dtype)
                            .expect("a float dtype is written in one pass")
                            .expect("the wire")
                    });
                    (inputs.encoder_input.shape().to_vec(), count)
                })
                .join()
                .expect("the call's thread")
        });
        assert_eq!(shape, [1, 5, 3, 336, 336], "{dtype}");
        assert_eq!(
            count.large,
            LLAVA_NEXT_WIRE_LARGE.here(),
            "{dtype}: {count:?}"
        );
    }
}

/// The large buffers of [`a_llava_next_one_pass_wire_takes_the_same_large_buffers_in_each_dtype`]:
/// the torch rows off x86-64 take one buffer fewer than the banded passes there.
const LLAVA_NEXT_WIRE_LARGE: Large = Large {
    x86_64: 11,
    other: 10,
};

/// LLaVA-NeXT's one-pass wire is reserved after the first patch is prepared, on the
/// `bfloat16` road (the patch formula on x86-64 with AVX2) as on the `float32` one (the
/// table walk), so that a wire the allocator cannot give is a `ReserveRefused` and not an
/// aborting allocation of the patch behind it. Samples of 1024 squared resized to 336 and
/// filled back to 1024 make each patch's buffers large; the two roads' large requests,
/// counted on a thread of their own with nothing idle in the pool, come in the same order
/// and differ only in the wire's own size.
#[test]
fn a_llava_next_wire_is_reserved_after_its_first_patch_on_each_road() {
    use common::counting_alloc::{record, recorded};

    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let config = PreProcessorConfig::from_json(
        r#"{"crop_size": {"height": 1024, "width": 1024}, "do_center_crop": true,
            "do_convert_rgb": true, "do_normalize": true, "do_rescale": true,
            "do_resize": true,
            "image_mean": [0.48145466, 0.4578275, 0.40821073],
            "image_std": [0.26862954, 0.26130258, 0.27577711],
            "resample": 3, "rescale_factor": 0.00392156862745098,
            "size": {"shortest_edge": 336}}"#,
    )
    .expect("config");
    let model = serde_json::json!({ "model_type": "llava_next" });
    let metadata = ModelMetadata {
        model_id: "llava-next",
        tokenizer: &NoTokenizer,
        config: &model,
    };
    let registry = ModelRegistry::new();
    let spec = registry.lookup(&metadata).expect("the llava_next spec");
    let processor = spec
        .vision_processor(&model, &config, Modality::Image)
        .expect("the llava_next processor");
    let image = DynamicImage::ImageRgb8(RgbImage::from_fn(1080, 720, |x, y| {
        image::Rgb([x as u8, y as u8, (x ^ y) as u8])
    }));
    let requests = |dtype: EncoderDtype| {
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    let recording = record();
                    let inputs = processor
                        .preprocess_wire(&[&image], dtype)
                        .expect("a float dtype is written in one pass")
                        .expect("the wire");
                    drop(recording);
                    let wire = match &inputs.encoder_input {
                        EncoderInput::Wire { bytes, .. } => bytes.capacity(),
                        _ => panic!("{dtype}: no wire"),
                    };
                    returned(inputs);
                    let (sizes, seen) = recorded();
                    assert!(seen <= sizes.len(), "{dtype}: {seen} large requests");
                    (sizes, wire)
                })
                .join()
                .expect("the call's thread")
        })
    };
    let (formula, formula_wire) = requests(EncoderDtype::BFloat16);
    let (table, table_wire) = requests(EncoderDtype::Float32);
    assert_eq!(formula.len(), table.len(), "{formula:?} against {table:?}");
    let differing: Vec<usize> = (0..formula.len())
        .filter(|&index| formula[index] != table[index])
        .collect();
    assert_eq!(differing.len(), 1, "{formula:?} against {table:?}");
    let at = differing[0];
    assert_eq!(
        (formula[at], table[at]),
        (formula_wire, table_wire),
        "the requests differ in the wire alone"
    );
    assert!(
        formula[..at].contains(&(3 * 1024 * 1024)),
        "a patch's canvas is taken before the wire: {formula:?}"
    );
}

/// LLaVA 1.5's one-pass wire of a 640 x 480 image (cropped on the bicubic fast path to
/// 336 x 336) takes the same large buffers in each float dtype, with no intermediate
/// 1.3 MiB (`3 * 336 * 336 * 4`) float tensor among them, counted on a thread of its own
/// with nothing idle in the pool.
#[test]
fn a_llava_one_pass_wire_takes_the_same_large_buffers_in_each_dtype() {
    use common::counting_alloc::{record, recorded};
    use llm_multimodal::vision::processors::LlavaProcessor;

    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let processor = LlavaProcessor::new();
    let image = DynamicImage::ImageRgb8(RgbImage::from_fn(640, 480, |x, y| {
        image::Rgb([x as u8, y as u8, (x ^ y) as u8])
    }));
    let float_tensor_bytes = 3 * 336 * 336 * size_of::<f32>();
    for dtype in [
        EncoderDtype::BFloat16,
        EncoderDtype::Float16,
        EncoderDtype::Float32,
    ] {
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        let (shape, count, sizes) = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    let recording = record();
                    let (inputs, count) = counted(|| {
                        processor
                            .preprocess_wire(&[&image], dtype)
                            .expect("a float dtype is written in one pass")
                            .expect("the wire")
                    });
                    drop(recording);
                    let shape = inputs.encoder_input.shape().to_vec();
                    returned(inputs);
                    let (sizes, seen) = recorded();
                    assert!(seen <= sizes.len(), "{dtype}: {seen} large requests");
                    (shape, count, sizes)
                })
                .join()
                .expect("the call's thread")
        });
        assert_eq!(shape, [1, 3, 336, 336], "{dtype}");
        assert!(
            !sizes.contains(&float_tensor_bytes),
            "{dtype}: intermediate 1.3 MiB float tensor allocated: {sizes:?}"
        );
        assert_eq!(
            count.large,
            LLAVA_WIRE_LARGE.here(),
            "{dtype}: {count:?}, large requests {sizes:?}"
        );
    }
}

/// The large buffers of [`a_llava_one_pass_wire_takes_the_same_large_buffers_in_each_dtype`]:
/// the bicubic crop fast path on x86-64 takes one buffer fewer than the portable resize-then-crop
/// path off x86-64.
const LLAVA_WIRE_LARGE: Large = Large {
    x86_64: 3,
    other: 4,
};

/// LLaVA 1.5's one-pass wire is reserved after the first image is prepared, on both the
/// `bfloat16` formula road and the `float32` table road, so that a wire the allocator
/// cannot give is a `ReserveRefused` rather than an abort inside the resize buffers.
#[test]
fn a_llava_wire_is_reserved_after_its_first_image_on_each_road() {
    use common::counting_alloc::{record, recorded};
    use llm_multimodal::vision::processors::LlavaProcessor;

    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let processor = LlavaProcessor::new();
    let image = DynamicImage::ImageRgb8(RgbImage::from_fn(640, 480, |x, y| {
        image::Rgb([x as u8, y as u8, (x ^ y) as u8])
    }));
    let requests = |dtype: EncoderDtype| {
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    let recording = record();
                    let inputs = processor
                        .preprocess_wire(&[&image], dtype)
                        .expect("a float dtype is written in one pass")
                        .expect("the wire");
                    drop(recording);
                    let wire = match &inputs.encoder_input {
                        EncoderInput::Wire { bytes, .. } => bytes.capacity(),
                        _ => panic!("{dtype}: no wire"),
                    };
                    returned(inputs);
                    let (sizes, seen) = recorded();
                    assert!(seen <= sizes.len(), "{dtype}: {seen} large requests");
                    (sizes, wire)
                })
                .join()
                .expect("the call's thread")
        })
    };
    let (formula, formula_wire) = requests(EncoderDtype::BFloat16);
    let (table, table_wire) = requests(EncoderDtype::Float32);
    assert_eq!(formula.len(), table.len(), "{formula:?} against {table:?}");
    let differing: Vec<usize> = (0..formula.len())
        .filter(|&index| formula[index] != table[index])
        .collect();
    assert_eq!(differing.len(), 1, "{formula:?} against {table:?}");
    let at = differing[0];
    assert_eq!(
        (formula[at], table[at]),
        (formula_wire, table_wire),
        "the requests differ in the wire alone"
    );
    assert!(
        formula[..at].contains(&(3 * 336 * 336)),
        "the first image's cropped RGB buffer is taken before the wire: {formula:?}"
    );
}

/// Mismatched LLaVA 1.5 batches refused before wire reservation take neither the wire
/// buffer nor any padded trailing image buffer on a cold pool. Passthrough
/// `[2048 x 2048, 336 x 336]` returns `InvalidShape` with zero large allocations in every
/// float dtype (no 64 MiB or 128 MiB wire, whereas `preprocess` allocates 48 MiB and
/// 1.3 MiB tensors). Pad with resize off `[336 x 336, 1 x 6688]` returns `InvalidShape`
/// and `[336 x 336, 1 x 6700]` returns the decoder-limit `ShapeError`, each with zero
/// large allocations and total allocated bytes below the strip's own bytes (no 128 MiB
/// padded square and no 2 MiB or 4 MiB wire).
#[test]
fn a_mismatched_llava_wire_batch_takes_no_wire_buffer() {
    use common::counting_alloc::{record, recorded};
    use llm_multimodal::vision::processors::LlavaProcessor;

    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let config = PreProcessorConfig {
        do_resize: Some(false),
        do_center_crop: Some(false),
        ..Default::default()
    };
    let processor = LlavaProcessor::new().with_preprocessor_config(&config);
    let huge = DynamicImage::ImageRgb8(RgbImage::new(2048, 2048));
    let small = DynamicImage::ImageRgb8(RgbImage::new(336, 336));

    let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
    let (float_err, float_sizes) = std::thread::scope(|scope| {
        scope
            .spawn(|| {
                let recording = record();
                let err = processor
                    .preprocess(&[&huge, &small])
                    .expect_err("mismatched batch is refused");
                drop(recording);
                let (sizes, seen) = recorded();
                assert!(seen <= sizes.len(), "float path: {seen} large requests");
                (err, sizes)
            })
            .join()
            .expect("the float call's thread")
    });
    assert!(
        matches!(float_err, TransformError::InvalidShape { .. }),
        "float path: {float_err:?}"
    );
    assert!(
        float_sizes.contains(&(3 * 2048 * 2048 * size_of::<f32>()))
            && float_sizes.contains(&(3 * 336 * 336 * size_of::<f32>())),
        "float path allocates both tensors before stacking: {float_sizes:?}"
    );

    let pad_no_resize = LlavaProcessor::new_with_pad().with_preprocessor_config(&config);
    // Straddle the 512 MiB limit (6688 under, 6700 over) without building a
    // 640 MiB float tensor for the expected error; keep float-path parity on a
    // smaller 1x1000 strip.
    let strip_under = DynamicImage::ImageRgb8(RgbImage::new(1, 6688));
    let strip_small = DynamicImage::ImageRgb8(RgbImage::new(1, 1000));
    let strip_over = DynamicImage::ImageRgb8(RgbImage::new(1, 6700));
    let pad_under_err = TransformError::InvalidShape {
        expected: "[3, 336, 336]".to_string(),
        actual: vec![3, 6688, 6688],
    };
    let pad_small_err = pad_no_resize
        .preprocess(&[&small, &strip_small])
        .expect_err("pad mismatched 1x1000 strip returns InvalidShape");
    let pad_over_err = pad_no_resize
        .preprocess(&[&small, &strip_over])
        .expect_err("pad over-limit strip returns ShapeError");
    assert!(matches!(pad_small_err, TransformError::InvalidShape { .. }));
    assert!(matches!(pad_over_err, TransformError::ShapeError(_)));

    let cases = [
        (
            "passthrough [2048x2048, 336x336]",
            &processor,
            [&huge, &small],
            &float_err,
            None,
        ),
        (
            "pad no-resize [336x336, 1x6688]",
            &pad_no_resize,
            [&small, &strip_under],
            &pad_under_err,
            Some(strip_under.as_bytes().len()),
        ),
        (
            "pad no-resize [336x336, 1x1000]",
            &pad_no_resize,
            [&small, &strip_small],
            &pad_small_err,
            Some(strip_small.as_bytes().len()),
        ),
        (
            "pad no-resize [336x336, 1x6700]",
            &pad_no_resize,
            [&small, &strip_over],
            &pad_over_err,
            Some(strip_over.as_bytes().len()),
        ),
    ];

    for (label, proc, batch, expected, max_total_bytes) in cases {
        for dtype in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float16,
            EncoderDtype::Float32,
        ] {
            let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
            let (wire_err, count, sizes) = std::thread::scope(|scope| {
                scope
                    .spawn(|| {
                        let recording = record();
                        let (result, count) = counted(|| {
                            proc.preprocess_wire(&batch, dtype)
                                .expect("a float dtype is written in one pass")
                                .expect_err("mismatched or over-limit batch is refused")
                        });
                        drop(recording);
                        let (sizes, seen) = recorded();
                        assert!(
                            seen <= sizes.len(),
                            "{label} ({dtype}): {seen} large requests"
                        );
                        (result, count, sizes)
                    })
                    .join()
                    .expect("the wire call's thread")
            });
            assert_eq!(
                std::mem::discriminant(&wire_err),
                std::mem::discriminant(expected),
                "{label} ({dtype}): error variant {wire_err:?} vs {expected:?}"
            );
            assert_eq!(
                wire_err.to_string(),
                expected.to_string(),
                "{label} ({dtype})"
            );
            assert_eq!(
                count.large, 0,
                "{label} ({dtype}): refused batch must take no large buffer: {count:?}, large {sizes:?}"
            );
            assert!(
                sizes.is_empty(),
                "{label} ({dtype}): unexpected large requests: {sizes:?}"
            );
            if let Some(limit) = max_total_bytes {
                assert!(
                    count.bytes < limit,
                    "{label} ({dtype}): total allocated bytes {} must stay below strip bytes {limit}",
                    count.bytes
                );
            }
        }
    }
}

/// When a trailing LLaVA 1.5 image has the same emitted size as the first image but fails
/// the decoder limit inside the write loop, the reserved wire buffer is freed rather than
/// leaked or returned to the pool: on a cold pool, `HELD_BYTES` rises by at least the wire
/// buffer during the call and returns to its baseline afterward on every road the wire
/// takes: the patch formula (square `bfloat16`), the plane formula or the table
/// (rectangular `bfloat16`), the packed table (`float16`) and the direct road (`float32`).
#[test]
fn a_trailing_llava_refusal_frees_its_reserved_wire() {
    use std::collections::HashMap;

    use common::counting_alloc::HELD_BYTES;
    use llm_multimodal::vision::processors::LlavaProcessor;

    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let square = LlavaProcessor::new();
    let rect_cfg = PreProcessorConfig {
        crop_size: Some(HashMap::from([
            ("height".to_string(), 320),
            ("width".to_string(), 336),
        ])),
        ..Default::default()
    };
    let rect = LlavaProcessor::new().with_preprocessor_config(&rect_cfg);
    let first = DynamicImage::ImageRgb8(RgbImage::new(336, 336));
    let thin = DynamicImage::ImageRgb8(RgbImage::new(1, 1_586));

    let roads = [
        (
            "default square (formula bf16, table f16, direct f32)",
            &square,
            336usize * 336,
        ),
        (
            "rectangular crop (plane-formula/table bf16, table f16, direct f32)",
            &rect,
            320usize * 336,
        ),
    ];

    for (road, proc, pixels) in roads {
        let expected = proc
            .preprocess(&[&first, &thin])
            .expect_err("float path refuses 1x1586 resize");
        for dtype in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float16,
            EncoderDtype::Float32,
        ] {
            let wire_bytes = 2 * 3 * pixels * dtype.element_size();
            let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
            let (wire_err, baseline, after, peak) = std::thread::scope(|scope| {
                scope
                    .spawn(|| {
                        let [baseline, _] = HELD_BYTES.get();
                        HELD_BYTES.set([baseline, baseline]);
                        let err = proc
                            .preprocess_wire(&[&first, &thin], dtype)
                            .expect("a float dtype is written in one pass")
                            .expect_err("trailing 1x1586 image is refused");
                        let [after, peak] = HELD_BYTES.get();
                        (err, baseline, after, peak)
                    })
                    .join()
                    .expect("the wire call's thread")
            });
            assert_eq!(
                std::mem::discriminant(&wire_err),
                std::mem::discriminant(&expected),
                "{road} ({dtype}): error variant {wire_err:?} vs {expected:?}"
            );
            assert_eq!(
                wire_err.to_string(),
                expected.to_string(),
                "{road} ({dtype})"
            );
            assert!(
                peak - baseline >= wire_bytes,
                "{road} ({dtype}): expected wire allocation >= {wire_bytes}, peak delta was {}",
                peak - baseline
            );
            assert_eq!(
                after, baseline,
                "{road} ({dtype}): reserved wire must be freed on trailing refusal (leaked {} bytes)",
                after.saturating_sub(baseline)
            );
            // `after == baseline` above also rules out a recycled wire: a
            // pooled buffer is never deallocated, so it stays in `HELD_BYTES`.
        }
    }
}

/// Small and non-formula LLaVA 1.5 passthrough batches (`8 x 8`, `17 x 17`, and `18 x 18` RGB in
/// every float dtype, where `18 x 18 = 324` px exceeds `DIRECT_F16_MAX_PIXELS` so `float16`
/// exercises `fill_u16_table` + `write_u16_planes`) allocate no per-batch 1,536-byte or
/// 3,072-byte heap wire table: total allocated bytes on a cold pool stay strictly below
/// `wire_bytes + 1_536`.
#[test]
fn small_llava_wires_allocate_no_heap_table() {
    use llm_multimodal::vision::processors::LlavaProcessor;

    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let config = PreProcessorConfig {
        do_resize: Some(false),
        do_center_crop: Some(false),
        ..Default::default()
    };
    let processor = LlavaProcessor::new().with_preprocessor_config(&config);

    for side in [8u32, 17, 18] {
        let image = DynamicImage::ImageRgb8(RgbImage::new(side, side));
        for dtype in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float16,
            EncoderDtype::Float32,
        ] {
            let wire_bytes = 3 * side as usize * side as usize * dtype.element_size();
            let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
            let (inputs, count) = std::thread::scope(|scope| {
                scope
                    .spawn(|| {
                        counted(|| {
                            processor
                                .preprocess_wire(&[&image], dtype)
                                .expect("a float dtype is written in one pass")
                                .expect("passthrough RGB image succeeds")
                        })
                    })
                    .join()
                    .expect("the wire call's thread")
            });
            let cap = match &inputs.encoder_input {
                EncoderInput::Wire { bytes, .. } => bytes.capacity(),
                _ => panic!("{side}x{side} ({dtype}): no wire"),
            };
            returned(inputs);
            assert!(
                count.bytes < wire_bytes + 1_536,
                "{side}x{side} ({dtype}): allocated {} bytes (wire {wire_bytes}, cap {cap}), \
                 exceeds wire_bytes + 1_536 (would indicate a heap wire table)",
                count.bytes
            );
        }
    }
}

/// Llama 4's gathered `bfloat16` wire on x86-64 AVX2 writes a 336x336 RGB
/// passthrough tile directly into the output wire buffer without taking a
/// 338,688-byte `tile_blocks` planar buffer: only 1 large allocation (`wire`)
/// on a cold pool for `bfloat16` and `float32`, compared to 2 for `float16`.
#[test]
fn llama4_bf16_wire_takes_no_tile_plane_buffer() {
    use llm_multimodal::vision::processors::Llama4VisionProcessor;

    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let processor = Llama4VisionProcessor::default();
    let image = DynamicImage::ImageRgb8(RgbImage::new(336, 336));

    #[cfg(target_arch = "x86_64")]
    let gathered = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let gathered = false;

    for (dtype, expected_large) in [
        (EncoderDtype::BFloat16, if gathered { 1 } else { 2 }),
        (EncoderDtype::Float16, 2),
        (EncoderDtype::Float32, if gathered { 1 } else { 2 }),
    ] {
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        let (inputs, count) = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    counted(|| {
                        processor
                            .preprocess_wire(&[&image], dtype)
                            .expect("float dtype returns Some")
                            .expect("336x336 passthrough succeeds")
                    })
                })
                .join()
                .expect("wire thread")
        });
        returned(inputs);
        assert_eq!(
            count.large, expected_large,
            "336x336 ({dtype}): expected {expected_large} large buffer(s), got {count:?}"
        );
    }
}

/// Pixtral's one-pass wire writes a 1024x768 RGB image directly into its output
/// wire buffer without allocating or zero-filling an intermediate 2.36 MB
/// planar byte buffer: only one large allocation (`wire`) on a cold pool.
#[test]
fn pixtral_one_pass_wire_holds_no_intermediate_planes() {
    use llm_multimodal::vision::processors::PixtralProcessor;

    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let processor = PixtralProcessor::new();
    let image = DynamicImage::ImageRgb8(RgbImage::new(1024, 768));

    assert!(
        processor
            .preprocess_wire(&[&image], EncoderDtype::Float16)
            .is_none(),
        "1024x768 (float16): declined to two-pass road"
    );
    for dtype in [EncoderDtype::BFloat16, EncoderDtype::Float32] {
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        let (inputs, count) = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    counted(|| {
                        processor
                            .preprocess_wire(&[&image], dtype)
                            .expect("float dtype returns Some")
                            .expect("1024x768 passthrough succeeds")
                    })
                })
                .join()
                .expect("wire thread")
        });
        returned(inputs);
        assert_eq!(
            count.large, 1,
            "1024x768 ({dtype}): expected only the output wire large buffer, got {count:?}"
        );
    }
}

/// Small and stack-table Pixtral wires (`8x8` and `17x17` with `patch_size=1`,
/// plus `32x32` with `patch_size=16`) allocate no 1,536-byte or 3,072-byte heap
/// wire table in any float dtype.
#[test]
fn small_pixtral_wires_allocate_no_heap_table() {
    use llm_multimodal::vision::{preprocessor_config::PatchSize, processors::PixtralProcessor};

    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let default_proc = PixtralProcessor::new();
    let unit_cfg = PreProcessorConfig {
        patch_size: Some(PatchSize {
            height: Some(1),
            width: Some(1),
        }),
        ..Default::default()
    };
    let unit_proc = PixtralProcessor::from_preprocessor_config(&unit_cfg);

    for (proc, side, dtypes) in [
        (
            &unit_proc,
            8u32,
            &[EncoderDtype::BFloat16, EncoderDtype::Float32][..],
        ),
        (
            &unit_proc,
            17u32,
            &[EncoderDtype::BFloat16, EncoderDtype::Float32][..],
        ),
        (
            &default_proc,
            32u32,
            &[EncoderDtype::BFloat16, EncoderDtype::Float32][..],
        ),
    ] {
        let image = DynamicImage::ImageRgb8(RgbImage::new(side, side));
        for &dtype in dtypes {
            let wire_bytes = 3 * side as usize * side as usize * dtype.element_size();
            let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
            let (inputs, count) = std::thread::scope(|scope| {
                scope
                    .spawn(|| {
                        counted(|| {
                            proc.preprocess_wire(&[&image], dtype)
                                .expect("float dtype returns Some")
                                .expect("passthrough RGB image succeeds")
                        })
                    })
                    .join()
                    .expect("wire thread")
            });
            returned(inputs);
            assert!(
                count.bytes < wire_bytes + 1_536,
                "{side}x{side} ({dtype}): allocated {} bytes (wire {wire_bytes}), exceeds wire_bytes + 1_536",
                count.bytes
            );
        }
    }
}

/// Refusing an empty image in the middle or at the end of a same-size Pixtral
/// batch allocates no large buffer, leaks no bytes, and recycles nothing to
/// the pool (`after == baseline`).
#[test]
fn a_refused_pixtral_batch_leaks_and_recycles_no_wire() {
    use common::counting_alloc::HELD_BYTES;
    use llm_multimodal::vision::{preprocessor_config::PatchSize, processors::PixtralProcessor};

    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let processor = PixtralProcessor::new();
    let big_cfg = PreProcessorConfig {
        patch_size: Some(PatchSize {
            height: Some(512),
            width: Some(512),
        }),
        ..Default::default()
    };
    let big_proc = PixtralProcessor::from_preprocessor_config(&big_cfg);
    let good = DynamicImage::ImageRgb8(RgbImage::new(16, 16));
    let big = DynamicImage::ImageRgb8(RgbImage::new(512, 512));
    let empty = DynamicImage::ImageRgb8(RgbImage::new(0, 0));
    let zero_row = DynamicImage::ImageRgb8(RgbImage::new(16, 0));

    for (label, proc, batch) in [
        ("middle 0x0", &processor, vec![&good, &empty, &good]),
        ("trailing 0x0", &processor, vec![&good, &empty]),
        ("trailing 16x0", &processor, vec![&good, &zero_row]),
        ("pooled-scale trailing 0x0", &big_proc, vec![&big, &empty]),
    ] {
        let expected = proc.preprocess(&batch).expect_err("preprocess refuses");
        assert!(
            proc.preprocess_wire(&batch, EncoderDtype::Float16)
                .is_none(),
            "{label} (float16): declined"
        );
        for dtype in [EncoderDtype::BFloat16, EncoderDtype::Float32] {
            let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
            let (err, baseline, after, count) = std::thread::scope(|scope| {
                scope
                    .spawn(|| {
                        let [baseline, _] = HELD_BYTES.get();
                        let (res, count) = counted(|| {
                            proc.preprocess_wire(&batch, dtype)
                                .expect("returns Some")
                                .expect_err("refused")
                        });
                        let [after, _] = HELD_BYTES.get();
                        (res, baseline, after, count)
                    })
                    .join()
                    .expect("wire thread")
            });
            assert_eq!(err.to_string(), expected.to_string(), "{label} ({dtype})");
            assert_eq!(count.large, 0, "{label} ({dtype}): {count:?}");
            assert_eq!(
                after,
                baseline,
                "{label} ({dtype}): leaked or recycled {} bytes",
                after.saturating_sub(baseline)
            );
        }
    }
}

/// On a single large grayscale image that requires RGB conversion and resizing,
/// Pixtral's one-pass wire finishes converting and resizing the image before
/// reserving the output wire buffer, so the RGB copy and the wire are never
/// live together (`peak < rgb_bytes + wire_bytes`).
#[test]
fn pixtral_one_pass_wire_resizes_first_image_before_taking_wire() {
    use common::counting_alloc::HELD_BYTES;
    use llm_multimodal::vision::processors::PixtralProcessor;

    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let processor = PixtralProcessor::new();
    // 2048x1536 Luma8 -> 9 MiB RGB copy -> resizes to 1024x768 (4.5 MiB bf16 / 9 MiB f32 wire).
    let gray = DynamicImage::ImageLuma8(image::GrayImage::new(2048, 1536));
    let rgb_bytes = 2048 * 1536 * 3;
    for dtype in [EncoderDtype::BFloat16, EncoderDtype::Float32] {
        let wire_bytes = 1024 * 768 * 3 * dtype.element_size();
        let wire_cap = wire_bytes.next_power_of_two();
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        let (inputs, peak_bytes) = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    let [held, _] = HELD_BYTES.get();
                    HELD_BYTES.set([held, held]);
                    let out = processor
                        .preprocess_wire(&[&gray], dtype)
                        .expect("float dtype returns Some")
                        .expect("grayscale resize succeeds");
                    let [_, peak] = HELD_BYTES.get();
                    (out, peak.saturating_sub(held))
                })
                .join()
                .expect("wire thread")
        });
        returned(inputs);
        assert!(
            peak_bytes < rgb_bytes + wire_cap,
            "2048x1536 gray ({dtype}): peak live {peak_bytes} >= rgb ({rgb_bytes}) + wire_cap ({wire_cap}); wire was allocated ahead of resize"
        );
    }
}

/// Images below the 256 KiB append threshold whose plane exceeds
/// `WIRE_STRIP_PIXELS` (8,192 px: e.g. `160x128` in `bfloat16`/`float32` and
/// `256x160` in `bfloat16`) route through the bounded writer so a cold thread
/// never allocates more than `3 * 8,192` (24 KiB) of strip scratch alongside
/// the output wire.
#[test]
fn pixtral_append_wire_keeps_thread_scratch_within_24_kib() {
    use llm_multimodal::vision::processors::PixtralProcessor;

    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let processor = PixtralProcessor::new();
    const SCRATCH_CAP_BYTES: usize = 3 * 8_192;
    for (w, h, dtype) in [
        (160u32, 128u32, EncoderDtype::BFloat16),
        (160, 128, EncoderDtype::Float32),
        (256, 160, EncoderDtype::BFloat16),
    ] {
        let img = DynamicImage::ImageRgb8(RgbImage::new(w, h));
        let wire_bytes = 3 * w as usize * h as usize * dtype.element_size();
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        let (inputs, count) = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    counted(|| {
                        processor
                            .preprocess_wire(&[&img], dtype)
                            .expect("float dtype returns Some")
                            .expect("passthrough image succeeds")
                    })
                })
                .join()
                .expect("wire thread")
        });
        returned(inputs);
        assert!(
            count.bytes <= wire_bytes + SCRATCH_CAP_BYTES + 1_536,
            "{w}x{h} ({dtype}): cold thread allocated {} bytes (wire {wire_bytes}, cap {SCRATCH_CAP_BYTES})",
            count.bytes
        );
    }
}

/// Multi-image batches that convert or resize large sources (`2 x 2048x2048`
/// grayscale, grayscale behind RGB8, and `2 x 3840x2160` RGB8) never exceed
/// `main`'s two-pass peak on any target (measuring the two-pass road on the
/// same target so both x86-64 banded and portable unbanded resize scratch are
/// covered).
#[test]
fn pixtral_batch_of_large_converting_images_stays_within_two_pass_peak() {
    use common::counting_alloc::HELD_BYTES;
    use llm_multimodal::vision::processors::PixtralProcessor;

    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let processor = PixtralProcessor::new();
    let gray = DynamicImage::ImageLuma8(image::GrayImage::new(2048, 2048));
    let gray150 = DynamicImage::ImageLuma8(image::GrayImage::new(150, 1000));
    let rgb = DynamicImage::ImageRgb8(RgbImage::new(2048, 2048));
    let rgb4k = DynamicImage::ImageRgb8(RgbImage::new(3840, 2160));
    let measure_peak = |f: &(dyn Fn() -> Vec<u8> + Sync)| -> usize {
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        let (out, peak_bytes) = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    let [held, _] = HELD_BYTES.get();
                    HELD_BYTES.set([held, held]);
                    let wire = f();
                    let [_, peak] = HELD_BYTES.get();
                    (wire, peak.saturating_sub(held))
                })
                .join()
                .expect("wire thread")
        });
        drop(out);
        peak_bytes
    };
    for (label, batch) in [
        ("2x 2048x2048 gray", [&gray, &gray]),
        ("2x 150x1000 gray", [&gray150, &gray150]),
        ("rgb then gray 2048x2048", [&rgb, &gray]),
        ("2x 3840x2160 rgb", [&rgb4k, &rgb4k]),
    ] {
        for dtype in [EncoderDtype::BFloat16, EncoderDtype::Float32] {
            let two_pass_peak = measure_peak(&|| {
                processor
                    .preprocess(&batch)
                    .expect("two-pass succeeds")
                    .encoder_input
                    .write_as(dtype)
            });
            let actual_peak = measure_peak(&|| match processor.preprocess_wire(&batch, dtype) {
                Some(res) => res
                    .expect("wire succeeds")
                    .encoder_input
                    .into_bytes_as(dtype)
                    .expect("wire bytes"),
                None => processor
                    .preprocess(&batch)
                    .expect("two-pass succeeds")
                    .encoder_input
                    .write_as(dtype),
            });
            assert!(
                actual_peak <= two_pass_peak,
                "{label} ({dtype}): peak live {actual_peak} > two-pass peak {two_pass_peak}; batch wire held live above two-pass"
            );
        }
    }
}

/// Ragged Muse Spark clips must refuse before building shared Lanczos kernels or
/// resizing frame 0, allocating at most the pooled output buffer on this thread.
#[test]
fn muse_spark_ragged_video_refuses_without_building_kernels() {
    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let processor = MuseSparkVisionProcessor::new();
    let clip = VideoClipOptions::sampled_at(2.0);
    let rgb_a = vec![11u8; 640 * 360 * 3];
    let rgb_b = vec![22u8; 320 * 240 * 3];
    let dyn_a = DynamicImage::ImageRgb8(RgbImage::from_raw(640, 360, rgb_a.clone()).unwrap());
    let dyn_b = DynamicImage::ImageRgb8(RgbImage::from_raw(320, 240, rgb_b.clone()).unwrap());
    let rgb_frames = [
        RgbFrameRef {
            width: 640,
            height: 360,
            data: &rgb_a,
        },
        RgbFrameRef {
            width: 320,
            height: 240,
            data: &rgb_b,
        },
    ];
    let dyn_frames = [dyn_a, dyn_b];

    // 640x360 resizes under the default video token cap to 448x252
    // (576 patches x 1,176 B = 677,376 B -> 1 MiB pool class, plus tiny metadata).
    // Building ClipBicubic::torch_aa_lanczos and resizing frame 0 adds ~980 KiB and ~20+ calls.
    let bound_bytes = buffer_pool::allocation_capacity(576 * 1_176) + 1_024;

    let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
    let (res_rgb, count_rgb) = counted(|| processor.preprocess_video_rgb(&rgb_frames, &clip));
    assert!(matches!(res_rgb, Err(TransformError::InconsistentShapes)));
    assert!(
        count_rgb.bytes <= bound_bytes,
        "preprocess_video_rgb allocated {} B ({} calls), bound {bound_bytes} B",
        count_rgb.bytes,
        count_rgb.calls
    );

    let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
    let (res_dyn, count_dyn) = counted(|| processor.preprocess_video(&dyn_frames, &clip));
    assert!(matches!(res_dyn, Err(TransformError::InconsistentShapes)));
    assert!(
        count_dyn.bytes <= bound_bytes,
        "preprocess_video allocated {} B ({} calls), bound {bound_bytes} B",
        count_dyn.bytes,
        count_dyn.calls
    );

    let wrapped_payload = vec![0u8; 509];
    let wrapped_frames = [
        RgbFrameRef {
            width: 3_070_130_189,
            height: 2_002_818_875,
            data: &wrapped_payload,
        },
        RgbFrameRef {
            width: 3_070_130_189,
            height: 2_002_818_875,
            data: &wrapped_payload,
        },
    ];
    let (res_wrap, count_wrap) = counted(|| processor.preprocess_video_rgb(&wrapped_frames, &clip));
    assert!(matches!(res_wrap, Err(TransformError::ShapeError(_))));
    assert_eq!(
        count_wrap.large, 0,
        "wrapped size allocated large buffer: {count_wrap:?}"
    );
}

/// Default Muse Spark clips reuse at most two frame buffers and picture batches one.
#[cfg(target_arch = "x86_64")]
#[test]
fn muse_spark_reuses_resized_frame_buffers_for_clips_and_batches() {
    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let processor = MuseSparkVisionProcessor::new();
    let clip = VideoClipOptions::sampled_at(2.0);
    let raw: Vec<Vec<u8>> = (0..4)
        .map(|i| vec![(i as u8).wrapping_mul(37).wrapping_add(11); 448 * 251 * 3])
        .collect();
    let rgb_frames: Vec<RgbFrameRef<'_>> = raw
        .iter()
        .map(|data| RgbFrameRef {
            width: 448,
            height: 251,
            data,
        })
        .collect();
    let images: Vec<DynamicImage> = raw
        .iter()
        .map(|data| DynamicImage::ImageRgb8(RgbImage::from_raw(448, 251, data.clone()).unwrap()))
        .collect();
    let image_refs: Vec<&DynamicImage> = images.iter().collect();
    let frame_bytes = 448 * 252 * 3;
    assert!(frame_bytes >= LARGE);

    let count_frame_allocs = |work: &dyn Fn()| -> usize {
        let recording = common::counting_alloc::record();
        work();
        drop(recording);
        let (sizes, total) = common::counting_alloc::recorded();
        assert!(
            total <= sizes.len(),
            "recorded {total} large allocations, exceeding the {}-entry buffer",
            sizes.len()
        );
        sizes[..total]
            .iter()
            .filter(|&&sz| sz == frame_bytes)
            .count()
    };

    let clip_allocs = count_frame_allocs(&|| {
        processor
            .preprocess_video_rgb(&rgb_frames, &clip)
            .expect("default 4-frame clip succeeds");
    });
    assert!(
        clip_allocs <= 2,
        "4-frame clip allocated {clip_allocs} frame-sized buffers, expected at most 2"
    );

    let batch_allocs = count_frame_allocs(&|| {
        processor
            .preprocess(&image_refs)
            .expect("default 4-image batch succeeds");
    });
    assert!(
        batch_allocs <= 1,
        "4-image batch allocated {batch_allocs} frame-sized buffers, expected at most 1"
    );

    // Confirm resized-frame reservation failure names the resized frame, not patch output.
    let _refuse = common::counting_alloc::refuse(frame_bytes);
    let clip_err = processor
        .preprocess_video_rgb(&rgb_frames, &clip)
        .expect_err("refused resized frame buffer must fail clip");
    assert!(
        matches!(clip_err, TransformError::ReserveRefused(ref m) if m.contains("resized frame")),
        "clip frame OOM must name resized frame, got {clip_err:?}"
    );
    let batch_err = processor
        .preprocess(&image_refs)
        .expect_err("refused resized frame buffer must fail batch");
    assert!(
        matches!(batch_err, TransformError::ReserveRefused(ref m) if m.contains("resized frame")),
        "batch frame OOM must name resized frame, got {batch_err:?}"
    );
}
