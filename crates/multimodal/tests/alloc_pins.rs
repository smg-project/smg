//! `MM_PINS_RECORD=1 cargo test -p llm-multimodal --test alloc_pins -- --nocapture` prints the
//! table instead of asserting, to pin again after a count moved on purpose.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::print_stdout)]

mod common;

use std::{
    io::Cursor,
    path::Path,
    sync::{Arc, Barrier, Mutex, MutexGuard},
};

use bytes::Bytes;
use common::counting_alloc::{counted, Count, Counting, LARGE};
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
            nemotron_omni::NemotronGeometry, Gemma4Processor, Inkling2ImageProcessor,
            InklingImageProcessor, MiniMaxM3VisionProcessor, MuseSparkVisionProcessor,
            NemotronOmniProcessor, Qwen3VLProcessor, Step3VLProcessor,
        },
        transforms::{resize_bicubic_pil, resize_bilinear_pil, resize_lanczos_pil},
        TransformError, VideoClipOptions, VisionPreProcessor,
    },
    MediaConnector, Modality, ModelMetadata, ModelRegistry, Parallelism, RgbFrameRef, Tokenizer,
    VideoSamplingInfo,
};

#[global_allocator]
static GLOBAL: Counting = Counting;

/// A window counts only its own thread, but the pool and parallelism mode are process-wide and
/// libtest runs tests in parallel, so every measured window holds this lock.
static WINDOW: Mutex<()> = Mutex::new(());

fn window() -> MutexGuard<'static, ()> {
    WINDOW
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[test]
fn a_counted_window_reads_its_own_thread_alone() {
    let _window = window();
    let (start, done) = (Barrier::new(2), Barrier::new(2));
    std::thread::scope(|scope| {
        scope.spawn(|| {
            start.wait();
            done.wait();
            start.wait();
            for _ in 0..1000 {
                drop(std::hint::black_box(Vec::<u8>::with_capacity(64)));
            }
            done.wait();
        });
        // A barrier may allocate its lock on first use: one round before the window.
        start.wait();
        done.wait();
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

const CONFIG: &str = r#"{"do_convert_rgb": true, "do_normalize": true, "do_rescale": true, "do_resize": true,
 "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "merge_size": 2, "patch_size": 16,
 "resample": 3, "rescale_factor": 0.00392156862745098, "size": {"longest_edge": 16777216, "shortest_edge": 65536},
 "temporal_patch_size": 2}"#;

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

struct Measured {
    decode: Count,
    copy: Count,
    preprocess: Count,
    serialize: Count,
    decoded_bytes: usize,
    wire_bytes: usize,
}

fn measure(processor: &dyn VisionPreProcessor, class: &Class) -> Measured {
    for _ in 0..2 {
        let warm = frame(&class.bytes);
        ImageFrame::decode_all(std::slice::from_ref(&warm)).expect("decode");
        let image = warm.image().expect("image").clone();
        let inputs = processor
            .preprocess_wire(&[&image], EncoderDtype::BFloat16)
            .expect("one-pass")
            .expect("preprocess");
        // The wire payload returns its buffer once sent, as in the gateway.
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

struct Pin {
    class: &'static str,
    decode_large: Frames,
    copy: (usize, usize),
    preprocess_calls: Calls,
    preprocess_large: Large,
    serialize_calls: usize,
}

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
            portable: 16,
            avx2: 17,
            avx512: 17,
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
            portable: 16,
            avx2: 17,
            avx512: 17,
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

fn peak_large_bytes(work: impl FnOnce()) -> usize {
    use common::counting_alloc::HELD_BYTES;
    let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
    let [held, _] = HELD_BYTES.get();
    HELD_BYTES.set([held, held]);
    work();
    let [_, most] = HELD_BYTES.get();
    most - held
}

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

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

fn clip_frame(index: usize) -> DynamicImage {
    let shift = (index * 7) as u32;
    DynamicImage::ImageRgb8(RgbImage::from_fn(1920, 1080, |x, y| {
        let shade = (x + 3 * y + shift) % 256;
        image::Rgb([shade as u8, (shade / 2) as u8, (255 - shade) as u8])
    }))
}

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

/// The Inkling processor's rescaled path walks the resized image where the resize left it,
/// matching the resize plus the plain zero-copy borrow of the 640x480 RGB8 image.
#[test]
fn an_inkling_rescale_copies_no_resized_image() {
    use llm_multimodal::vision::processors::InklingImageProcessor;

    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let config = PreProcessorConfig::from_json(r#"{"rescale_image_frac": null}"#).expect("config");
    let plain = InklingImageProcessor::from_preprocessor_config(&config).expect("processor");
    let rescaled = InklingImageProcessor::new();
    let small = DynamicImage::ImageRgb8(RgbImage::from_fn(320, 240, |x, y| {
        image::Rgb([(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8])
    }));
    let resized = resize_lanczos_pil(&small, 640, 480);
    sent(rescaled.preprocess(&[&small]).expect("warm"));
    let (whole_out, whole) = counted(|| rescaled.preprocess(&[&small]).expect("preprocess"));
    sent(whole_out);
    let resize = counted(|| resize_lanczos_pil(&small, 640, 480)).1;
    let (walk_out, walk) = counted(|| plain.preprocess(&[&resized]).expect("preprocess"));
    sent(walk_out);
    assert_eq!(
        walk.large, 0,
        "plain 640x480 RGB8 walk must borrow without large allocation: {walk:?}"
    );
    assert_eq!(
        (whole.calls, whole.bytes),
        (resize.calls + walk.calls, resize.bytes + walk.bytes),
        "neither the rescaled nor the plain path allocates a copy of the resized RGB8 image"
    );
}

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
    drop(resize_bicubic_pil(&image, 640, 480));
    let resize = counted(|| resize_bicubic_pil(&image, 640, 480)).1;
    assert!(
        resize.calls < 480,
        "a Pillow resize to 480 rows took {} allocations: its kernel allocates the taps an \
         output row or column at a time",
        resize.calls
    );
}

#[test]
fn an_alpha_composite_allocates_its_output_alone() {
    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let processor = NemotronOmniProcessor::new();
    let rgba = RgbaImage::from_fn(640, 480, |x, y| {
        Rgba([(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8, 255])
    });
    let rgb = DynamicImage::ImageRgb8(DynamicImage::ImageRgba8(rgba.clone()).to_rgb8());
    let rgba = DynamicImage::ImageRgba8(rgba);
    let mut counts = Vec::new();
    for image in [&rgb, &rgba] {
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
    use llm_multimodal::vision::processors::LlavaProcessor;

    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let processor = LlavaProcessor::new();
    let image = DynamicImage::ImageRgb8(RgbImage::from_fn(336, 336, |x, y| {
        image::Rgb([x as u8, y as u8, (x ^ y) as u8])
    }));
    drop(processor.preprocess(&[&image]).expect("warm"));
    empty_the_float_shelf();
    let (inputs, count) = counted(|| processor.preprocess(&[&image]).expect("preprocess"));
    assert_eq!(inputs.encoder_input.shape(), [1, 3, 336, 336]);
    assert_eq!(
        count.large, 1,
        "one image is its batch: its tensor is the one large buffer, with no copy beside it"
    );
}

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

#[test]
fn a_call_takes_the_tensor_storage_a_sent_request_returned() {
    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    // Nothing on the float pool's shelf for a call to take: trim twice in a row.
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
    let gemma4 = Gemma4Processor::new();
    let inkling = InklingImageProcessor::new();
    let inkling2 = Inkling2ImageProcessor::new();
    let image = DynamicImage::ImageRgb8(RgbImage::from_fn(640, 480, |x, y| {
        image::Rgb([(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8])
    }));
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
    let roads: [Road<'_>; 11] = [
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
        drop(run());
        let first = run();
        let values = floats(&first).to_vec();
        let tensor = size_of_val(values.as_slice());
        sent(first);
        let (second, with) = counted(run);
        let same = floats(&second) == values.as_slice();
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

const FIRST_CALLS: FirstCalls = FirstCalls {
    portable: Some(11),
    avx2: Some(15),
    avx512: None,
    other: None,
};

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
    // `pool_bytes` is the cut's class (4 and 8 MiB) plus one band's 1 MiB class. The bands ask
    // 532,224 and 538,272 bytes, under 3% over 512 KiB, so a smaller band budget moves the pin.
    for (sent_images, width, height, crops, pool_calls, pool_bytes) in [
        (2, 1024, 768, 4, 2, 5 << 20),
        (4, 1920, 1080, 8, 2, 9 << 20),
    ] {
        let next = pixels(width, height);
        for _ in 0..2 {
            drop(step3.preprocess(&[&next]).expect("preprocess"));
        }
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        let crops_bytes = crops * 3 * 504 * 504 * size_of::<f32>();
        let batch = vec![&small; sent_images];
        sent(step3.preprocess(&batch).expect("preprocess"));
        let (with_storage, with) = counted(|| step3.preprocess(&[&next]).expect("preprocess"));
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
            (
                with.calls + 1 - pool_calls,
                with.bytes + crops_bytes - pool_bytes
            ),
            "{width}x{height} behind {sent_images} sent views: the second call allocates \
             {crops_bytes} crop bytes beside the returned storage (not {views_bytes} view bytes) \
             while reusing the {pool_calls} pooled buffers ({pool_bytes} bytes) filled by the first"
        );
    }
}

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
    let rgba = RgbaImage::from_fn(640, 480, |x, y| {
        Rgba([(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8, 255])
    });
    let rgb = DynamicImage::ImageRgb8(DynamicImage::ImageRgba8(rgba.clone()).to_rgb8());
    let rgba = DynamicImage::ImageRgba8(rgba);
    let mut counts = Vec::new();
    for image in [&rgb, &rgba] {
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

#[test]
fn a_jpeg_s_header_read_copies_no_file() {
    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let file = Bytes::from(fixture("large.jpg"));
    assert!(file.len() >= LARGE, "a large buffer: {} bytes", file.len());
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

const JPEG_PLAN_CALLS: usize = 3;

#[test]
fn a_jpeg_s_header_read_builds_no_decoder() {
    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let calls = ["small.jpg", "odd_dims.jpg", "large.jpg"].map(|name| {
        let file = Bytes::from(fixture(name));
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

#[cfg(target_endian = "little")]
#[test]
fn a_float_tensor_s_float32_wire_is_the_tensor_s_own_storage() {
    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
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
    drop(payload);
    empty_the_float_shelf();
}

/// Empties the float pool's shelf by the call a host makes on a period: the second call
/// in a row frees what the first set aside (the buffer pool's idle buffers with it).
#[cfg(target_endian = "little")]
fn empty_the_float_shelf() -> usize {
    buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet()
}

#[cfg(target_endian = "little")]
#[test]
fn a_float_batch_sent_from_another_thread_is_the_storage_of_the_next() {
    use llm_multimodal::vision::processors::LlavaNextProcessor;

    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    empty_the_float_shelf();
    let processor = LlavaNextProcessor::default();
    let image = DynamicImage::ImageRgb8(RgbImage::from_fn(1080, 1080, |x, y| {
        image::Rgb([x as u8, y as u8, (x ^ y) as u8])
    }));
    let batch = || {
        processor
            .preprocess(&[&image])
            .expect("preprocess")
            .encoder_input
    };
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

#[test]
fn a_byte_batch_takes_the_tensor_storage_a_sent_request_returned() {
    use llm_multimodal::vision::processors::{DeepseekV41Processor, PixtralProcessor};

    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let pixtral = PixtralProcessor::new();
    let deepseek = DeepseekV41Processor::new();
    let mut failures = Vec::new();
    println!(
        "model size, images | tensor bytes | calls, bytes with the storage | calls, bytes without it"
    );
    for (processor, width, height, images, short) in [
        (
            &pixtral as &dyn VisionPreProcessor,
            640_u32,
            480_u32,
            2_usize,
            false,
        ),
        (&pixtral, 640, 480, 3, false),
        (&pixtral, 128, 128, 2, true),
        (&deepseek, 640, 480, 2, false),
    ] {
        let case = format!("{} {width}x{height}, {images}", processor.model_name());
        let image = DynamicImage::ImageRgb8(RgbImage::from_fn(width, height, |x, y| {
            image::Rgb([(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8])
        }));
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
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        let values = pixel_bytes(&run()).to_vec();
        let tensor = values.len();
        // The storage the next call takes held the other image: a byte that call leaves
        // unwritten differs in every build profile.
        sent(processor.preprocess(&others).expect("preprocess"));
        let (second, with) = counted(run);
        let same = pixel_bytes(&second) == values.as_slice();
        let (third, without) = counted(run);
        drop((second, third));
        println!(
            "{case} | {tensor} | {}, {} | {}, {}",
            with.calls, with.bytes, without.calls, without.bytes
        );
        if (tensor < buffer_pool::SMALLEST) != short {
            failures.push(format!(
                "{case}: a tensor of {tensor} bytes is on the other side of \
                 the pool's smallest class"
            ));
        }
        if !same {
            failures.push(format!("{case}: the bytes differ on the storage it took"));
        }
        let kept = buffer_pool::allocation_capacity(tensor.max(buffer_pool::SMALLEST));
        if (without.calls, without.bytes) != (with.calls + 1, with.bytes + kept) {
            failures.push(format!(
                "{case}: {} calls and {} bytes with the returned storage, \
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

#[test]
fn deepseek_v41_bf16_wire_pools_resize_and_skips_padded_canvas() {
    use image::{DynamicImage, Rgb, RgbImage};
    use llm_multimodal::{
        buffer_pool,
        encoder_inputs::EncoderDtype,
        vision::{DeepseekV41Processor, VisionPreProcessor},
    };

    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let processor = DeepseekV41Processor::new();
    let image = DynamicImage::ImageRgb8(RgbImage::from_fn(1920, 1080, |x, y| {
        Rgb([(x % 251) as u8, (y % 241) as u8, ((x + y) % 239) as u8])
    }));
    let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
    let run_once = || -> usize {
        let out = processor
            .preprocess_wire(&[&image], EncoderDtype::BFloat16)
            .unwrap()
            .unwrap();
        let bytes = out
            .encoder_input
            .into_bytes_as(EncoderDtype::BFloat16)
            .unwrap();
        let len = bytes.len();
        buffer_pool::recycle(bytes);
        len
    };
    let wire_bytes = run_once();
    let (warm_wire_bytes, count) = counted(run_once);
    assert_eq!(warm_wire_bytes, wire_bytes);
    let _ = &count;
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        assert_eq!(count.large, 0, "warm 1080p bf16 large allocs: {count:?}");
        assert!(count.bytes < 512 * 1024, "warm 1080p bf16 bytes: {count:?}");
    }
    let reclaimed = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
    assert!(
        reclaimed >= wire_bytes,
        "idle trims must reclaim warm buffers ({reclaimed} < {wire_bytes})"
    );
    assert!(
        reclaimed <= buffer_pool::BOUND,
        "warm pool retention above bound: {reclaimed}"
    );
    assert_eq!(buffer_pool::trim_if_quiet(), 0);
}

/// One image's byte tensor holds exactly its length, whatever the byte pool holds: a
/// cache that charges an entry its length can keep it. With storage of its class idle
/// in the pool and with none, the call allocates the same: the tensor itself, at its
/// length and not at a class of the pool.
#[test]
fn a_single_image_byte_tensor_holds_its_exact_length() {
    use llm_multimodal::vision::processors::PixtralProcessor;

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
        let class = buffer_pool::allocation_capacity(tensor.max(buffer_pool::SMALLEST));
        buffer_pool::recycle(Vec::with_capacity(class));
        let (first, with) = counted(run);
        drop(first);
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
    let long = DynamicImage::ImageRgb8(RgbImage::new(2, 100_000));
    for image in [&narrow, &long] {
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
    let images = [rgb(640, 480), rgb(640, 479)];
    let thin = DynamicImage::ImageRgb8(RgbImage::new(1, 300_000));
    let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
    let (result, count) = counted(|| processor.preprocess(&[&thin]).map(drop));
    assert!(result.is_err());
    assert_eq!(count.large, 0, "{count:?}");
    for dtype in [EncoderDtype::BFloat16, EncoderDtype::Float32] {
        for image in &images {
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
    const KEPT_SLACK: usize = 4 * 1024;
    let held = |inputs: &PreprocessedEncoderInputs| match &inputs.encoder_input {
        EncoderInput::F32(patches) => size_of_val(
            patches
                .as_slice()
                .expect("the patches are one contiguous run"),
        ),
        EncoderInput::Wire { bytes, .. } => bytes.capacity(),
        _ => 0,
    };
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

#[test]
fn a_refused_muse_spark_patch_planes_scratch_is_reserve_refused() {
    use common::counting_alloc::{record, recorded, refuse};

    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let config = serde_json::json!({ "model_type": "muse_spark" });
    let metadata = ModelMetadata {
        model_id: "muse-spark",
        tokenizer: &NoTokenizer,
        config: &config,
    };
    let registry = ModelRegistry::new();
    let spec = registry.lookup(&metadata).expect("the muse_spark spec");
    let large_patch = PreProcessorConfig::from_json(
        r#"{"do_resize":false,"patch_size":512,"merge_size":1,"temporal_patch_size":1,"max_image_tokens":16}"#,
    )
    .unwrap();
    let processor = spec
        .vision_processor(&config, &large_patch, Modality::Image)
        .expect("the muse_spark processor");
    let image = DynamicImage::ImageRgb8(RgbImage::from_fn(512, 512, |x, y| {
        image::Rgb([x as u8, y as u8, (x ^ y) as u8])
    }));
    let scratch = 3 * 512 * 512;
    let two_pass = processor.preprocess(&[&image]).unwrap().encoder_input;

    let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
    let recording = record();
    drop(processor.preprocess_wire(&[&image], EncoderDtype::BFloat16));
    drop(recording);
    let (sizes, seen) = recorded();
    assert!(seen <= sizes.len(), "{seen} large requests");
    assert_eq!(
        sizes.iter().filter(|&&size| size == scratch).count(),
        1,
        "the scratch is the call's one request of its size: {sizes:?}"
    );

    let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
    let u8_cap = buffer_pool::allocation_capacity(scratch);
    let u8_refusal = refuse(u8_cap);
    let two_pass_err = processor.preprocess(&[&image]);
    drop(u8_refusal);
    assert!(
        matches!(two_pass_err, Err(TransformError::ReserveRefused(_))),
        "two-pass refusal must be ReserveRefused, got {:?}",
        two_pass_err.map(drop)
    );

    let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
    let refusal = refuse(scratch);
    let answer = processor.preprocess_wire(&[&image], EncoderDtype::BFloat16);
    drop(refusal);
    assert!(
        matches!(
            &answer,
            Some(Err(TransformError::ReserveRefused(reason))) if reason.contains("planes")
        ),
        "refused scratch must return ReserveRefused mentioning planes: {:?}",
        answer.map(|answer| answer.map(drop))
    );

    let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
    let wire = processor
        .preprocess_wire(&[&image], EncoderDtype::BFloat16)
        .expect("bfloat16 wire must return Some")
        .unwrap()
        .encoder_input
        .into_bytes_as(EncoderDtype::BFloat16)
        .unwrap();
    assert!(
        wire == two_pass.into_bytes_as(EncoderDtype::BFloat16).unwrap(),
        "bfloat16 wire must match two-pass bytes"
    );
}

/// Malformed borrowed GLM-5.3-Flash video frames are refused before any shared resize kernel
/// is built, allocating zero large buffers on oversized empty or overflowing frame shapes.
#[test]
fn a_glm53_flash_malformed_video_frame_builds_no_resize_kernels() {
    use llm_multimodal::{types::RgbFrameRef, vision::processor::VideoClipOptions};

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
    let budget =
        PreProcessorConfig::from_json(r#"{"do_resize":true,"min_pixels":1,"max_pixels":1568}"#)
            .unwrap();
    let processor = spec
        .vision_processor(&config, &budget, Modality::Video)
        .expect("the glm53_flash video processor");
    let clip = VideoClipOptions::sampled_at(2.0);
    let short = vec![17_u8; 64 * 64 * 3 - 3];
    let long = vec![17_u8; 64 * 64 * 3 + 3];

    // 20,000 x 20,000 x 3 = 1.2e9 fits in 32-bit usize so both 32- and 64-bit hit
    // InvalidShape while a premature kernel build would still exceed LARGE (256 KiB).
    let oversized = [RgbFrameRef {
        width: 20_000,
        height: 20_000,
        data: &[],
    }; 2];
    let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
    let (result, count) = counted(|| processor.preprocess_video_rgb(&oversized, &clip).map(drop));
    assert!(
        matches!(result, Err(TransformError::InvalidShape { .. })),
        "oversized empty frame must return InvalidShape: {result:?}"
    );
    assert_eq!(
        count.large, 0,
        "no kernel may be built before rgb(): {count:?}"
    );

    let overflow = [RgbFrameRef {
        width: u32::MAX,
        height: u32::MAX,
        data: &[],
    }; 2];
    let (ov_res, ov_count) = counted(|| processor.preprocess_video_rgb(&overflow, &clip).map(drop));
    assert!(
        matches!(ov_res, Err(TransformError::ShapeError(ref msg)) if msg.contains("overflow")),
        "overflowing frame dimensions must return ShapeError: {ov_res:?}"
    );
    assert_eq!(ov_count.large, 0, "{ov_count:?}");

    for (label, frames, expect_invalid_shape) in [
        (
            "short",
            [RgbFrameRef {
                width: 64,
                height: 64,
                data: &short,
            }; 2],
            true,
        ),
        (
            "long",
            [RgbFrameRef {
                width: 64,
                height: 64,
                data: &long,
            }; 2],
            true,
        ),
        (
            "zero_w",
            [RgbFrameRef {
                width: 0,
                height: 64,
                data: &[],
            }; 2],
            false,
        ),
        (
            "zero_h",
            [RgbFrameRef {
                width: 64,
                height: 0,
                data: &[],
            }; 2],
            false,
        ),
    ] {
        let (res, cnt) = counted(|| processor.preprocess_video_rgb(&frames, &clip).map(drop));
        assert_eq!(
            matches!(res, Err(TransformError::InvalidShape { .. })),
            expect_invalid_shape,
            "{label}: {res:?}"
        );
        assert!(res.is_err(), "{label}");
        assert_eq!(cnt.large, 0, "{label}: {cnt:?}");
    }

    // On the one-off road the first call builds frame 0's kernel set without keeping it
    // (`Found::Not`) and the second builds it again (`Found::Again`); a `ClipResize` built before
    // frame 1 is refused would keep the set on the first call, so the second would allocate less.
    let budget_video = PreProcessorConfig::from_json(
        r#"{"do_resize":true,"video_processor_type":"glm","max_image_tokens":200}"#,
    )
    .unwrap();
    let vproc = spec
        .vision_processor(&config, &budget_video, Modality::Video)
        .expect("resized glm53_flash video processor");
    let valid_frame = vec![19_u8; 647 * 473 * 3];
    let good0_bad1 = [
        RgbFrameRef {
            width: 647,
            height: 473,
            data: &valid_frame,
        },
        RgbFrameRef {
            width: 647,
            height: 473,
            data: &[],
        },
    ];
    let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
    let (r1, c1) = counted(|| vproc.preprocess_video_rgb(&good0_bad1, &clip).map(drop));
    let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
    let (r2, c2) = counted(|| vproc.preprocess_video_rgb(&good0_bad1, &clip).map(drop));
    assert!(matches!(r1, Err(TransformError::InvalidShape { .. })));
    assert!(matches!(r2, Err(TransformError::InvalidShape { .. })));
    assert!(
        c2.bytes >= c1.bytes,
        "good0_bad1 first refusal must not admit into KEPT_KERNELS: first={c1:?} second={c2:?}"
    );
}

/// Refused uniform-size GLM-5.3-Flash clips (all-bad and overflowing dimensions) allocate
/// exactly what the one-off road allocates before returning their error.
#[test]
fn a_glm53_flash_refused_clip_allocates_no_more_than_the_one_off_road() {
    use llm_multimodal::{types::RgbFrameRef, vision::processor::VideoClipOptions};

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
    let budget =
        PreProcessorConfig::from_json(r#"{"do_resize":true,"min_pixels":1,"max_pixels":1568}"#)
            .unwrap();
    let processor = spec
        .vision_processor(&config, &budget, Modality::Video)
        .expect("the glm53_flash video processor");
    let clip = VideoClipOptions::sampled_at(2.0);
    let short = vec![17_u8; 64 * 64 * 3 - 3];

    for (label, frame) in [
        (
            "all_bad",
            RgbFrameRef {
                width: 64,
                height: 64,
                data: &short,
            },
        ),
        (
            "overflow",
            RgbFrameRef {
                width: u32::MAX,
                height: u32::MAX,
                data: &[],
            },
        ),
    ] {
        let one = [frame];
        let two = [frame, frame];
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        let (r1, c1) = counted(|| processor.preprocess_video_rgb(&one, &clip).map(drop));
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        let (r2, c2) = counted(|| processor.preprocess_video_rgb(&two, &clip).map(drop));
        assert!(r1.is_err(), "{label} one-frame must fail: {r1:?}");
        assert!(r2.is_err(), "{label} two-frame must fail: {r2:?}");
        assert_eq!(
            c2, c1,
            "{label} pre-refusal check must not allocate beyond one-off road: two={c2:?} one={c1:?}"
        );
    }
}

/// Valid resized GLM-5.3-Flash clips build one shared bicubic kernel set instead of rebuilding
/// per frame, while unresized clips build none.
#[cfg(target_arch = "x86_64")]
#[test]
fn a_glm53_flash_resized_video_clip_builds_shared_kernels_once() {
    use common::counting_alloc::{record, recorded};
    use llm_multimodal::{
        types::RgbFrameRef,
        vision::processor::{ModelSpecificValue, VideoClipOptions},
    };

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
    // Budgets of 6,272 px per temporal group give all three clips one target. Widths near 300,000
    // put every kernel buffer over 1 MiB and each set over KEPT_BYTES (none is kept) on all three
    // width arms, while per-frame scratch stays under 1 MiB (AVX2 241,081 B, AVX-512 514,880 B).
    const KERNEL_MIN_BYTES: usize = 1 << 20;
    let budget_1g =
        PreProcessorConfig::from_json(r#"{"do_resize":true,"min_pixels":1,"max_pixels":6272}"#)
            .unwrap();
    let budget_2g =
        PreProcessorConfig::from_json(r#"{"do_resize":true,"min_pixels":1,"max_pixels":12544}"#)
            .unwrap();
    let proc_1g = spec
        .vision_processor(&config, &budget_1g, Modality::Video)
        .expect("the glm53_flash 1-group video processor");
    let proc_2g = spec
        .vision_processor(&config, &budget_2g, Modality::Video)
        .expect("the glm53_flash 2-group video processor");
    let clip = VideoClipOptions::sampled_at(2.0);

    let grid_of = |inputs: &PreprocessedEncoderInputs| -> [i64; 3] {
        match inputs.model_specific.get("video_grid_thw") {
            Some(ModelSpecificValue::IntTensor { data, .. }) if data.len() == 3 => {
                [data[0], data[1], data[2]]
            }
            other => panic!("unexpected video_grid_thw: {other:?}"),
        }
    };
    let measure = |processor: &dyn VisionPreProcessor, frames: &[RgbFrameRef<'_>]| {
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        let rec = record();
        let (res, count) = counted(|| processor.preprocess_video_rgb(frames, &clip));
        drop(rec);
        let (sizes, seen) = recorded();
        assert!(
            seen <= sizes.len(),
            "recording overflowed: {seen} > {}",
            sizes.len()
        );
        let kernel_buffers = sizes
            .iter()
            .filter(|&&size| size >= KERNEL_MIN_BYTES)
            .count();
        let inputs = res.expect("valid resized clip must succeed");
        (grid_of(&inputs), count, kernel_buffers)
    };

    let f1_raw = vec![11_u8; 299_993 * 3];
    let f2_raw = vec![23_u8; 299_983 * 3];
    let f3_raw = vec![37_u8; 299_977 * 3];
    let one = [RgbFrameRef {
        width: 299_993,
        height: 1,
        data: &f1_raw,
    }];
    let two = [RgbFrameRef {
        width: 299_983,
        height: 1,
        data: &f2_raw,
    }; 2];
    let three = [RgbFrameRef {
        width: 299_977,
        height: 1,
        data: &f3_raw,
    }; 3];

    let (g1, c1, k1) = measure(proc_1g.as_ref(), &one);
    assert!(
        k1 >= 2,
        "1-frame baseline must record >= 2 kernel buffers of >= 1 MiB: k1={k1} count={c1:?}"
    );

    let (g2, c2, k2) = measure(proc_1g.as_ref(), &two);
    assert_eq!(
        (g2[1], g2[2]),
        (g1[1], g1[2]),
        "2-frame target must match 1-frame baseline: g2={g2:?} g1={g1:?}"
    );
    assert_eq!(
        k2, k1,
        "2-frame clip must build exactly 1 shared kernel set: k2={k2} k1={k1} two={c2:?} one={c1:?}"
    );

    let (g3, c3, k3) = measure(proc_2g.as_ref(), &three);
    assert_eq!(
        (g3[0], g3[1], g3[2]),
        (2, g1[1], g1[2]),
        "3-frame target must match 1-frame baseline across 2 groups: g3={g3:?} g1={g1:?}"
    );
    assert_eq!(
        k3, k1,
        "3-frame clip must build exactly 1 shared kernel set: k3={k3} k1={k1} three={c3:?} one={c1:?}"
    );

    let unresized_raw = vec![5_u8; 28 * 28 * 3];
    let unresized = [RgbFrameRef {
        width: 28,
        height: 28,
        data: &unresized_raw,
    }; 2];
    let (_, cu, ku) = measure(proc_1g.as_ref(), &unresized);
    let unresized_out_bytes = 2 * 28 * 28 * 3;
    assert_eq!(
        ku, 0,
        "unresized clip recorded kernel buffers of >= 1 MiB: ku={ku} count={cu:?}"
    );
    assert!(
        cu.large == 0 && cu.bytes <= unresized_out_bytes + 8_192,
        "unresized clip allocated beyond output buffer: unresized={cu:?} out={unresized_out_bytes}"
    );
}

/// LLaVA-NeXT's one-pass wire of a 1080 x 720 image (five samples of 336 by 336) takes
/// each float dtype's road-pinned large buffers (4 direct, 11 x86-64 table, 10 elsewhere),
/// counted with nothing idle in the pool ahead of each call on a fresh thread. A buffer
/// added to the write raises the count and fails here.
#[test]
fn a_llava_next_one_pass_wire_takes_the_same_large_buffers_in_each_dtype() {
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
            llava_next_wire_large(dtype),
            "{dtype}: {count:?}"
        );
    }
}

fn llava_next_wire_large(dtype: EncoderDtype) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        let direct = match dtype {
            EncoderDtype::BFloat16 | EncoderDtype::Float32 => {
                matches!(row_path(), "avx2" | "avx512")
            }
            EncoderDtype::Float16 => runtime_f16c_dispatch_active(),
            EncoderDtype::Uint8 => false,
        };
        if direct {
            4
        } else {
            11
        }
    }
    // Off x86_64 all three float formulas return None and take the 10-buffer table road.
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = dtype;
        10
    }
}

#[test]
fn llava_next_oversized_pinpoint_refuses_without_large_allocation() {
    use llm_multimodal::vision::{LlavaNextProcessor, TransformError};

    let _window = window();
    assert_eq!(configure_parallelism(Parallelism::Inline), Ok(()));
    let image = DynamicImage::ImageRgb8(RgbImage::from_pixel(512, 512, image::Rgb([9, 18, 27])));
    // Test 13,440 (40 * 336) first so a samples() reorder fails cleanly on pre_count.large.
    let cases: &[(&str, &[(u32, u32)])] = &[
        ("aligned_13440", &[(13_440, 13_440)]),
        ("huge_2p30", &[(336, 336), (1 << 30, 1 << 30)]),
    ];
    for &(label, pinpoints) in cases {
        let processor = LlavaNextProcessor {
            image_grid_pinpoints: pinpoints.to_vec(),
            ..Default::default()
        };
        assert!(
            matches!(
                processor.calculate_num_tokens(512, 512),
                Err(TransformError::ShapeError(_))
            ),
            "{label}: calculate_num_tokens expected ShapeError"
        );
        let (pre_res, pre_count) = counted(|| processor.preprocess(&[&image]));
        assert!(
            matches!(pre_res, Err(TransformError::ShapeError(_))),
            "{label}: preprocess expected ShapeError"
        );
        assert_eq!(
            pre_count.large, 0,
            "{label}: preprocess refusal allocated: {pre_count:?}"
        );
        for dtype in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float16,
            EncoderDtype::Float32,
        ] {
            let (wire_res, wire_count) = counted(|| processor.preprocess_wire(&[&image], dtype));
            assert!(
                matches!(wire_res, Some(Err(TransformError::ShapeError(_)))),
                "{label} {dtype}: expected ShapeError"
            );
            assert_eq!(
                wire_count.large, 0,
                "{label} {dtype}: wire refusal allocated: {wire_count:?}"
            );
        }
        let (u8_res, u8_count) =
            counted(|| processor.preprocess_wire(&[&image], EncoderDtype::Uint8));
        assert!(
            u8_res.is_none(),
            "{label}: uint8 wire declines to preprocess()"
        );
        assert_eq!(
            u8_count.large, 0,
            "{label}: uint8 decline allocated: {u8_count:?}"
        );
    }
    let rgba = DynamicImage::ImageRgba8(RgbaImage::from_pixel(64, 64, Rgba([9, 18, 27, 128])));
    let rgba_rect = DynamicImage::ImageRgba8(RgbaImage::from_pixel(64, 63, Rgba([9, 18, 27, 128])));
    let bilinear_cases: [(&str, serde_json::Value, PreProcessorConfig, &DynamicImage); 3] = [
        (
            "bilinear_rgba8_11760_canvas",
            serde_json::json!({
                "model_type": "llava_next",
                "image_grid_pinpoints": [[11_760, 11_760]]
            }),
            PreProcessorConfig {
                resampling: Some(2),
                ..Default::default()
            },
            &rgba,
        ),
        (
            "bilinear_rgba8_11760_overview",
            serde_json::json!({
                "model_type": "llava_next",
                "image_grid_pinpoints": [[11_760, 11_760]]
            }),
            PreProcessorConfig {
                resampling: Some(2),
                size: Some(std::collections::HashMap::from([(
                    "shortest_edge".to_string(),
                    11_760,
                )])),
                crop_size: Some(std::collections::HashMap::from([
                    ("height".to_string(), 11_760),
                    ("width".to_string(), 11_760),
                ])),
                ..Default::default()
            },
            &rgba,
        ),
        (
            "bilinear_rgba8_12096_padded_resize",
            serde_json::json!({
                "model_type": "llava_next",
                "image_grid_pinpoints": [[12_096, 12_096]]
            }),
            PreProcessorConfig {
                resampling: Some(2),
                ..Default::default()
            },
            &rgba_rect,
        ),
    ];
    for (case_label, model, cfg, img) in &bilinear_cases {
        let metadata = ModelMetadata {
            model_id: "llava-next",
            tokenizer: &NoTokenizer,
            config: model,
        };
        let bilinear = ModelRegistry::new()
            .lookup(&metadata)
            .expect("llava_next spec")
            .vision_processor(model, cfg, Modality::Image)
            .expect("bilinear llava_next processor");
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        let (pre_res, pre_count) = counted(|| bilinear.preprocess(&[*img]));
        assert!(
            matches!(pre_res, Err(TransformError::ShapeError(_))),
            "{case_label}: preprocess expected ShapeError"
        );
        assert_eq!(
            pre_count.large, 0,
            "{case_label}: preprocess refusal allocated: {pre_count:?}"
        );
        assert_eq!(
            buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet(),
            0,
            "{case_label}: preprocess refusal left pooled bytes"
        );
        for dtype in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float16,
            EncoderDtype::Float32,
        ] {
            let (wire_res, wire_count) = counted(|| bilinear.preprocess_wire(&[*img], dtype));
            assert!(
                matches!(wire_res, Some(Err(TransformError::ShapeError(_)))),
                "{case_label} {dtype}: preprocess_wire expected ShapeError"
            );
            assert_eq!(
                wire_count.large, 0,
                "{case_label} {dtype}: preprocess_wire refusal allocated: {wire_count:?}"
            );
            assert_eq!(
                buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet(),
                0,
                "{case_label} {dtype}: preprocess_wire refusal left pooled bytes"
            );
        }
    }
}

#[test]
fn llava_next_overview_reuse_buffer_oom_behavior_by_dtype() {
    use llm_multimodal::vision::{LlavaNextProcessor, TransformError};

    let _window = window();
    assert_eq!(configure_parallelism(Parallelism::Inline), Ok(()));
    let processor = LlavaNextProcessor::default();
    let image = DynamicImage::ImageRgb8(RgbImage::from_fn(256, 256, |x, y| {
        image::Rgb([x as u8, y as u8, (x ^ y) as u8])
    }));
    let canvas_cap = buffer_pool::allocation_capacity(336 * 672 * 3);
    let overview_cap = buffer_pool::allocation_capacity(336 * 336 * 3);
    let mut checked = 0usize;
    for dtype in [
        EncoderDtype::BFloat16,
        EncoderDtype::Float16,
        EncoderDtype::Float32,
    ] {
        if llava_next_wire_large(dtype) != 4 {
            continue;
        }
        checked += 1;
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        let res = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    let _refuse = common::counting_alloc::refuse(canvas_cap);
                    processor.preprocess_wire(&[&image], dtype)
                })
                .join()
                .expect("the call's thread")
        });
        if dtype == EncoderDtype::BFloat16 {
            // The placed bfloat16 road writes overview tiles directly into the wire without
            // allocating the padded 336x672 RGB canvas; refusing the overview buffer still fails.
            assert!(
                matches!(res, Some(Ok(_))),
                "{dtype}: placed road must not allocate canvas_cap ({canvas_cap}), got {res:?}"
            );
            let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
            let ov_res = std::thread::scope(|scope| {
                scope
                    .spawn(|| {
                        let _refuse = common::counting_alloc::refuse(overview_cap);
                        processor.preprocess_wire(&[&image], dtype)
                    })
                    .join()
                    .expect("the call's thread")
            });
            assert!(
                matches!(
                    ov_res,
                    Some(Err(TransformError::ReserveRefused(ref msg)))
                        if msg.contains("cannot reserve LLaVA-NeXT overview:")
                ),
                "{dtype}: expected ReserveRefused for overview, got {ov_res:?}"
            );
        } else {
            assert!(
                matches!(
                    res,
                    Some(Err(TransformError::ReserveRefused(ref msg)))
                        if msg.contains("cannot reserve LLaVA-NeXT canvas:")
                ),
                "{dtype}: expected ReserveRefused for canvas, got {res:?}"
            );
        }
    }
    #[cfg(target_arch = "x86_64")]
    if matches!(row_path(), "avx2" | "avx512") {
        let want = if runtime_f16c_dispatch_active() { 3 } else { 2 };
        assert_eq!(checked, want, "expected direct float dtypes checked");
    }
    let _ = checked;
}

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

const LLAVA_WIRE_LARGE: Large = Large {
    x86_64: 3,
    other: 4,
};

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
        (
            EncoderDtype::Float16,
            if runtime_f16c_dispatch_active() { 1 } else { 2 },
        ),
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

fn runtime_f16c_dispatch_active() -> bool {
    #[cfg(all(
        target_arch = "x86_64",
        not(all(target_feature = "avx2", target_feature = "f16c"))
    ))]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("f16c")
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        not(all(target_feature = "avx2", target_feature = "f16c"))
    )))]
    {
        false
    }
}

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

    let mut dtypes = vec![EncoderDtype::BFloat16, EncoderDtype::Float32];
    if runtime_f16c_dispatch_active() {
        dtypes.push(EncoderDtype::Float16);
    } else {
        assert!(
            processor
                .preprocess_wire(&[&image], EncoderDtype::Float16)
                .is_none(),
            "1024x768 (float16): declined when runtime F16Formula is unavailable"
        );
    }
    for dtype in dtypes {
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        let (inputs, count) = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    counted(|| {
                        processor
                            .preprocess_wire(&[&image], dtype)
                            .expect("served float dtype returns Some")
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

    let f16_served = runtime_f16c_dispatch_active();
    let dtypes: &[EncoderDtype] = if f16_served {
        &[
            EncoderDtype::BFloat16,
            EncoderDtype::Float32,
            EncoderDtype::Float16,
        ]
    } else {
        &[EncoderDtype::BFloat16, EncoderDtype::Float32]
    };

    for (proc, side) in [
        (&unit_proc, 8u32),
        (&unit_proc, 17u32),
        (&default_proc, 32u32),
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

#[test]
fn small_write_u8_float16_wires_allocate_no_heap_table() {
    use llm_multimodal::vision::processors::{
        Glm53FlashProcessor, MiniMaxM3VisionProcessor, MuseSparkVisionProcessor, PixtralProcessor,
        Qwen2VLProcessor, Qwen3OmniVisionProcessor, Qwen3VLProcessor,
    };
    let _window = window();
    assert_eq!(configure_parallelism(Parallelism::Inline), Ok(()));
    let image = DynamicImage::ImageRgb8(RgbImage::new(32, 32));
    let procs: [(&str, Box<dyn VisionPreProcessor>); 7] = [
        ("pixtral", Box::new(PixtralProcessor::new())),
        ("minimax_m3", Box::new(MiniMaxM3VisionProcessor::default())),
        ("muse_spark", Box::new(MuseSparkVisionProcessor::new())),
        ("glm53_flash", Box::new(Glm53FlashProcessor::default())),
        ("qwen2_vl", Box::new(Qwen2VLProcessor::new())),
        ("qwen3_vl", Box::new(Qwen3VLProcessor::new())),
        ("qwen3_omni", Box::new(Qwen3OmniVisionProcessor::default())),
    ];
    for (name, proc) in procs {
        let inputs = proc.preprocess(&[&image]).expect("small image");
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        let (wire, count) = std::thread::scope(|s| {
            s.spawn(|| {
                counted(|| {
                    inputs
                        .encoder_input
                        .into_bytes_as(EncoderDtype::Float16)
                        .unwrap()
                })
            })
            .join()
            .expect("wire thread")
        });
        let wire_cap = wire.capacity();
        buffer_pool::recycle(wire);
        assert!(
            count.bytes < wire_cap + 1_536,
            "{name} write_u8 f16 allocated {} B for {wire_cap} B wire cap",
            count.bytes
        );
    }
}

#[test]
fn u8_into_bytes_as_uint8_moves_below_pool_floor_without_copy_or_retention() {
    use llm_multimodal::vision::processors::PixtralProcessor;
    let _window = window();
    assert_eq!(configure_parallelism(Parallelism::Inline), Ok(()));
    let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
    let raw: Vec<u8> = (0..256 * 256 * 3)
        .map(|i| ((i * 23 + 7) % 251) as u8)
        .collect();
    let image = DynamicImage::ImageRgb8(RgbImage::from_raw(256, 256, raw).expect("rgb"));
    let proc = PixtralProcessor::new();

    let warm = proc.preprocess(&[&image]).expect("warm pixtral");
    let expected = warm.encoder_input.write_as(EncoderDtype::Uint8);
    buffer_pool::recycle(
        warm.encoder_input
            .into_bytes_as(EncoderDtype::Uint8)
            .unwrap(),
    );

    let inputs = proc.preprocess(&[&image]).expect("pixtral 256");
    let (wire, count) = std::thread::scope(|s| {
        s.spawn(|| {
            counted(|| {
                inputs
                    .encoder_input
                    .into_bytes_as(EncoderDtype::Uint8)
                    .unwrap()
            })
        })
        .join()
        .expect("u8 wire thread")
    });
    assert_eq!(
        count.calls, 0,
        "u8->Uint8 must move without allocating: {count:?}"
    );
    assert_eq!(
        count.bytes, 0,
        "u8->Uint8 must move without allocating: {count:?}"
    );
    assert_eq!(wire.len(), 256 * 256 * 3);
    assert_eq!(wire.capacity(), 256 * 256 * 3);
    assert_eq!(wire, expected);
    buffer_pool::recycle(wire);
    assert_eq!(
        buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet(),
        0,
        "pool retained bytes below floor"
    );
}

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
        let mut dtypes = vec![EncoderDtype::BFloat16, EncoderDtype::Float32];
        if runtime_f16c_dispatch_active() {
            dtypes.push(EncoderDtype::Float16);
        } else {
            assert!(
                proc.preprocess_wire(&batch, EncoderDtype::Float16)
                    .is_none(),
                "{label} (float16): declined when runtime F16Formula is unavailable"
            );
        }
        // Smallest image plane across these cases is 16x16x3 = 768 B (1,536 B wire);
        // clean refusal bookkeeping allocates only the error string (< 512 B).
        const REFUSAL_MAX_BYTES: usize = 512;
        const _: () = assert!(REFUSAL_MAX_BYTES < 16 * 16 * 3);
        for dtype in dtypes {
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
            assert!(
                count.bytes <= REFUSAL_MAX_BYTES,
                "{label} ({dtype}): expected <= {REFUSAL_MAX_BYTES} B on refusal, got {count:?}"
            );
            assert_eq!(
                after,
                baseline,
                "{label} ({dtype}): leaked or recycled {} bytes",
                after.saturating_sub(baseline)
            );
        }
    }

    // Overflowing layout refusal (2x 1x1 with patch_size = 1<<30 -> 12 EiB f16/bf16 wire)
    // must return ReserveRefused before resizing or reserving any buffer.
    if runtime_f16c_dispatch_active() {
        let huge_cfg = PreProcessorConfig {
            patch_size: Some(PatchSize {
                height: Some(1 << 30),
                width: Some(1 << 30),
            }),
            ..Default::default()
        };
        let huge_proc = PixtralProcessor::from_preprocessor_config(&huge_cfg);
        let one = DynamicImage::ImageRgb8(RgbImage::new(1, 1));
        let (err, count) = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    counted(|| {
                        huge_proc
                            .preprocess_wire(&[&one, &one], EncoderDtype::Float16)
                            .expect("overflowing f16 returns Some")
                            .expect_err("overflowing f16 refuses")
                    })
                })
                .join()
                .expect("overflow thread")
        });
        assert!(
            matches!(err, TransformError::ReserveRefused(_)),
            "expected ReserveRefused, got {err:?}"
        );
        assert_eq!(count.large, 0, "overflow refusal: {count:?}");
        assert!(
            count.bytes <= 512,
            "overflow refusal allocated {} B (> 512 B)",
            count.bytes
        );
    }
}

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
    let gray = DynamicImage::ImageLuma8(image::GrayImage::new(2048, 1536));
    let rgb_bytes = 2048 * 1536 * 3;
    let mut dtypes = vec![EncoderDtype::BFloat16, EncoderDtype::Float32];
    if runtime_f16c_dispatch_active() {
        dtypes.push(EncoderDtype::Float16);
    }
    for dtype in dtypes {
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
    let mut cases = vec![
        (160u32, 128u32, EncoderDtype::BFloat16),
        (160, 128, EncoderDtype::Float32),
        (256, 160, EncoderDtype::BFloat16),
    ];
    if runtime_f16c_dispatch_active() {
        cases.push((128, 64, EncoderDtype::Float16));
        cases.push((160, 128, EncoderDtype::Float16));
        cases.push((256, 160, EncoderDtype::Float16));
    }
    for (w, h, dtype) in cases {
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
        let mut dtypes = vec![EncoderDtype::BFloat16, EncoderDtype::Float32];
        if runtime_f16c_dispatch_active() {
            dtypes.push(EncoderDtype::Float16);
        }
        for dtype in dtypes {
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

fn trim_pool() -> usize {
    buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet()
}

#[test]
fn clip_resize_scratch_reuses_frame_and_band_buffers_across_video_families() {
    use llm_multimodal::vision::processors::{
        Gemma4Processor, MiniMaxM3VisionProcessor, MuseSparkVisionProcessor, Qwen3VLProcessor,
    };

    const POOL2_CHILD: &str = "SMG_CLIP_SCRATCH_POOL2_CHILD";
    if let Some(completed) = std::env::var_os(POOL2_CHILD) {
        let qwen =
            Qwen3VLProcessor::from_config_for(&PreProcessorConfig::default(), Modality::Video);
        assert_eq!(
            configure_parallelism(Parallelism::Pool(std::num::NonZeroUsize::new(2).unwrap())),
            Ok(()),
        );
        let _ = trim_pool();
        let big_raw: Vec<u8> = (0..1030_usize * 780 * 3).map(|i| (i % 251) as u8).collect();
        let big_f = RgbFrameRef {
            width: 1030,
            height: 780,
            data: &big_raw,
        };
        let clip = VideoClipOptions::sampled_at(2.0);
        let warm = qwen
            .preprocess_video_rgb(&[big_f, big_f], &clip)
            .expect("pool2 warm");
        drop(warm);
        let _ = trim_pool();
        let (out, count) = counted(|| {
            qwen.preprocess_video_rgb(&[big_f, big_f], &clip)
                .expect("pool2")
        });
        let leaked = trim_pool();
        assert_eq!(
            leaked, 0,
            "split ClipResizeScratch left {leaked} B in buffer_pool"
        );
        if cfg!(target_arch = "x86_64") {
            let frame_bytes = 1024 * 768 * 3;
            let slots_and_out = 2 * frame_bytes + buffer_pool::allocation_capacity(2 * frame_bytes);
            assert_eq!(out.item_sizes, vec![(1030, 780)]);
            assert!(
                count.bytes < slots_and_out + 256 * 1024,
                "expected split Pool(2) resize to keep ClipResizeScratch::mid off the calling \
                 thread, got {} B (slots+out={slots_and_out})",
                count.bytes
            );
        }
        drop(out);
        let _ = trim_pool();
        std::fs::write(&completed, b"ok").expect("record child completion");
        return;
    }

    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let _ = trim_pool();

    // (330, 250) resizes both width and height on every video family so BandedPasses::rows runs.
    let (w, h) = (330_u32, 250_u32);
    let raw_frames: Vec<Vec<u8>> = (0..8_usize)
        .map(|k| {
            (0..w as usize * h as usize * 3)
                .map(|i| ((i * 31 + k * 73 + 7) % 251) as u8)
                .collect()
        })
        .collect();
    let frames: Vec<RgbFrameRef<'_>> = raw_frames
        .iter()
        .map(|data| RgbFrameRef {
            width: w,
            height: h,
            data,
        })
        .collect();
    let dyn_frames: Vec<DynamicImage> = raw_frames
        .iter()
        .map(|data| DynamicImage::ImageRgb8(RgbImage::from_raw(w, h, data.clone()).expect("rgb")))
        .collect();
    let clip = VideoClipOptions::sampled_at(2.0);
    let two = &frames[..2];
    let eight = &frames[..8];
    let warm_pair = |run: &dyn Fn(&[RgbFrameRef<'_>])| {
        run(two);
        run(eight);
        let _ = buffer_pool::trim_if_quiet();
        run(two);
        run(eight);
        let _ = trim_pool();
    };

    let qwen = Qwen3VLProcessor::from_config_for(&PreProcessorConfig::default(), Modality::Video);
    let run_qwen = |fs: &[RgbFrameRef<'_>]| {
        qwen.preprocess_video_rgb(fs, &clip)
            .expect("qwen")
            .encoder_input
            .into_bytes_as(EncoderDtype::BFloat16)
            .expect("qwen bf16")
    };
    warm_pair(&|fs| {
        let _ = run_qwen(fs);
    });
    let (_, c2) = counted(|| run_qwen(two));
    let _ = trim_pool();
    let (q8, c8) = counted(|| run_qwen(eight));
    let q8_ref = qwen
        .preprocess_video(&dyn_frames, &clip)
        .expect("qwen dyn 8f")
        .encoder_input
        .into_bytes_as(EncoderDtype::BFloat16)
        .expect("qwen dyn 8f bf16");
    assert_eq!(q8, q8_ref, "qwen3_vl 8-distinct-frame byte parity");

    let registry = ModelRegistry::new();
    let q3o_cfg = serde_json::json!({ "model_type": "qwen3_omni_moe" });
    let q3o_meta = ModelMetadata {
        model_id: "qwen3-omni",
        tokenizer: &NoTokenizer,
        config: &q3o_cfg,
    };
    let q3o = registry
        .lookup(&q3o_meta)
        .expect("qwen3_omni spec")
        .vision_processor(&q3o_cfg, &PreProcessorConfig::default(), Modality::Video)
        .expect("qwen3_omni video");
    let q3o_rgb = q3o
        .preprocess_video_rgb(eight, &clip)
        .expect("q3o rgb 8f")
        .encoder_input
        .into_bytes_as(EncoderDtype::BFloat16)
        .expect("q3o rgb bf16");
    let q3o_ref = q3o
        .preprocess_video(&dyn_frames, &clip)
        .expect("q3o dyn 8f")
        .encoder_input
        .into_bytes_as(EncoderDtype::BFloat16)
        .expect("q3o dyn bf16");
    assert_eq!(q3o_rgb, q3o_ref, "qwen3_omni 8-distinct-frame byte parity");

    let mm3 = MiniMaxM3VisionProcessor::from_preprocessor_config(&PreProcessorConfig::default())
        .expect("minimax_m3");
    let mm3_rgb = mm3
        .preprocess_video_rgb(eight, &clip)
        .expect("mm3 rgb 8f")
        .encoder_input
        .into_bytes_as(EncoderDtype::BFloat16)
        .expect("mm3 rgb bf16");
    let mm3_ref = mm3
        .preprocess_video(&dyn_frames, &clip)
        .expect("mm3 dyn 8f")
        .encoder_input
        .into_bytes_as(EncoderDtype::BFloat16)
        .expect("mm3 dyn bf16");
    assert_eq!(mm3_rgb, mm3_ref, "minimax_m3 8-distinct-frame byte parity");

    let gemma = Gemma4Processor::from_config_for(&PreProcessorConfig::default(), Modality::Video)
        .expect("gemma4 video");
    let run_gemma = |fs: &[RgbFrameRef<'_>]| {
        gemma
            .preprocess_video_rgb(fs, &clip)
            .expect("gemma")
            .encoder_input
            .into_bytes_as(EncoderDtype::Float32)
            .expect("gemma f32")
    };
    warm_pair(&|fs| {
        let _ = run_gemma(fs);
    });
    let (_, g2) = counted(|| run_gemma(two));
    let _ = trim_pool();
    let (gb8, g8) = counted(|| run_gemma(eight));
    let g8_ref = gemma
        .preprocess_video(&dyn_frames, &clip)
        .expect("gemma dyn 8f")
        .encoder_input
        .into_bytes_as(EncoderDtype::Float32)
        .expect("gemma dyn 8f f32");
    assert_eq!(gb8, g8_ref, "gemma4 8-distinct-frame byte parity");

    let muse = MuseSparkVisionProcessor::new();
    let run_muse = |fs: &[RgbFrameRef<'_>]| {
        muse.preprocess_video_rgb(fs, &clip)
            .expect("muse")
            .encoder_input
            .into_bytes_as(EncoderDtype::BFloat16)
            .expect("muse bf16")
    };
    warm_pair(&|fs| {
        let _ = run_muse(fs);
    });
    let (_, m2) = counted(|| run_muse(two));
    let _ = trim_pool();
    let (mb8, m8) = counted(|| run_muse(eight));
    let m8_ref = muse
        .preprocess_video(&dyn_frames, &clip)
        .expect("muse dyn 8f")
        .encoder_input
        .into_bytes_as(EncoderDtype::BFloat16)
        .expect("muse dyn 8f bf16");
    assert_eq!(mb8, m8_ref, "muse_spark 8-distinct-frame byte parity");

    // Non-x86 builds return None from ClipBicubic::torch_aa* and resize per frame.
    #[cfg(target_arch = "x86_64")]
    {
        use common::counting_alloc::HELD_BYTES;

        // WidthPass::Portable allocates no per-frame width scratch, so 6 extra frames cost 6 fewer calls.
        let (q_delta, g_delta, m_delta) = match row_path() {
            "avx512" | "avx2" => (15, 12, 15),
            "portable" => (9, 6, 9),
            other => panic!("unexpected x86_64 row_path: {other}"),
        };
        assert_eq!(
            c8.large, c2.large,
            "qwen3_vl 8f large allocs grew: 2f={c2:?} 8f={c8:?}"
        );
        assert_eq!(
            c8.calls,
            c2.calls + q_delta,
            "qwen3_vl 8f alloc calls mismatch ({}): 2f={c2:?} 8f={c8:?}",
            row_path()
        );
        assert_eq!(
            g8.large, g2.large,
            "gemma4 8f large allocs grew: 2f={g2:?} 8f={g8:?}"
        );
        assert_eq!(
            g8.calls,
            g2.calls + g_delta,
            "gemma4 8f alloc calls mismatch ({}): 2f={g2:?} 8f={g8:?}",
            row_path()
        );
        assert_eq!(
            m8.large, m2.large,
            "muse_spark 8f large allocs grew: 2f={m2:?} 8f={m8:?}"
        );
        assert_eq!(
            m8.calls,
            m2.calls + m_delta,
            "muse_spark 8f alloc calls mismatch ({}): 2f={m2:?} 8f={m8:?}",
            row_path()
        );

        // Pin ReserveRefused propagation on the exact resized-frame slot size across all three families.
        let big_raw: Vec<u8> = (0..650_usize * 500 * 3).map(|i| (i % 251) as u8).collect();
        let big_f = RgbFrameRef {
            width: 650,
            height: 500,
            data: &big_raw,
        };
        let big_two = [big_f, big_f];
        let slot_size = |work: &dyn Fn()| -> usize {
            let rec = common::counting_alloc::record();
            work();
            drop(rec);
            let (sizes, total) = common::counting_alloc::recorded();
            sizes[..total]
                .iter()
                .copied()
                .find(|&sz| sz > 0 && sz % 3 == 0)
                .unwrap_or_else(|| panic!("no 3-byte-aligned large slot in {:?}", &sizes[..total]))
        };
        let q_slot = slot_size(&|| {
            let _ = qwen
                .preprocess_video_rgb(&big_two, &clip)
                .expect("qwen slot");
        });
        let g_slot = slot_size(&|| {
            let _ = gemma
                .preprocess_video_rgb(&big_two, &clip)
                .expect("gemma slot");
        });
        let m_slot = slot_size(&|| {
            let _ = muse
                .preprocess_video_rgb(&big_two, &clip)
                .expect("muse slot");
        });
        // Expected resized RGB frame bytes (target_w * target_h * 3) at 650x500 for each family.
        let expected_q_slot = 640 * 512 * 3;
        let expected_g_slot = 432 * 336 * 3;
        let expected_m_slot = 364 * 280 * 3;
        assert_eq!(
            q_slot, expected_q_slot,
            "qwen slot must match resized frame bytes"
        );
        assert_eq!(
            g_slot, expected_g_slot,
            "gemma slot must match resized frame bytes"
        );
        assert_eq!(
            m_slot, expected_m_slot,
            "muse slot must match resized frame bytes"
        );
        for (name, slot, want_text, res) in [
            (
                "qwen",
                q_slot,
                "cannot reserve qwen3-vl resized video frame (640x512)",
                {
                    let _r = common::counting_alloc::refuse(q_slot);
                    qwen.preprocess_video_rgb(&big_two, &clip)
                },
            ),
            ("gemma", g_slot, "Gemma 4 resized frame (432x336)", {
                let _r = common::counting_alloc::refuse(g_slot);
                gemma.preprocess_video_rgb(&big_two, &clip)
            }),
            ("muse", m_slot, "cannot reserve Muse Spark resized frame", {
                let _r = common::counting_alloc::refuse(m_slot);
                muse.preprocess_video_rgb(&big_two, &clip)
            }),
        ] {
            match res {
                Err(TransformError::ReserveRefused(msg)) => assert!(
                    msg.contains(want_text),
                    "{name} slot={slot}: expected '{want_text}' in ReserveRefused, got {msg:?}"
                ),
                other => {
                    panic!("{name} slot={slot}: OOM must return ReserveRefused, got {other:?}")
                }
            }
        }

        // Verify ClipResizeScratch retains 0 B in buffer_pool (while outputs are live) or on heap.
        let _ = trim_pool();
        let [held_before, _] = HELD_BYTES.get();
        let procs: [(&str, &dyn VisionPreProcessor); 3] =
            [("qwen", &qwen), ("gemma", &gemma), ("muse", &muse)];
        for (name, proc) in procs {
            let out = proc
                .preprocess_video_rgb(&big_two, &clip)
                .unwrap_or_else(|e| panic!("{name} retain: {e}"));
            let leaked = trim_pool();
            assert_eq!(leaked, 0, "{name} scratch left {leaked} B in buffer_pool");
            drop(out);
            let _ = trim_pool();
        }
        let [held_after, _] = HELD_BYTES.get();
        assert_eq!(
            held_after,
            held_before,
            "clips retained {} B after drop and trim",
            held_after.saturating_sub(held_before)
        );
        let dir = tempfile::tempdir().expect("completion directory");
        let completed = dir.path().join("completed");
        let output = std::process::Command::new(std::env::current_exe().expect("test exe"))
            .args([
                "--exact",
                "clip_resize_scratch_reuses_frame_and_band_buffers_across_video_families",
                "--nocapture",
            ])
            .env(POOL2_CHILD, &completed)
            .output()
            .expect("run pool2 retention child");
        assert!(
            output.status.success(),
            "pool2 retention child failed ({}):\nstdout:\n{}\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        assert!(
            completed.is_file(),
            "pool2 retention child did not run the pinned test"
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (c2, c8, g2, g8, m2, m8);
}

#[test]
fn qwen_mixed_resolution_video_drops_unused_scratch_slots_before_fallback() {
    use common::counting_alloc::HELD_BYTES;
    use llm_multimodal::vision::processors::Qwen3VLProcessor;

    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let _ = trim_pool();

    // Two distinct source sizes (1025x1024 and 1026x1024) that both target 1024x1024 (3 MiB/slot).
    let (wa, wb, h) = (1025_u32, 1026_u32, 1024_u32);
    let raw_a: Vec<u8> = (0..wa as usize * h as usize * 3)
        .map(|i| ((i * 29 + 11) % 251) as u8)
        .collect();
    let raw_b: Vec<u8> = (0..wb as usize * h as usize * 3)
        .map(|i| ((i * 43 + 17) % 251) as u8)
        .collect();
    let fa = RgbFrameRef {
        width: wa,
        height: h,
        data: &raw_a,
    };
    let fb = RgbFrameRef {
        width: wb,
        height: h,
        data: &raw_b,
    };
    let dyn_a = DynamicImage::ImageRgb8(RgbImage::from_raw(wa, h, raw_a.clone()).expect("a"));
    let dyn_b = DynamicImage::ImageRgb8(RgbImage::from_raw(wb, h, raw_b.clone()).expect("b"));
    let clip = VideoClipOptions::sampled_at(2.0);
    let qwen = Qwen3VLProcessor::from_config_for(&PreProcessorConfig::default(), Modality::Video);
    let slot_bytes = 1024_usize * 1024 * 3;

    for (name, rgb_frames, dyn_frames, out_class) in [
        (
            "aba",
            vec![fa, fb, fa],
            vec![dyn_a.clone(), dyn_b.clone(), dyn_a.clone()],
            16 * 1024 * 1024,
        ),
        (
            "aabb",
            vec![fa, fa, fb, fb],
            vec![dyn_a.clone(), dyn_a.clone(), dyn_b.clone(), dyn_b.clone()],
            16 * 1024 * 1024,
        ),
        (
            "aaab",
            vec![fa, fa, fa, fb],
            vec![dyn_a.clone(), dyn_a.clone(), dyn_a, dyn_b],
            16 * 1024 * 1024,
        ),
    ] {
        // Warm KEPT_KERNELS and drain buffer_pool so peak_delta measures output + resized frame storage.
        drop(qwen.preprocess_video_rgb(&rgb_frames, &clip).expect("warm"));
        let _ = trim_pool();
        let [base, _] = HELD_BYTES.get();
        HELD_BYTES.set([base, base]);
        let got = qwen.preprocess_video_rgb(&rgb_frames, &clip).expect(name);
        let [_, peak] = HELD_BYTES.get();
        let peak_delta = peak.saturating_sub(base);
        let got_bytes = got
            .encoder_input
            .into_bytes_as(EncoderDtype::BFloat16)
            .expect("bf16");
        let ref_bytes = qwen
            .preprocess_video(&dyn_frames, &clip)
            .expect("ref")
            .encoder_input
            .into_bytes_as(EncoderDtype::BFloat16)
            .expect("ref bf16");
        assert_eq!(got_bytes, ref_bytes, "{name} mixed-size byte parity");
        // Without dropping unused slots before fallback, [A,A,B,B] holds 4 slots (12 MiB); with drop, <= 2 slots (6 MiB).
        let cap_bytes = out_class + 2 * slot_bytes + 1024 * 1024;
        assert!(
            peak_delta <= cap_bytes,
            "{name} peak_delta={peak_delta} B exceeded 2-slot bound {cap_bytes} B (slot={slot_bytes})"
        );
        let _ = trim_pool();
    }

    // One group [A, B] resizing both axes, so the clip's `mid` is live when B falls back.
    let h2 = 1025_u32;
    let raw_a2: Vec<u8> = (0..wa as usize * h2 as usize * 3)
        .map(|i| ((i * 19 + 5) % 251) as u8)
        .collect();
    let raw_b2: Vec<u8> = (0..wb as usize * h2 as usize * 3)
        .map(|i| ((i * 37 + 13) % 251) as u8)
        .collect();
    let ab2 = [
        RgbFrameRef {
            width: wa,
            height: h2,
            data: &raw_a2,
        },
        RgbFrameRef {
            width: wb,
            height: h2,
            data: &raw_b2,
        },
    ];
    drop(qwen.preprocess_video_rgb(&ab2, &clip).expect("warm ab2"));
    let _ = trim_pool();
    let [base2, _] = HELD_BYTES.get();
    HELD_BYTES.set([base2, base2]);
    let got2 = qwen.preprocess_video_rgb(&ab2, &clip).expect("ab2");
    let [_, peak2] = HELD_BYTES.get();
    let peak_ab2 = peak2.saturating_sub(base2);
    drop(got2);
    let _ = trim_pool();
    // The cap allows one resize band besides the two frames; a `mid` kept through B's fallback
    // would add a second. Off x86-64 there is no clip kernel, and each frame's resize allocates
    // a full `out_w * in_h * 3` intermediate instead.
    let mid_slack = if cfg!(target_arch = "x86_64") {
        1_600_000
    } else {
        1024 * 1025 * 3 + 512 * 1024
    };
    let cap_ab2 = 8 * 1024 * 1024 + 2 * slot_bytes + mid_slack;
    assert!(
        peak_ab2 <= cap_ab2,
        "ab_both_axes peak_delta={peak_ab2} B exceeded single-mid bound {cap_ab2} B"
    );
}

#[test]
fn clip_resize_wrapping_and_ragged_video_refuse_before_scratch_allocation() {
    use llm_multimodal::vision::processors::{Gemma4Processor, Qwen3VLProcessor};

    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();

    let registry = ModelRegistry::new();
    let muse_model_cfg = serde_json::json!({
        "architectures": ["MuseSparkForConditionalGeneration"],
    });
    let muse_meta = ModelMetadata {
        model_id: "muse-spark",
        tokenizer: &NoTokenizer,
        config: &muse_model_cfg,
    };
    let muse_spec = registry.lookup(&muse_meta).expect("muse_spark spec");

    let clip = VideoClipOptions::sampled_at(2.0);
    let wrapping: [(u32, u32, Vec<u8>); 3] = [
        (3_070_130_189, 2_002_818_875, vec![1_u8; 509]),
        (65_536, 65_536, Vec::new()),
        (37_838, 37_838, vec![2_u8; 175_436]),
    ];
    for do_resize in [true, false] {
        let cfg = PreProcessorConfig {
            do_resize: Some(do_resize),
            ..PreProcessorConfig::default()
        };
        let qwen = Qwen3VLProcessor::from_config_for(&cfg, Modality::Video);
        let gemma = Gemma4Processor::from_config_for(&cfg, Modality::Video).expect("gemma4");
        let muse = muse_spec
            .vision_processor(&muse_model_cfg, &cfg, Modality::Video)
            .expect("muse_spark video");
        // Warm Gemma 4's two-frame output buffer once because Gemma 4 reserves batch output before
        // preflight_layouts.
        let ok_g = vec![7_u8; 48 * 48 * 3];
        let ok_f = RgbFrameRef {
            width: 48,
            height: 48,
            data: &ok_g,
        };
        if let Ok(w_out) = gemma.preprocess_video_rgb(&[ok_f, ok_f], &clip) {
            drop(w_out.encoder_input.into_bytes_as(EncoderDtype::Float32));
        }
        let dummy = RgbFrameRef {
            width: 3_070_130_189,
            height: 2_002_818_875,
            data: &wrapping[0].2,
        };
        let _ = qwen.preprocess_video_rgb(&[dummy, dummy], &clip);
        let _ = gemma.preprocess_video_rgb(&[dummy, dummy], &clip);
        let _ = muse.preprocess_video_rgb(&[dummy, dummy], &clip);

        for (w, h, buf) in &wrapping {
            let bad = RgbFrameRef {
                width: *w,
                height: *h,
                data: buf,
            };
            for (name, res, count) in [
                ("qwen", {
                    let (r, c) = counted(|| qwen.preprocess_video_rgb(&[bad, bad], &clip));
                    (r.err(), c)
                }),
                ("gemma", {
                    let (r, c) = counted(|| gemma.preprocess_video_rgb(&[bad, bad], &clip));
                    (r.err(), c)
                }),
                ("muse", {
                    let (r, c) = counted(|| muse.preprocess_video_rgb(&[bad, bad], &clip));
                    (r.err(), c)
                }),
            ]
            .map(|(n, (r, c))| (n, r, c))
            {
                assert!(
                    matches!(
                        res,
                        Some(TransformError::ShapeError(_) | TransformError::InvalidShape { .. })
                    ),
                    "{name} do_resize={do_resize} {w}x{h}: unexpected {res:?}"
                );
                assert_eq!(
                    count.large, 0,
                    "{name} do_resize={do_resize} {w}x{h}: allocated large buffer"
                );
                assert!(
                    count.bytes < 512,
                    "{name} do_resize={do_resize} {w}x{h}: allocated {} B (>= 512 B)",
                    count.bytes
                );
            }
        }
        let short_buf = vec![3_u8; 48 * 48 * 3 - 3];
        let short_f = RgbFrameRef {
            width: 48,
            height: 48,
            data: &short_buf,
        };
        let (q_res, q_cnt) = counted(|| qwen.preprocess_video_rgb(&[ok_f, short_f], &clip));
        assert!(
            matches!(q_res, Err(TransformError::InvalidShape { .. })),
            "qwen do_resize={do_resize} short frame: unexpected {q_res:?}"
        );
        assert_eq!(
            q_cnt.large, 0,
            "qwen do_resize={do_resize} short frame: allocated large buffer"
        );
        let (g_res, g_cnt) = counted(|| gemma.preprocess_video_rgb(&[ok_f, short_f], &clip));
        assert!(
            matches!(g_res, Err(TransformError::ShapeError(_))),
            "gemma do_resize={do_resize} short frame: unexpected {g_res:?}"
        );
        assert_eq!(
            g_cnt.large, 0,
            "gemma do_resize={do_resize} short frame: allocated large buffer"
        );
        let (m_res, m_cnt) = counted(|| muse.preprocess_video_rgb(&[ok_f, short_f], &clip));
        assert!(
            matches!(m_res, Err(TransformError::ShapeError(_))),
            "muse do_resize={do_resize} short frame: unexpected {m_res:?}"
        );
        assert_eq!(
            m_cnt.large, 0,
            "muse do_resize={do_resize} short frame: allocated large buffer"
        );
    }
}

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

    let spacer = DynamicImage::ImageRgb8(RgbImage::from_raw(28, 28, vec![7; 28 * 28 * 3]).unwrap());
    let aba_refs = [&images[0], &spacer, &images[1]];
    let aba_allocs = count_frame_allocs(&|| {
        processor
            .preprocess(&aba_refs)
            .expect("default [A, B, A] batch succeeds");
    });
    assert_eq!(
        aba_allocs, 2,
        "[A, B, A] must allocate exactly 2 frame-sized buffers (leading A, trailing A)"
    );

    let refuse_first = common::counting_alloc::refuse(frame_bytes);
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
    let one_frame_err = processor
        .preprocess_video_rgb(&rgb_frames[..1], &clip)
        .expect_err("refused resized frame buffer must fail a one-frame clip");
    assert!(
        matches!(one_frame_err, TransformError::ReserveRefused(ref m) if m.contains("resized frame")),
        "one-frame clip OOM must name resized frame, got {one_frame_err:?}"
    );
    drop(refuse_first);

    let _refuse_trailing = common::counting_alloc::refuse_nth(frame_bytes, 2);
    let aba_err = processor
        .preprocess(&aba_refs)
        .expect_err("refused trailing resized frame buffer must fail non-adjacent [A, B, A]");
    assert!(
        matches!(aba_err, TransformError::ReserveRefused(ref m) if m.contains("resized frame")),
        "[A, B, A] trailing frame OOM must name resized frame, got {aba_err:?}"
    );
}

/// Invalid Muse Spark clips refuse before allocating strip or output buffers.
#[test]
fn muse_spark_invalid_clips_refuse_without_large_allocations() {
    use std::process::Command;

    use llm_multimodal::audio::{DecodedAudio, MuseSparkAudioProcessor};

    const CHILD: &str = "SMG_MUSE_SPARK_ALLOC_PIN_CHILD";
    const PINNED_CAP_BYTES: usize = 1024 * 1024;
    let Some(completed) = std::env::var_os(CHILD) else {
        // Pin SMG_AUDIO_MAX_DECODED_BYTES in a child process so host env values
        // neither allow the over-cap clip nor preempt the kernel-size refusals.
        let dir = tempfile::tempdir().expect("completion directory");
        let completed = dir.path().join("completed");
        let output = Command::new(std::env::current_exe().expect("test binary"))
            .args([
                "--exact",
                "muse_spark_invalid_clips_refuse_without_large_allocations",
                "--nocapture",
            ])
            .env(CHILD, &completed)
            .env("SMG_AUDIO_MAX_DECODED_BYTES", PINNED_CAP_BYTES.to_string())
            .output()
            .expect("run muse_spark refusal pin child");
        assert!(
            output.status.success(),
            "muse_spark refusal child failed ({}):\nstdout:\n{}\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        assert!(
            completed.is_file(),
            "muse_spark refusal child did not run the pinned test"
        );
        return;
    };

    let processor = MuseSparkAudioProcessor::default();
    // 1,610 samples at 161 Hz resample to 240,000 f32s (960,000 B: >= LARGE, < 1 MiB cap)
    // and reach resample_kernel_size (kernel_len 175, 4,200,000 table values).
    let impractical_161 = DecodedAudio {
        samples: vec![0.0_f32; 1_610],
        sample_rate: 161,
    };
    // 48,000 samples at 23,999 Hz resample to 48,003 f32s (192,012 B < 1 MiB cap) and reach
    // resample_kernel_size with 3 blocks (72,011-i64 strip = 576,088 B >= LARGE).
    let impractical_23999 = DecodedAudio {
        samples: vec![0.0_f32; 48_000],
        sample_rate: 23_999,
    };
    // 40,000 samples at 1 kHz (1:24, 15 taps) reach ensure_resampled_within_cap with a
    // 32,782-i64 strip (262,256 B >= LARGE) and 960,000 outputs (3,840,000 B > 1 MiB cap).
    let over_cap = DecodedAudio {
        samples: vec![0.0_f32; 40_000],
        sample_rate: 1_000,
    };
    // 65,536 samples at 16 kHz (rejected by preprocess_decoded before resampling;
    // would also require a 32,782-i64 = 262,256 B strip and 393,216 B output).
    let mut nan_samples = vec![0.0_f32; 65_536];
    nan_samples[65_535] = f32::NAN;
    let nan_clip = DecodedAudio {
        samples: nan_samples,
        sample_rate: 16_000,
    };
    let zero_rate = DecodedAudio {
        samples: vec![0.1_f32; 16],
        sample_rate: 0,
    };
    let empty = DecodedAudio {
        samples: Vec::new(),
        sample_rate: 16_000,
    };
    // Exact minimum premature buffer sizes (from transforms.rs formulas) so each case's
    // byte allowance sits above clean refusal bookkeeping (31..256 B) and below the
    // smallest kernel, strip, or output buffer that premature work would allocate.
    const PHASE_SPAN_BYTES: usize = 8;
    // 1 kHz -> 24 kHz (1:24, width 7): 2,728 B taps + 192 B phases = 2,920 B.
    const OVER_CAP_KERNEL_BYTES: usize =
        (24 * (2 * 7) + 5) * size_of::<i64>() + 24 * PHASE_SPAN_BYTES;
    // 16 kHz -> 24 kHz (2:3, width 7): 376 B taps + 24 B phases = 400 B.
    const NAN_KERNEL_BYTES: usize = (3 * (2 * 7) + 5) * size_of::<i64>() + 3 * PHASE_SPAN_BYTES;
    // 161 Hz -> 24 kHz: 1,624-i64 strip = 12,992 B; 23,999 Hz -> 24 kHz: 48,003 f32 = 192,012 B.
    const IMPRACTICAL_161_STRIP_BYTES: usize = ((10 - 1) * 161 + (2 * 7 + 161)) * size_of::<i64>();
    const IMPRACTICAL_23999_OUT_BYTES: usize = 48_003 * size_of::<f32>();
    const REFUSAL_SIMPLE_LIMIT: usize = 512;
    const REFUSAL_IMPRACTICAL_LIMIT: usize = 1_024;
    const NAN_LIMIT: usize = NAN_KERNEL_BYTES - 1;
    const OVER_CAP_LIMIT: usize = OVER_CAP_KERNEL_BYTES / 2;
    const _: () = assert!(REFUSAL_IMPRACTICAL_LIMIT < IMPRACTICAL_161_STRIP_BYTES);
    const _: () = assert!(REFUSAL_IMPRACTICAL_LIMIT < IMPRACTICAL_23999_OUT_BYTES);
    const _: () = assert!(NAN_LIMIT < NAN_KERNEL_BYTES);
    const _: () = assert!(OVER_CAP_LIMIT < OVER_CAP_KERNEL_BYTES);

    let cases: [(&str, Vec<DecodedAudio>, &str, usize); 6] = [
        (
            "zero_rate",
            vec![zero_rate],
            "no sample rate",
            REFUSAL_SIMPLE_LIMIT,
        ),
        ("empty", vec![empty], "no samples", REFUSAL_SIMPLE_LIMIT),
        ("nan", vec![nan_clip], "non-finite", NAN_LIMIT),
        ("over_cap", vec![over_cap], "decoded", OVER_CAP_LIMIT),
        (
            "impractical_161hz",
            vec![impractical_161],
            "practical size",
            REFUSAL_IMPRACTICAL_LIMIT,
        ),
        (
            "impractical_23999hz",
            vec![impractical_23999],
            "practical size",
            REFUSAL_IMPRACTICAL_LIMIT,
        ),
    ];

    for (label, batch, want_needle, max_bytes) in cases {
        let (result, count) = std::thread::scope(|scope| {
            scope
                .spawn(|| counted(|| processor.preprocess_decoded(&batch)))
                .join()
                .expect("muse_spark refusal thread")
        });
        let err = result.expect_err("invalid clip must refuse");
        match want_needle {
            "decoded" => assert!(
                matches!(
                    err,
                    TransformError::DecodedTooLarge { limit, .. } if limit == PINNED_CAP_BYTES
                ),
                "{label}: expected DecodedTooLarge with limit {PINNED_CAP_BYTES}, got {err}"
            ),
            needle => assert!(
                matches!(&err, TransformError::ShapeError(msg) if msg.contains(needle)),
                "{label}: expected ShapeError containing {needle:?}, got {err}"
            ),
        }
        assert_eq!(
            count.large, 0,
            "{label}: expected 0 large allocations before refusal, got {count:?}"
        );
        assert!(
            count.bytes <= max_bytes,
            "{label}: expected <= {max_bytes} B allocated before refusal, got {count:?}"
        );
    }

    std::fs::write(&completed, b"ok").expect("record child completion");
}

/// Uncompressed baseline RGB8 TIFF decodes straight into the warm byte pool with zero large
/// allocations inside `TiffDecoder`.
#[test]
fn plain_tiff_decode_reuses_pooled_buffer_without_zeroed_decoder_copy() {
    use image::{codecs::tiff::TiffEncoder, ImageEncoder as _};

    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();

    // 320x320 RGB8 = 307,200 B (the pool's 512 KiB class).
    let (w, h) = (320_u32, 320_u32);
    let raw: Vec<u8> = (0..(w as usize) * (h as usize) * 3)
        .map(|i| ((i * 23 + 5) % 251) as u8)
        .collect();
    let mut cur = Cursor::new(Vec::new());
    TiffEncoder::new(&mut cur)
        .write_image(&raw, w, h, image::ExtendedColorType::Rgb8)
        .expect("encode RGB8 TIFF");
    let encoded = Bytes::from(cur.into_inner());
    let make_frame = || {
        Arc::new(ImageFrame::encoded(
            encoded.clone(),
            ImageDetail::Auto,
            ImageSource::InlineBytes,
            String::new(),
            ImageSize::new(w, h),
            None,
        ))
    };

    // Warm the pool once so the 512 KiB class holds a recycled buffer.
    let warm = make_frame();
    ImageFrame::decode_all(std::slice::from_ref(&warm)).expect("warm decode");
    let warm_ptr = warm.image().expect("warm pixels").as_bytes().as_ptr() as usize;
    drop(warm);

    let second = make_frame();
    let (res, count) = counted(|| ImageFrame::decode_all(std::slice::from_ref(&second)));
    res.expect("second decode");
    let second_img = second.image().expect("second pixels");
    assert_eq!(second_img.as_bytes(), raw.as_slice(), "pixel parity");
    assert_eq!(
        second_img.as_bytes().as_ptr() as usize,
        warm_ptr,
        "second decode must reuse the warm pooled buffer"
    );
    assert_eq!(
        count.large, 0,
        "plain TIFF must not allocate a large buffer inside TiffDecoder: {count:?}"
    );
    assert!(
        count.bytes < raw.len(),
        "warm plain TIFF allocated {} B (>= {} B pixel buffer): {count:?}",
        count.bytes,
        raw.len()
    );
}

/// Hostile huge (`65535x65535`) and wrapping (`u32::MAX x 2`) TIFF headers are refused by the
/// allocation limit before taking any pool buffer.
#[test]
fn huge_and_wrapping_tiff_headers_refuse_before_pool_allocation() {
    let _window = window();
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();

    let make_bomb = |w: u32, h: u32| -> Bytes {
        let mut out = Vec::new();
        out.extend_from_slice(b"II");
        out.extend_from_slice(&42_u16.to_le_bytes());
        out.extend_from_slice(&8_u32.to_le_bytes());
        let data_start = 8 + 2 + 10 * 12 + 4;
        let entries: [(u16, u16, u32, u32); 10] = [
            (256, 4, 1, w),
            (257, 4, 1, h),
            (258, 3, 3, data_start as u32),
            (259, 3, 1, 1),
            (262, 3, 1, 2),
            (273, 4, 1, (data_start + 6) as u32),
            (277, 3, 1, 3),
            (278, 4, 1, h),
            (279, 4, 1, 12),
            (284, 3, 1, 1),
        ];
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for (tag, ty, cnt, val) in entries {
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(&cnt.to_le_bytes());
            out.extend_from_slice(&val.to_le_bytes());
        }
        out.extend_from_slice(&0_u32.to_le_bytes());
        for _ in 0..3 {
            out.extend_from_slice(&8_u16.to_le_bytes());
        }
        out.extend_from_slice(&[0_u8; 12]);
        Bytes::from(out)
    };

    for (label, w, h) in [
        ("bomb_65535", 65_535_u32, 65_535_u32),
        ("wrap_u32max", u32::MAX, 2),
    ] {
        let frame = Arc::new(ImageFrame::encoded(
            make_bomb(w, h),
            ImageDetail::Auto,
            ImageSource::InlineBytes,
            String::new(),
            ImageSize::new(w, h),
            None,
        ));
        let (res, count) = counted(|| ImageFrame::decode_all(std::slice::from_ref(&frame)));
        assert!(res.is_err(), "{label}: expected refusal");
        assert_eq!(
            count.large, 0,
            "{label}: refused TIFF took a large buffer: {count:?}"
        );
        assert!(
            count.bytes < 4_096,
            "{label}: refused TIFF allocated {} B before limit check: {count:?}",
            count.bytes
        );
    }
}
