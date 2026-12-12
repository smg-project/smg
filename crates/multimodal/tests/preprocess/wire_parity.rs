//! The one-pass wire write against the two-pass path over the crate's image
//! fixtures: the same bytes, byte for byte, for every image, pixel-byte
//! processor and wire dtype. `--nocapture` prints each wire's digest, for a
//! comparison across builds.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};

use image::{DynamicImage, GrayImage, Luma, Rgb, RgbImage};
use llm_multimodal::{
    encoder_inputs::{EncoderDtype, EncoderInput},
    vision::{
        preprocessor_config::PreProcessorConfig,
        processors::{
            DeepseekV41Processor, Gemma4Processor, Glm53FlashProcessor, LlavaNextProcessor,
            LlavaProcessor, NemotronOmniProcessor, Phi3VisionProcessor, PixtralProcessor,
            Qwen2VLProcessor, Qwen3VLProcessor, Step3VLProcessor,
        },
        VisionPreProcessor,
    },
    Modality,
};

fn image_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            image_files(&path, out);
        } else if matches!(
            path.extension().and_then(|extension| extension.to_str()),
            Some("jpg" | "jpeg" | "png")
        ) {
            out.push(path);
        }
    }
}

/// Every decodable image under the fixtures, by its path there.
fn fixture_images() -> Vec<(String, DynamicImage)> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/images");
    let mut paths = Vec::new();
    image_files(&root, &mut paths);
    paths.sort();
    paths
        .into_iter()
        .filter_map(|path| {
            let name = path.strip_prefix(&root).unwrap().display().to_string();
            image::open(&path).ok().map(|image| (name, image))
        })
        .collect()
}

/// Images above this many pixels are left to the full-corpus run: at the
/// debug build's optimization level the scalar loops over a twelve-megapixel
/// image take tens of seconds and hold three wires of it at once.
const DEFAULT_RUN_MAX_PIXELS: u64 = 2_000_000;

fn pixels(image: &DynamicImage) -> u64 {
    u64::from(image.width()) * u64::from(image.height())
}

/// The images of the default run: the fixtures up to [`DEFAULT_RUN_MAX_PIXELS`].
#[test]
fn the_one_pass_wire_of_every_small_fixture_image_equals_the_two_pass_bytes() {
    let images: Vec<_> = fixture_images()
        .into_iter()
        .filter(|(_, image)| pixels(image) <= DEFAULT_RUN_MAX_PIXELS)
        .collect();
    compare_the_one_pass_wire_with_the_two_pass_bytes(&images);
}

/// The whole corpus, the large images included: minutes and hundreds of
/// megabytes at the debug build's optimization level, so by request only.
#[test]
#[ignore = "the whole corpus incl. the large images: minutes and hundreds of megabytes in a debug build"]
fn the_one_pass_wire_of_every_fixture_image_equals_the_two_pass_bytes() {
    compare_the_one_pass_wire_with_the_two_pass_bytes(&fixture_images());
}

fn gradient(width: u32, height: u32) -> DynamicImage {
    DynamicImage::ImageRgb8(RgbImage::from_fn(width, height, |x, y| {
        Rgb([(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8])
    }))
}

/// The processors whose `preprocess` lays a float tensor (`phi3_vision`
/// also writes a wire in one pass, which its own tests hold): asked as
/// `float32`, the tensor leaves as the wire, and the wire and its payload
/// hold byte for byte what the copying write writes.
#[test]
#[expect(
    clippy::print_stdout,
    reason = "the wires' digests, for a comparison across builds"
)]
fn the_float32_wire_of_every_float_tensor_processor_equals_the_written_bytes() {
    let processors: [(&str, Box<dyn VisionPreProcessor>); 6] = [
        ("llava", Box::new(LlavaProcessor::new())),
        ("llava_next", Box::new(LlavaNextProcessor::default())),
        ("phi3_vision", Box::new(Phi3VisionProcessor::default())),
        ("pixtral", Box::new(PixtralProcessor::new())),
        ("step3_vl", Box::new(Step3VLProcessor::new())),
        ("nemotron_omni", Box::new(NemotronOmniProcessor::new())),
    ];
    let wide = gradient(1024, 640);
    let tall = gradient(480, 672);
    for (name, processor) in &processors {
        let mut inputs = processor.preprocess(&[&wide]).unwrap();
        if !matches!(inputs.encoder_input, EncoderInput::F32(_)) {
            // One image leaves this processor as pixel bytes; a batch of two
            // sizes is its float tensor.
            inputs = processor.preprocess(&[&wide, &tall]).unwrap();
        }
        assert!(
            matches!(inputs.encoder_input, EncoderInput::F32(_)),
            "{name} lays a float tensor"
        );
        let written = inputs.encoder_input.write_as(EncoderDtype::Float32);
        assert!(!written.is_empty(), "{name}");
        let wire = inputs
            .encoder_input
            .into_wire_bytes_as(EncoderDtype::Float32)
            .unwrap();
        assert!(
            wire.as_slice() == written.as_slice(),
            "{name}: the float32 wire differs from the written bytes"
        );
        let payload = wire.into_payload();
        assert!(
            payload.as_ref() == written.as_slice(),
            "{name}: the float32 payload differs from the written bytes"
        );
        println!(
            "{name} float32 {} bytes {}",
            payload.len(),
            blake3::hash(&payload).to_hex()
        );
    }
}

/// A grey image and its RGB copy give the same encoder input, for the
/// processors that make a non-RGB image RGB on their own path (a tall image,
/// so that the transposing path of one of them runs as well).
#[test]
fn a_grey_image_and_its_rgb_copy_give_the_same_encoder_input() {
    let grey = DynamicImage::ImageLuma8(GrayImage::from_fn(48, 80, |x, y| {
        Luma([((x * 5 + y * 3) % 256) as u8])
    }));
    let rgb = DynamicImage::ImageRgb8(grey.to_rgb8());
    let processors: [(&str, Box<dyn VisionPreProcessor>); 5] = [
        ("deepseek_v41", Box::new(DeepseekV41Processor::default())),
        ("gemma4", Box::new(Gemma4Processor::default())),
        ("glm53_flash", Box::new(Glm53FlashProcessor::default())),
        ("phi3_vision", Box::new(Phi3VisionProcessor::default())),
        ("step3_vl", Box::new(Step3VLProcessor::default())),
    ];
    for (name, processor) in &processors {
        let from_grey = processor.preprocess(&[&grey]).unwrap();
        let from_rgb = processor.preprocess(&[&rgb]).unwrap();
        assert_eq!(
            from_grey.encoder_input.shape(),
            from_rgb.encoder_input.shape(),
            "{name}"
        );
        assert!(
            from_grey.encoder_input.write_as(EncoderDtype::Float32)
                == from_rgb.encoder_input.write_as(EncoderDtype::Float32),
            "{name}: the grey image and its RGB copy give different encoder inputs"
        );
    }
}

#[expect(
    clippy::print_stdout,
    reason = "the wires' digests, for a comparison across builds"
)]
fn compare_the_one_pass_wire_with_the_two_pass_bytes(images: &[(String, DynamicImage)]) {
    let config = PreProcessorConfig::from_json(
        r#"{"do_resize": true, "size": {"shortest_edge": 3136, "longest_edge": 12845056}}"#,
    )
    .unwrap();
    let processors: [(&str, Box<dyn VisionPreProcessor>); 2] = [
        (
            "qwen3_vl",
            Box::new(Qwen3VLProcessor::from_config_for(&config, Modality::Image)),
        ),
        (
            "qwen2_vl",
            Box::new(Qwen2VLProcessor::from_preprocessor_config(&config)),
        ),
    ];
    assert!(
        images.len() >= 10,
        "{} fixture images decoded",
        images.len()
    );
    let mut compared = 0usize;
    for (processor_name, processor) in &processors {
        for (file, image) in images {
            let batch = [image];
            let two_pass = match processor.preprocess(&batch) {
                Ok(two_pass) => two_pass,
                Err(error) => {
                    // A size the rule refuses is refused on both paths.
                    let one_pass = processor
                        .preprocess_wire(&batch, EncoderDtype::BFloat16)
                        .expect("the pixel-byte processors write wires");
                    assert!(one_pass.is_err(), "{processor_name} {file}: {error}");
                    continue;
                }
            };
            for dtype in [
                EncoderDtype::BFloat16,
                EncoderDtype::Float16,
                EncoderDtype::Float32,
            ] {
                let one_pass = processor
                    .preprocess_wire(&batch, dtype)
                    .expect("the pixel-byte processors write wires")
                    .unwrap();
                assert_eq!(
                    one_pass.encoder_input.shape(),
                    two_pass.encoder_input.shape(),
                    "{processor_name} {file} {dtype}"
                );
                let expected = two_pass.encoder_input.write_as(dtype);
                let wire = one_pass.encoder_input.into_bytes_as(dtype).unwrap();
                assert!(
                    wire == expected,
                    "{processor_name} {file} {dtype}: the one-pass wire differs from the two-pass bytes"
                );
                println!(
                    "{processor_name} {file} {dtype} {} bytes {}",
                    wire.len(),
                    blake3::hash(&wire).to_hex()
                );
                compared += 1;
            }
        }
    }
    assert!(compared >= 30, "{compared} wires compared");
}
