#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};

use image::{DynamicImage, GrayImage, Luma, Rgb, RgbImage};
use llm_multimodal::{
    encoder_inputs::{f32_to_f16_bits, EncoderDtype, EncoderInput},
    vision::{
        preprocessor_config::PreProcessorConfig,
        processors::{
            DeepseekV41Processor, Gemma4Processor, Glm53FlashProcessor, LlavaNextProcessor,
            LlavaProcessor, MuseSparkVisionProcessor, NemotronOmniProcessor, Phi3VisionProcessor,
            PixtralProcessor, Qwen2VLProcessor, Qwen3VLProcessor, Step3VLProcessor,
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

const DEFAULT_RUN_MAX_PIXELS: u64 = 2_000_000;

fn pixels(image: &DynamicImage) -> u64 {
    u64::from(image.width()) * u64::from(image.height())
}

#[test]
fn the_one_pass_wire_of_every_small_fixture_image_equals_the_two_pass_bytes() {
    let images: Vec<_> = fixture_images()
        .into_iter()
        .filter(|(_, image)| pixels(image) <= DEFAULT_RUN_MAX_PIXELS)
        .collect();
    compare_the_one_pass_wire_with_the_two_pass_bytes(&images);
}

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
                let expected = if dtype == EncoderDtype::Float16 {
                    let oracle: Vec<u8> = two_pass
                        .encoder_input
                        .as_f32()
                        .iter()
                        .flat_map(|&v| f32_to_f16_bits(v).to_le_bytes())
                        .collect();
                    assert!(
                        two_pass.encoder_input.write_as(dtype) == oracle,
                        "{processor_name} {file} {dtype}: two-pass write_as differs from scalar oracle"
                    );
                    oracle
                } else {
                    two_pass.encoder_input.write_as(dtype)
                };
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
    let muse_spark = MuseSparkVisionProcessor::new();
    for (file, image) in images {
        let batch = [image];
        let two_pass = match muse_spark.preprocess(&batch) {
            Ok(two_pass) => two_pass,
            Err(error) => {
                let one_pass = muse_spark
                    .preprocess_wire(&batch, EncoderDtype::BFloat16)
                    .expect("muse_spark writes bfloat16 wires");
                assert!(one_pass.is_err(), "muse_spark {file}: {error}");
                continue;
            }
        };
        let one_pass = muse_spark
            .preprocess_wire(&batch, EncoderDtype::BFloat16)
            .expect("muse_spark writes bfloat16 wires")
            .unwrap();
        assert_eq!(
            one_pass.encoder_input.shape(),
            two_pass.encoder_input.shape(),
            "muse_spark {file}"
        );
        assert_eq!(
            one_pass.feature_token_counts, two_pass.feature_token_counts,
            "muse_spark {file}: token counts"
        );
        assert_eq!(
            one_pass.item_sizes, two_pass.item_sizes,
            "muse_spark {file}: item sizes"
        );
        assert_eq!(
            one_pass.model_specific.len(),
            two_pass.model_specific.len(),
            "muse_spark {file}: model_specific keys"
        );
        for (key, want_val) in &two_pass.model_specific {
            let got_val = one_pass
                .model_specific
                .get(key)
                .expect("muse_spark model_specific key");
            assert_eq!(
                format!("{got_val:?}"),
                format!("{want_val:?}"),
                "muse_spark {file}: model_specific[{key}]"
            );
        }
        let expected = two_pass.encoder_input.write_as(EncoderDtype::BFloat16);
        let wire = one_pass
            .encoder_input
            .into_bytes_as(EncoderDtype::BFloat16)
            .unwrap();
        assert!(
            wire == expected,
            "muse_spark {file} bf16: the one-pass wire differs from the two-pass bytes"
        );
        compared += 1;
    }
    assert!(compared >= 30, "{compared} wires compared");
}

#[test]
fn muse_spark_one_pass_bf16_wire_above_16_mib_matches_two_pass() {
    let processor = MuseSparkVisionProcessor::new();
    let image = gradient(1920, 1080);
    let two_pass = processor.preprocess(&[&image]).unwrap();
    let one_pass = processor
        .preprocess_wire(&[&image], EncoderDtype::BFloat16)
        .expect("muse_spark writes bfloat16 wires")
        .unwrap();
    assert_eq!(
        one_pass.encoder_input.shape(),
        two_pass.encoder_input.shape()
    );
    assert_eq!(one_pass.feature_token_counts, two_pass.feature_token_counts);
    assert_eq!(one_pass.item_sizes, two_pass.item_sizes);
    assert_eq!(one_pass.model_specific.len(), two_pass.model_specific.len());
    for (key, want_val) in &two_pass.model_specific {
        let got_val = one_pass.model_specific.get(key).unwrap();
        assert_eq!(format!("{got_val:?}"), format!("{want_val:?}"), "{key}");
    }
    let expected = two_pass.encoder_input.write_as(EncoderDtype::BFloat16);
    assert!(
        expected.len() > (16 << 20),
        "1080p wire must exceed 16 MiB cap, got {}",
        expected.len()
    );
    let wire = one_pass
        .encoder_input
        .into_bytes_as(EncoderDtype::BFloat16)
        .unwrap();
    assert!(wire == expected, "1080p bf16 one-pass wire differs");
}
