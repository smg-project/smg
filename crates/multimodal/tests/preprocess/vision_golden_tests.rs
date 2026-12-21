//! `python crates/multimodal/scripts/generate_vision_golden.py` regenerates the golden outputs.

#![expect(
    clippy::expect_used,
    reason = "integration test helpers: panic on failure is intentional"
)]
#![expect(clippy::print_stdout, reason = "integration tests: diagnostic output")]
#![expect(
    clippy::print_stderr,
    reason = "integration tests: diagnostic output for missing fixtures"
)]
#![expect(
    clippy::panic,
    reason = "integration test helpers: assertion-like panics"
)]

use std::{
    fs::File,
    io::{Cursor, Read},
    path::{Path, PathBuf},
};

use llm_multimodal::vision::{
    Llama4VisionProcessor, LlavaProcessor, ModelSpecificValue, Phi3VisionProcessor,
    PixtralProcessor, PreProcessorConfig, Qwen2VLProcessor, Qwen3VLProcessor, VisionPreProcessor,
};
use ndarray::{Array4, Array5};

fn fixture_dir(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn npz_member(path: &Path, name: &str) -> npyz::NpyFile<Cursor<Vec<u8>>> {
    let file = File::open(path).expect("Failed to open golden file");
    let mut archive = zip::ZipArchive::new(file).expect("Failed to parse npz");
    let mut member = archive
        .by_name(&npyz::npz::file_name_from_array_name(name))
        .unwrap_or_else(|e| panic!("No {name}: {e}"));
    let mut bytes = Vec::new();
    member.read_to_end(&mut bytes).expect("Failed to read npz");
    npyz::NpyFile::new(Cursor::new(bytes)).expect("Failed to parse npy")
}

fn load_golden_npz(path: &Path) -> Array4<f32> {
    let reader = npz_member(path, "pixel_values");

    let shape = reader.shape().to_vec();
    assert_eq!(shape.len(), 4, "Expected 4D tensor [B, C, H, W]");

    let data: Vec<f32> = reader.into_vec().expect("Failed to read array");

    Array4::from_shape_vec(
        (
            shape[0] as usize,
            shape[1] as usize,
            shape[2] as usize,
            shape[3] as usize,
        ),
        data,
    )
    .expect("Shape conversion failed")
}

fn load_config(path: &Path) -> PreProcessorConfig {
    let mut file = File::open(path).expect("Failed to open config");
    let mut contents = String::new();
    file.read_to_string(&mut contents)
        .expect("Failed to read config");
    PreProcessorConfig::from_json(&contents).expect("Failed to parse config")
}

fn max_diff(a: &Array4<f32>, b: &ndarray::ArrayD<f32>) -> f32 {
    assert_eq!(a.shape(), b.shape(), "Shape mismatch");
    let b_4d = b
        .clone()
        .into_dimensionality::<ndarray::Ix4>()
        .expect("Expected 4D tensor");
    (a - &b_4d)
        .mapv(|v| v.abs())
        .fold(0.0f32, |acc, &v| acc.max(v))
}

fn load_golden_grid_thw(path: &Path) -> Vec<i64> {
    let reader = npz_member(path, "image_grid_thw");

    let _shape = reader.shape();

    reader.into_vec().expect("Failed to read array")
}

fn load_golden_num_tokens(path: &Path) -> usize {
    let reader = npz_member(path, "num_tokens");

    let data: Vec<i64> = reader.into_vec().expect("Failed to read array");
    data[0] as usize
}

fn run_golden_test(mode: &str, image_name: &str) {
    let golden_dir = fixture_dir("golden").join(mode);
    let image_path = fixture_dir("images").join(format!("{image_name}.jpg"));

    if !golden_dir.exists() || !image_path.exists() {
        eprintln!("Golden test fixtures for {mode}/{image_name} not found, skipping test");
        eprintln!("Run: python crates/multimodal/scripts/generate_vision_golden.py");
        return;
    }

    let golden = load_golden_npz(&golden_dir.join(format!("golden_{image_name}.npz")));
    let config = load_config(&golden_dir.join("preprocessor_config.json"));

    let image = image::open(&image_path).expect("Failed to open image");

    let processor: Box<dyn VisionPreProcessor> = match mode {
        "llava" => Box::new(LlavaProcessor::new().with_preprocessor_config(&config)),
        "llava_pad" => Box::new(LlavaProcessor::new_with_pad().with_preprocessor_config(&config)),
        _ => panic!("Unknown test mode: {mode}"),
    };

    let result = processor.preprocess(&[&image]).expect("Processing failed");

    let diff = max_diff(&golden, &result.encoder_input.as_f32());
    println!("{mode} - {image_name} image - Max difference: {diff:.6}");
    println!("Golden shape: {:?}", golden.shape());
    println!("Rust shape: {:?}", result.encoder_input.shape());

    assert!(diff < 0.1, "Max difference {diff} exceeds tolerance 0.1");
}

#[test]
fn test_llava_golden_square() {
    run_golden_test("llava", "square");
}

#[test]
fn test_llava_golden_tall() {
    run_golden_test("llava", "tall");
}

#[test]
fn test_llava_golden_wide() {
    run_golden_test("llava", "wide");
}

#[test]
fn test_llava_golden_small() {
    run_golden_test("llava", "small");
}

#[test]
fn test_llava_golden_tiny() {
    run_golden_test("llava", "tiny");
}

#[test]
fn test_llava_golden_very_tall() {
    run_golden_test("llava", "very_tall");
}

#[test]
fn test_llava_golden_very_wide() {
    run_golden_test("llava", "very_wide");
}

#[test]
fn test_llava_golden_large() {
    run_golden_test("llava", "large");
}

#[test]
fn test_llava_golden_odd_dims() {
    run_golden_test("llava", "odd_dims");
}

#[test]
fn test_llava_golden_grayscale() {
    run_golden_test("llava", "grayscale");
}

#[test]
fn test_llava_pad_golden_square() {
    run_golden_test("llava_pad", "square");
}

#[test]
fn test_llava_pad_golden_tall() {
    run_golden_test("llava_pad", "tall");
}

#[test]
fn test_llava_pad_golden_wide() {
    run_golden_test("llava_pad", "wide");
}

#[test]
fn test_llava_pad_golden_small() {
    run_golden_test("llava_pad", "small");
}

#[test]
fn test_llava_pad_golden_tiny() {
    run_golden_test("llava_pad", "tiny");
}

#[test]
fn test_llava_pad_golden_very_tall() {
    run_golden_test("llava_pad", "very_tall");
}

#[test]
fn test_llava_pad_golden_very_wide() {
    run_golden_test("llava_pad", "very_wide");
}

#[test]
fn test_llava_pad_golden_large() {
    run_golden_test("llava_pad", "large");
}

#[test]
fn test_llava_pad_golden_odd_dims() {
    run_golden_test("llava_pad", "odd_dims");
}

#[test]
fn test_llava_pad_golden_grayscale() {
    run_golden_test("llava_pad", "grayscale");
}

#[test]
fn test_llava_token_count() {
    let golden_dir = fixture_dir("golden/llava");

    if !golden_dir.exists() {
        eprintln!("Golden test fixtures not found, skipping test");
        return;
    }

    let config = load_config(&golden_dir.join("preprocessor_config.json"));
    let processor = LlavaProcessor::new().with_preprocessor_config(&config);

    let tokens = processor.calculate_num_tokens(336, 336).unwrap();
    assert_eq!(
        tokens, 576,
        "Expected 576 tokens for 336x336 with patch_size=14"
    );
}

fn load_golden_qwen2_vl_pixels(path: &Path) -> (Vec<f32>, (usize, usize)) {
    let reader = npz_member(path, "pixel_values");

    let shape = reader.shape().to_vec();
    assert_eq!(shape.len(), 2, "Expected 2D tensor for Qwen2-VL patches");

    let data: Vec<f32> = reader.into_vec().expect("Failed to read array");
    (data, (shape[0] as usize, shape[1] as usize))
}

fn run_qwen_vl_golden_test<P: VisionPreProcessor>(
    family: &str,
    image_name: &str,
    processor: fn(&PreProcessorConfig) -> P,
    tolerance: f32,
) {
    let golden_dir = fixture_dir(&format!("golden/{family}"));
    let image_path = fixture_dir("images").join(format!("{image_name}.jpg"));

    if !golden_dir.exists() || !image_path.exists() {
        eprintln!("Golden test fixtures for {family}/{image_name} not found, skipping test");
        eprintln!(
            "Run: python crates/multimodal/scripts/generate_vision_golden.py --model {family}"
        );
        return;
    }

    let npz_path = golden_dir.join(format!("golden_{image_name}.npz"));
    let config = load_config(&golden_dir.join("preprocessor_config.json"));

    let golden_grid_thw = load_golden_grid_thw(&npz_path);
    let golden_num_tokens = load_golden_num_tokens(&npz_path);
    let (golden_pixels, golden_shape) = load_golden_qwen2_vl_pixels(&npz_path);

    let image = image::open(&image_path).expect("Failed to open image");
    let processor = processor(&config);
    let result = processor.preprocess(&[&image]).expect("Processing failed");

    let rust_grid_thw = match result.model_specific.get("image_grid_thw") {
        Some(ModelSpecificValue::IntTensor { data, shape }) => {
            assert_eq!(shape, &[1, 3], "Expected shape [1, 3] for single image");
            data.clone()
        }
        _ => panic!("Expected image_grid_thw in model_specific"),
    };

    println!(
        "{family} - {image_name} image - Grid T H W: golden={golden_grid_thw:?}, rust={rust_grid_thw:?}"
    );
    assert_eq!(
        golden_grid_thw, rust_grid_thw,
        "image_grid_thw mismatch for {image_name}"
    );

    let rust_num_tokens = result.feature_token_counts[0];
    println!(
        "{family} - {image_name} image - Tokens: golden={golden_num_tokens}, rust={rust_num_tokens}"
    );
    assert_eq!(
        golden_num_tokens, rust_num_tokens,
        "num_tokens mismatch for {image_name}"
    );

    let rust_patches = result.encoder_input_flat();
    let rust_shape = (
        result.encoder_input.shape()[0],
        result.encoder_input.shape()[1],
    );

    println!(
        "{family} - {image_name} image - Patch shape: golden={golden_shape:?}, rust={rust_shape:?}"
    );
    assert_eq!(golden_shape, rust_shape, "Patch shape mismatch");

    let max_diff = rust_patches
        .iter()
        .zip(golden_pixels.iter())
        .map(|(r, g)| (r - g).abs())
        .fold(0.0f32, f32::max);

    println!("{family} - {image_name} image - Max pixel diff: {max_diff:.6}");

    assert!(
        max_diff < tolerance,
        "Max pixel difference {max_diff} exceeds tolerance {tolerance} for {image_name}"
    );
}

fn run_qwen2_vl_golden_test(image_name: &str) {
    run_qwen_vl_golden_test(
        "qwen2_vl",
        image_name,
        Qwen2VLProcessor::from_preprocessor_config,
        0.1,
    );
}

#[test]
fn test_qwen2_vl_golden_square() {
    run_qwen2_vl_golden_test("square");
}

#[test]
fn test_qwen2_vl_golden_tall() {
    run_qwen2_vl_golden_test("tall");
}

#[test]
fn test_qwen2_vl_golden_wide() {
    run_qwen2_vl_golden_test("wide");
}

#[test]
fn test_qwen2_vl_golden_small() {
    run_qwen2_vl_golden_test("small");
}

#[test]
fn test_qwen2_vl_golden_tiny() {
    run_qwen2_vl_golden_test("tiny");
}

#[test]
fn test_qwen2_vl_golden_very_tall() {
    run_qwen2_vl_golden_test("very_tall");
}

#[test]
fn test_qwen2_vl_golden_very_wide() {
    run_qwen2_vl_golden_test("very_wide");
}

#[test]
fn test_qwen2_vl_golden_large() {
    run_qwen2_vl_golden_test("large");
}

#[test]
fn test_qwen2_vl_golden_odd_dims() {
    run_qwen2_vl_golden_test("odd_dims");
}

#[test]
fn test_qwen2_vl_golden_grayscale() {
    run_qwen2_vl_golden_test("grayscale");
}

fn run_qwen3_vl_golden_test(image_name: &str) {
    run_qwen_vl_golden_test(
        "qwen3_vl",
        image_name,
        Qwen3VLProcessor::from_preprocessor_config,
        0.05,
    );
}

#[test]
fn test_qwen3_vl_golden_square() {
    run_qwen3_vl_golden_test("square");
}

#[test]
fn test_qwen3_vl_golden_tall() {
    run_qwen3_vl_golden_test("tall");
}

#[test]
fn test_qwen3_vl_golden_wide() {
    run_qwen3_vl_golden_test("wide");
}

#[test]
fn test_qwen3_vl_golden_small() {
    run_qwen3_vl_golden_test("small");
}

#[test]
fn test_qwen3_vl_golden_tiny() {
    run_qwen3_vl_golden_test("tiny");
}

#[test]
fn test_qwen3_vl_golden_very_tall() {
    run_qwen3_vl_golden_test("very_tall");
}

#[test]
fn test_qwen3_vl_golden_very_wide() {
    run_qwen3_vl_golden_test("very_wide");
}

#[test]
fn test_qwen3_vl_golden_large() {
    run_qwen3_vl_golden_test("large");
}

#[test]
fn test_qwen3_vl_golden_odd_dims() {
    run_qwen3_vl_golden_test("odd_dims");
}

#[test]
fn test_qwen3_vl_golden_grayscale() {
    run_qwen3_vl_golden_test("grayscale");
}

fn load_golden_npz_5d(path: &Path) -> Array5<f32> {
    let reader = npz_member(path, "pixel_values");

    let shape = reader.shape().to_vec();
    assert_eq!(shape.len(), 5, "Expected 5D tensor [B, N, C, H, W]");

    let data: Vec<f32> = reader.into_vec().expect("Failed to read array");

    Array5::from_shape_vec(
        (
            shape[0] as usize,
            shape[1] as usize,
            shape[2] as usize,
            shape[3] as usize,
            shape[4] as usize,
        ),
        data,
    )
    .expect("Shape conversion failed")
}

fn load_image_sizes(path: &Path) -> Vec<(i64, i64)> {
    let reader = npz_member(path, "image_sizes");

    let shape = reader.shape().to_vec();
    let data: Vec<i64> = reader.into_vec().expect("Failed to read array");

    let num_images = shape[0] as usize;
    (0..num_images)
        .map(|i| (data[i * 2], data[i * 2 + 1]))
        .collect()
}

fn load_num_img_tokens(path: &Path) -> Vec<usize> {
    let reader = npz_member(path, "num_img_tokens");

    let data: Vec<i64> = reader.into_vec().expect("Failed to read array");
    data.into_iter().map(|v| v as usize).collect()
}

fn max_diff_5d(a: &Array5<f32>, b: &Array5<f32>) -> f32 {
    assert_eq!(a.shape(), b.shape(), "Shape mismatch");
    (a - b).mapv(|v| v.abs()).fold(0.0f32, |acc, &v| acc.max(v))
}

fn find_max_diff_location_5d(
    golden: &Array5<f32>,
    rust: &Array5<f32>,
    image_name: &str,
) -> (f32, (usize, usize, usize, usize, usize)) {
    assert_eq!(golden.shape(), rust.shape(), "Shape mismatch");
    let diff = (golden - rust).mapv(|v| v.abs());
    let mut max_diff = 0.0f32;
    let mut max_pos = (0, 0, 0, 0, 0);

    for b in 0..golden.shape()[0] {
        for t in 0..golden.shape()[1] {
            let tile_diff = diff.slice(ndarray::s![b, t, .., .., ..]);
            let tile_max = tile_diff.fold(0.0f32, |acc, &v| acc.max(v));

            if tile_max > 0.1 {
                let golden_tile = golden.slice(ndarray::s![b, t, .., .., ..]);
                let rust_tile = rust.slice(ndarray::s![b, t, .., .., ..]);
                println!(
                    "  {image_name} tile {t}: diff={tile_max:.4}, golden_range=[{:.4}, {:.4}], rust_range=[{:.4}, {:.4}]",
                    golden_tile.fold(f32::MAX, |a, &v| a.min(v)),
                    golden_tile.fold(f32::MIN, |a, &v| a.max(v)),
                    rust_tile.fold(f32::MAX, |a, &v| a.min(v)),
                    rust_tile.fold(f32::MIN, |a, &v| a.max(v))
                );
            }

            if tile_max > max_diff {
                max_diff = tile_max;
                for c in 0..golden.shape()[2] {
                    for h in 0..golden.shape()[3] {
                        for w in 0..golden.shape()[4] {
                            if diff[[b, t, c, h, w]] == max_diff {
                                max_pos = (b, t, c, h, w);
                            }
                        }
                    }
                }
            }
        }
    }

    (max_diff, max_pos)
}

fn run_phi_vision_golden_test<P: VisionPreProcessor>(
    family: &str,
    image_name: &str,
    processor: fn(&PreProcessorConfig) -> P,
    tolerance: f32,
) {
    let golden_dir = fixture_dir(&format!("golden/{family}"));
    let image_path = fixture_dir("images").join(format!("{image_name}.jpg"));

    if !golden_dir.exists() || !image_path.exists() {
        eprintln!("Golden test fixtures for {family}/{image_name} not found, skipping test");
        eprintln!(
            "Run: python crates/multimodal/scripts/generate_vision_golden.py --model {family}"
        );
        return;
    }

    let npz_path = golden_dir.join(format!("golden_{image_name}.npz"));
    let config = load_config(&golden_dir.join("preprocessor_config.json"));

    let golden_pixels = load_golden_npz_5d(&npz_path);
    let golden_image_sizes = load_image_sizes(&npz_path);
    let golden_num_tokens = load_num_img_tokens(&npz_path);

    let image = image::open(&image_path).expect("Failed to open image");
    let processor = processor(&config);
    let result = processor.preprocess(&[&image]).expect("Processing failed");

    let rust_shape = result.encoder_input.shape();
    let golden_shape = golden_pixels.shape();
    println!("{family} - {image_name} image - Shape: golden={golden_shape:?}, rust={rust_shape:?}");
    assert_eq!(
        rust_shape, golden_shape,
        "Shape mismatch for {family}/{image_name}"
    );

    // Note: HuggingFace returns [h, w], we store as (w, h) but model_specific stores (h, w)
    let rust_image_sizes: Vec<(i64, i64)> = match result.model_specific.get("image_sizes") {
        Some(ModelSpecificValue::IntTensor { data, shape }) => {
            let num_images = shape[0];
            (0..num_images)
                .map(|i| (data[i * 2], data[i * 2 + 1]))
                .collect()
        }
        _ => panic!("Expected image_sizes in model_specific"),
    };

    println!(
        "{family} - {image_name} image - Image sizes (h, w): golden={golden_image_sizes:?}, rust={rust_image_sizes:?}"
    );
    assert_eq!(
        golden_image_sizes, rust_image_sizes,
        "image_sizes mismatch for {image_name}"
    );

    println!(
        "{family} - {image_name} image - Num tokens: golden={golden_num_tokens:?}, rust={:?}",
        result.feature_token_counts
    );
    assert_eq!(
        golden_num_tokens, result.feature_token_counts,
        "num_img_tokens mismatch for {image_name}"
    );

    let rust_pixels = result
        .encoder_input
        .as_f32()
        .into_owned()
        .into_dimensionality::<ndarray::Ix5>()
        .expect("Failed to convert to Ix5");

    let pixel_diff = max_diff_5d(&golden_pixels, &rust_pixels);
    println!("{family} - {image_name} image - Max pixel diff: {pixel_diff:.6}");

    if pixel_diff >= tolerance {
        let (max_diff, max_pos) =
            find_max_diff_location_5d(&golden_pixels, &rust_pixels, image_name);
        println!("{family} - {image_name} image - Max diff {max_diff:.4} at position {max_pos:?}");
        let (b, t, c, h, w) = max_pos;
        println!(
            "  golden value: {:.4}, rust value: {:.4}",
            golden_pixels[[b, t, c, h, w]],
            rust_pixels[[b, t, c, h, w]]
        );
    }

    assert!(
        pixel_diff < tolerance,
        "Max pixel difference {pixel_diff} exceeds tolerance {tolerance} for {image_name}"
    );
}

fn run_phi3_vision_golden_test(image_name: &str) {
    run_phi_vision_golden_test(
        "phi3_vision",
        image_name,
        Phi3VisionProcessor::from_preprocessor_config,
        0.08,
    );
}

#[test]
fn test_phi3_vision_golden_square() {
    run_phi3_vision_golden_test("square");
}

#[test]
fn test_phi3_vision_golden_tall() {
    run_phi3_vision_golden_test("tall");
}

#[test]
fn test_phi3_vision_golden_wide() {
    run_phi3_vision_golden_test("wide");
}

#[test]
fn test_phi3_vision_golden_small() {
    run_phi3_vision_golden_test("small");
}

#[test]
fn test_phi3_vision_golden_tiny() {
    run_phi3_vision_golden_test("tiny");
}

#[test]
fn test_phi3_vision_golden_very_tall() {
    run_phi3_vision_golden_test("very_tall");
}

#[test]
fn test_phi3_vision_golden_very_wide() {
    run_phi3_vision_golden_test("very_wide");
}

#[test]
fn test_phi3_vision_golden_large() {
    run_phi3_vision_golden_test("large");
}

#[test]
fn test_phi3_vision_golden_odd_dims() {
    run_phi3_vision_golden_test("odd_dims");
}

#[test]
fn test_phi3_vision_golden_grayscale() {
    run_phi3_vision_golden_test("grayscale");
}

fn load_llama4_aspect_ratios(path: &Path) -> Vec<(i64, i64)> {
    let reader = npz_member(path, "aspect_ratios");

    let shape = reader.shape().to_vec();

    let data: Vec<i64> = reader.into_vec().expect("Failed to read array");

    let num_images = shape[0] as usize;
    (0..num_images)
        .map(|i| (data[i * 2], data[i * 2 + 1]))
        .collect()
}

fn load_llama4_pixels(path: &Path) -> (Vec<f32>, Vec<usize>) {
    let reader = npz_member(path, "pixel_values");

    let shape: Vec<usize> = reader.shape().iter().map(|&s| s as usize).collect();
    let data: Vec<f32> = reader.into_vec().expect("Failed to read array");

    (data, shape)
}

fn run_llama4_vision_golden_test(image_name: &str) {
    let golden_dir = fixture_dir("golden/llama4_vision");
    let image_path = fixture_dir("images").join(format!("{image_name}.jpg"));

    if !golden_dir.exists() || !image_path.exists() {
        eprintln!("Golden test fixtures for llama4_vision/{image_name} not found, skipping test");
        eprintln!(
            "Run: python crates/multimodal/scripts/generate_vision_golden.py --model llama4_vision"
        );
        return;
    }

    let npz_path = golden_dir.join(format!("golden_{image_name}.npz"));
    let config = load_config(&golden_dir.join("preprocessor_config.json"));

    let (golden_pixels, golden_shape) = load_llama4_pixels(&npz_path);
    let golden_aspect_ratios = load_llama4_aspect_ratios(&npz_path);
    let golden_num_tokens = load_golden_num_tokens(&npz_path);

    let image = image::open(&image_path).expect("Failed to open image");
    let processor = Llama4VisionProcessor::from_preprocessor_config(&config);
    let result = processor.preprocess(&[&image]).expect("Processing failed");

    let rust_aspect_ratios: Vec<(i64, i64)> = match result.model_specific.get("aspect_ratios") {
        Some(ModelSpecificValue::IntTensor { data, shape }) => {
            let num_images = shape[0];
            (0..num_images)
                .map(|i| (data[i * 2], data[i * 2 + 1]))
                .collect()
        }
        _ => panic!("Expected aspect_ratios in model_specific"),
    };

    println!(
        "llama4_vision - {image_name} image - Aspect ratios: golden={golden_aspect_ratios:?}, rust={rust_aspect_ratios:?}"
    );
    assert_eq!(
        golden_aspect_ratios, rust_aspect_ratios,
        "aspect_ratios mismatch for {image_name}"
    );

    let rust_num_tokens = result.feature_token_counts[0];
    println!(
        "llama4_vision - {image_name} image - Tokens: golden={golden_num_tokens}, rust={rust_num_tokens}"
    );
    assert_eq!(
        golden_num_tokens, rust_num_tokens,
        "num_tokens mismatch for {image_name}"
    );

    let rust_shape = result.encoder_input.shape();
    println!(
        "llama4_vision - {image_name} image - Shape: golden={golden_shape:?}, rust={rust_shape:?}"
    );

    assert_eq!(
        rust_shape.len(),
        4,
        "Expected 4D tensor [total_tiles, C, H, W], got {}D",
        rust_shape.len()
    );
    assert_eq!(
        rust_shape[0], golden_shape[0],
        "Expected {} tiles, got {}",
        golden_shape[0], rust_shape[0]
    );

    let rust_pixels = result.encoder_input_flat();
    let num_golden_elements: usize = golden_shape.iter().product();

    let mut max_diff = 0.0f32;
    for i in 0..num_golden_elements {
        let diff = (rust_pixels[i] - golden_pixels[i]).abs();
        max_diff = max_diff.max(diff);
    }

    println!("llama4_vision - {image_name} image - Max pixel diff: {max_diff:.6}");

    assert!(
        max_diff < 0.03,
        "Max pixel difference {max_diff} exceeds tolerance 0.03 for {image_name}"
    );
}

#[test]
fn test_llama4_vision_golden_square() {
    run_llama4_vision_golden_test("square");
}

#[test]
fn test_llama4_vision_golden_tall() {
    run_llama4_vision_golden_test("tall");
}

#[test]
fn test_llama4_vision_golden_wide() {
    run_llama4_vision_golden_test("wide");
}

#[test]
fn test_llama4_vision_golden_small() {
    run_llama4_vision_golden_test("small");
}

#[test]
fn test_llama4_vision_golden_tiny() {
    run_llama4_vision_golden_test("tiny");
}

#[test]
fn test_llama4_vision_golden_very_tall() {
    run_llama4_vision_golden_test("very_tall");
}

#[test]
fn test_llama4_vision_golden_very_wide() {
    run_llama4_vision_golden_test("very_wide");
}

#[test]
fn test_llama4_vision_golden_large() {
    run_llama4_vision_golden_test("large");
}

#[test]
fn test_llama4_vision_golden_odd_dims() {
    run_llama4_vision_golden_test("odd_dims");
}

#[test]
fn test_llama4_vision_golden_grayscale() {
    run_llama4_vision_golden_test("grayscale");
}

fn load_pixtral_image_sizes(path: &Path) -> Vec<(usize, usize)> {
    let reader = npz_member(path, "image_sizes");

    let shape = reader.shape().to_vec();

    let data: Vec<i64> = reader.into_vec().expect("Failed to read array");

    let num_images = shape[0] as usize;
    (0..num_images)
        .map(|i| (data[i * 2] as usize, data[i * 2 + 1] as usize))
        .collect()
}

fn run_pixtral_golden_test(image_name: &str) {
    let golden_dir = fixture_dir("golden/pixtral");
    let image_path = fixture_dir("images").join(format!("{image_name}.jpg"));

    if !golden_dir.exists() || !image_path.exists() {
        eprintln!("Golden test fixtures for pixtral/{image_name} not found, skipping test");
        eprintln!(
            "Run: python crates/multimodal/scripts/generate_vision_golden.py --model pixtral"
        );
        return;
    }

    let npz_path = golden_dir.join(format!("golden_{image_name}.npz"));
    let config = load_config(&golden_dir.join("preprocessor_config.json"));

    let golden_pixels = load_golden_npz(&npz_path);
    let golden_shape: Vec<usize> = golden_pixels.shape().to_vec();
    let golden_image_sizes = load_pixtral_image_sizes(&npz_path);
    let golden_num_tokens = load_golden_num_tokens(&npz_path);

    let image = image::open(&image_path).expect("Failed to open image");
    let processor = PixtralProcessor::from_preprocessor_config(&config);
    let result = processor.preprocess(&[&image]).expect("Processing failed");

    let rust_image_sizes: Vec<(usize, usize)> = match result.model_specific.get("image_sizes") {
        Some(ModelSpecificValue::IntTensor { data, shape }) => {
            let num_images = shape[0];
            (0..num_images)
                .map(|i| (data[i * 2] as usize, data[i * 2 + 1] as usize))
                .collect()
        }
        _ => panic!("Expected image_sizes in model_specific"),
    };

    println!(
        "pixtral - {image_name} image - Image sizes: golden={golden_image_sizes:?}, rust={rust_image_sizes:?}"
    );
    assert_eq!(
        golden_image_sizes, rust_image_sizes,
        "image_sizes mismatch for {image_name}"
    );

    let rust_num_tokens = result.feature_token_counts[0];
    println!(
        "pixtral - {image_name} image - Tokens: golden={golden_num_tokens}, rust={rust_num_tokens}"
    );
    assert_eq!(
        golden_num_tokens, rust_num_tokens,
        "num_tokens mismatch for {image_name}"
    );

    let rust_shape = result.encoder_input.shape();
    println!("pixtral - {image_name} image - Shape: golden={golden_shape:?}, rust={rust_shape:?}");

    assert_eq!(rust_shape[0], 1, "Expected batch dim to be 1");
    assert_eq!(rust_shape[1], golden_shape[1], "Channel mismatch");
    assert!(
        rust_shape[2] >= golden_shape[2],
        "Height {} < golden height {}",
        rust_shape[2],
        golden_shape[2]
    );
    assert!(
        rust_shape[3] >= golden_shape[3],
        "Width {} < golden width {}",
        rust_shape[3],
        golden_shape[3]
    );

    let rust_pixels = result.encoder_input_flat();
    let golden_pixels_flat: Vec<f32> = golden_pixels.iter().copied().collect();

    let h = golden_shape[2];
    let w = golden_shape[3];
    let rust_w = rust_shape[3];

    let mut max_diff = 0.0f32;
    for c in 0..3 {
        for y in 0..h {
            for x in 0..w {
                let golden_idx = c * h * w + y * w + x;
                let rust_idx = c * rust_shape[2] * rust_w + y * rust_w + x;
                let diff = (rust_pixels[rust_idx] - golden_pixels_flat[golden_idx]).abs();
                max_diff = max_diff.max(diff);
            }
        }
    }

    println!("pixtral - {image_name} image - Max pixel diff: {max_diff:.6}");

    assert!(
        max_diff < 0.06,
        "Max pixel difference {max_diff} exceeds tolerance 0.06 for {image_name}"
    );
}

#[test]
fn test_pixtral_golden_square() {
    run_pixtral_golden_test("square");
}

#[test]
fn test_pixtral_golden_tall() {
    run_pixtral_golden_test("tall");
}

#[test]
fn test_pixtral_golden_wide() {
    run_pixtral_golden_test("wide");
}

#[test]
fn test_pixtral_golden_small() {
    run_pixtral_golden_test("small");
}

#[test]
fn test_pixtral_golden_tiny() {
    run_pixtral_golden_test("tiny");
}

#[test]
fn test_pixtral_golden_very_tall() {
    run_pixtral_golden_test("very_tall");
}

#[test]
fn test_pixtral_golden_very_wide() {
    run_pixtral_golden_test("very_wide");
}

#[test]
fn test_pixtral_golden_large() {
    run_pixtral_golden_test("large");
}

#[test]
fn test_pixtral_golden_odd_dims() {
    run_pixtral_golden_test("odd_dims");
}

#[test]
fn test_pixtral_golden_grayscale() {
    run_pixtral_golden_test("grayscale");
}
