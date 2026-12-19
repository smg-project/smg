//! Time model-specific image resizing, normalization and patching across image sizes.
//! Compare `cargo bench -p llm-multimodal --bench image_preprocess` with the Hugging Face
//! Transformers baseline in `scripts/bench_image_preprocess.py`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::time::Duration;

use bytes::Bytes;
use criterion::{
    criterion_group, criterion_main,
    measurement::{Measurement, ValueFormatter},
    BenchmarkGroup, BenchmarkId, Criterion, SamplingMode, Throughput,
};
use image::{codecs::jpeg::JpegEncoder, imageops::FilterType, DynamicImage, RgbImage};
use llm_multimodal::{
    buffer_pool,
    encoder_inputs::{EncoderDtype, EncoderInput, PreprocessedEncoderInputs},
    jpeg_turbo,
    types::{ImageDetail, ImageFrame, ImageSize, ImageSource},
    vision::{
        preprocessor_config::PreProcessorConfig,
        processors::{
            DeepseekV41Processor, Gemma4Processor, KimiK3Processor, Llama4VisionProcessor,
            Qwen2VLProcessor, Qwen3VLProcessor, Step3VLProcessor,
        },
        transforms, VideoClipOptions, VisionPreProcessor,
    },
    Modality,
};

/// Recycle patch and wire buffers as after a send to avoid timing a fresh zeroed allocation
/// for the size class on every iteration. Float tensors are dropped.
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

fn make_test_image(width: u32, height: u32) -> DynamicImage {
    let img = RgbImage::from_fn(width, height, |x, y| {
        image::Rgb([(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8])
    });
    DynamicImage::ImageRgb8(img)
}

fn load_preprocessor_config(model_path: &str) -> Option<PreProcessorConfig> {
    let config_path = format!("{model_path}/preprocessor_config.json");
    let json = std::fs::read_to_string(&config_path).ok()?;
    PreProcessorConfig::from_json(&json).ok()
}

// ── Full pipeline benchmarks ─────────────────────────────────────

fn bench_qwen3_vl(c: &mut Criterion) {
    let config =
        load_preprocessor_config("/raid/models/Qwen/Qwen3-VL-8B-Instruct").unwrap_or_else(|| {
            PreProcessorConfig::from_json(
                r#"{"do_resize": true, "size": {"shortest_edge": 3136, "longest_edge": 12845056}}"#,
            )
            .unwrap()
        });
    let processor = Qwen3VLProcessor::from_config_for(&config, Modality::Image);

    let sizes: &[(u32, u32)] = &[
        (224, 224),
        (640, 480),
        (1024, 768),
        (1920, 1080),
        (3840, 2160),
    ];

    let mut group = c.benchmark_group("qwen3_vl_preprocess");
    for &(w, h) in sizes {
        let image = make_test_image(w, h);
        let images = [&image];
        group.bench_with_input(
            BenchmarkId::new("single", format!("{w}x{h}")),
            &images,
            |b, imgs| {
                b.iter(|| returned(processor.preprocess(imgs).unwrap()));
            },
        );
    }
    group.finish();

    let mut group = c.benchmark_group("qwen3_vl_batch");
    for batch_size in [3, 5, 10] {
        let owned: Vec<DynamicImage> = (0..batch_size)
            .map(|i| make_test_image(640 + i * 10, 480 + i * 10))
            .collect();
        let images: Vec<&DynamicImage> = owned.iter().collect();
        group.bench_with_input(
            BenchmarkId::new("640x480", format!("batch{batch_size}")),
            &images,
            |b, imgs| {
                b.iter(|| returned(processor.preprocess(imgs).unwrap()));
            },
        );
    }
    group.finish();

    let mut group = c.benchmark_group("qwen3_vl_extreme");
    let extremes: &[(u32, u32, &str)] = &[
        (32, 32, "tiny_32x32"),
        (50, 50, "small_50x50"),
        (100, 2000, "tall_100x2000"),
        (2000, 100, "wide_2000x100"),
        (4096, 4096, "huge_4096x4096"),
    ];
    for &(w, h, label) in extremes {
        let image = make_test_image(w, h);
        let images = [&image];
        group.bench_with_input(BenchmarkId::new("single", label), &images, |b, imgs| {
            b.iter(|| returned(processor.preprocess(imgs).unwrap()));
        });
    }
    group.finish();
}

/// These sizes force a resize to the 32-pixel grid. Frames already at their target size
/// skip resizing and use borrowed bytes. Frames are patchified in pairs into one pooled
/// buffer for the whole clip. Throughput is frames per CPU-second.
fn bench_qwen3_vl_video(c: &mut Criterion<CpuTime>) {
    const FRAMES: usize = 8;
    let config = PreProcessorConfig::from_json(
        r#"{"do_resize": true, "size": {"shortest_edge": 3136, "longest_edge": 12845056}, "temporal_patch_size": 2}"#,
    )
    .unwrap();
    let processor = Qwen3VLProcessor::from_config_for(&config, Modality::Video);
    let clip = VideoClipOptions::sampled_at(2.0);

    let mut group = c.benchmark_group("qwen3_vl_video");
    group.sampling_mode(SamplingMode::Flat);
    group.throughput(Throughput::Elements(FRAMES as u64));
    for &(w, h) in &[(650, 490), (1000, 750), (1920, 1080)] {
        let frames: Vec<DynamicImage> = (0..FRAMES).map(|_| make_test_image(w, h)).collect();
        group.bench_with_input(
            BenchmarkId::new("frame", format!("{w}x{h}")),
            &frames,
            |b, frames| {
                b.iter(|| returned(processor.preprocess_video(frames, &clip).unwrap()));
            },
        );
    }
    group.finish();
}

fn bench_qwen2_vl(c: &mut Criterion) {
    let config =
        load_preprocessor_config("/raid/models/Qwen/Qwen2-VL-2B-Instruct").unwrap_or_else(|| {
            PreProcessorConfig::from_json(
                r#"{"do_resize": true, "size": {"shortest_edge": 3136, "longest_edge": 12845056}}"#,
            )
            .unwrap()
        });
    let processor = Qwen2VLProcessor::from_preprocessor_config(&config);

    let sizes: &[(u32, u32)] = &[(224, 224), (640, 480), (1024, 768), (1920, 1080)];

    let mut group = c.benchmark_group("qwen2_vl_preprocess");
    for &(w, h) in sizes {
        let image = make_test_image(w, h);
        let images = [&image];
        group.bench_with_input(
            BenchmarkId::new("single", format!("{w}x{h}")),
            &images,
            |b, imgs| {
                b.iter(|| returned(processor.preprocess(imgs).unwrap()));
            },
        );
    }
    group.finish();
}

fn bench_llama4(c: &mut Criterion) {
    let config =
        load_preprocessor_config("/raid/models/meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8")
            .unwrap_or_else(|| {
                PreProcessorConfig::from_json(
                    r#"{"do_resize": true, "size": {"height": 336, "width": 336}}"#,
                )
                .unwrap()
            });
    let processor = Llama4VisionProcessor::from_preprocessor_config(&config);

    let sizes: &[(u32, u32)] = &[
        (224, 224),
        (336, 336),
        (640, 480),
        (1024, 768),
        (1920, 1080),
    ];

    let mut group = c.benchmark_group("llama4_preprocess");
    for &(w, h) in sizes {
        let image = make_test_image(w, h);
        let images = [&image];
        group.bench_with_input(
            BenchmarkId::new("single", format!("{w}x{h}")),
            &images,
            |b, imgs| {
                b.iter(|| returned(processor.preprocess(imgs).unwrap()));
            },
        );
    }
    group.finish();
}

// ── Per-step profiling benchmarks ────────────────────────────────

fn bench_individual_steps(c: &mut Criterion) {
    let sizes: &[(u32, u32)] = &[(640, 480), (1024, 768), (1920, 1080)];

    let mut group = c.benchmark_group("step_resize");
    for &(w, h) in sizes {
        let image = make_test_image(w, h);
        let processor = Qwen3VLProcessor::new();
        let (th, tw) = processor.smart_resize(h as usize, w as usize).unwrap();
        group.bench_with_input(
            BenchmarkId::new("fir_bilinear", format!("{w}x{h}")),
            &image,
            |b, img| {
                b.iter(|| transforms::resize(img, tw as u32, th as u32, FilterType::Triangle));
            },
        );
    }
    group.finish();

    let mut group = c.benchmark_group("step_to_tensor");
    for &(w, h) in sizes {
        let image = make_test_image(w, h);
        group.bench_with_input(
            BenchmarkId::new("rgb8", format!("{w}x{h}")),
            &image,
            |b, img| {
                b.iter(|| transforms::to_tensor(img));
            },
        );
    }
    group.finish();

    let mut group = c.benchmark_group("step_normalize");
    let mean = [0.5, 0.5, 0.5];
    let std = [0.5, 0.5, 0.5];
    for &(w, h) in sizes {
        let image = make_test_image(w, h);
        let tensor = transforms::to_tensor(&image);
        group.bench_with_input(
            BenchmarkId::new("f32", format!("{w}x{h}")),
            &tensor,
            |b, t| {
                b.iter_batched(
                    || t.clone(),
                    |mut fresh| transforms::normalize(&mut fresh, &mean, &std),
                    criterion::BatchSize::SmallInput,
                );
            },
        );
    }
    group.finish();
}

fn bench_llama4_steps(c: &mut Criterion) {
    let config =
        load_preprocessor_config("/raid/models/meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8")
            .unwrap_or_else(|| {
                PreProcessorConfig::from_json(
                    r#"{"do_resize": true, "size": {"height": 336, "width": 336}}"#,
                )
                .unwrap()
            });
    let processor = Llama4VisionProcessor::from_preprocessor_config(&config);

    let sizes: &[(u32, u32)] = &[(640, 480), (1024, 768), (1920, 1080)];

    let mut group = c.benchmark_group("llama4_steps");
    for &(w, h) in sizes {
        let image = make_test_image(w, h);

        group.bench_with_input(
            BenchmarkId::new("full_preprocess", format!("{w}x{h}")),
            &image,
            |b, img| {
                let imgs = [img];
                b.iter(|| returned(processor.preprocess(&imgs).unwrap()));
            },
        );

        // This generic bilinear path handles empty sides in full_preprocess. For these sizes,
        // full_preprocess uses the private torch uint8 resizer, inaccessible to the benchmark.
        group.bench_with_input(
            BenchmarkId::new("resize_only", format!("{w}x{h}")),
            &image,
            |b, img| {
                b.iter(|| transforms::resize(img, 336, 336, FilterType::Triangle));
            },
        );

        let tile_img = make_test_image(336, 336);
        group.bench_with_input(
            BenchmarkId::new("tensor_normalize_336", format!("{w}x{h}")),
            &tile_img,
            |b, img| {
                b.iter(|| {
                    transforms::to_tensor_and_normalize(img, &[0.5, 0.5, 0.5], &[0.5, 0.5, 0.5])
                });
            },
        );
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_qwen3_vl,
    bench_qwen2_vl,
    bench_llama4,
    bench_llama4_steps,
    bench_individual_steps,
    bench_fused_to_tensor_normalize,
    bench_to_rgb8,
    bench_resize_detailed,
);
criterion_group!(
    name = wire_benches;
    config = Criterion::default().with_measurement(CpuTime);
    targets = bench_wire_write, bench_deepseek_v41, bench_step3_vl, bench_gemma4, bench_decode_preprocess, bench_qwen3_vl_video
);
criterion_main!(benches, wire_benches);

fn bench_fused_to_tensor_normalize(c: &mut Criterion) {
    let sizes: &[(u32, u32)] = &[(640, 480), (1024, 768), (1920, 1080)];
    let mean = [0.5, 0.5, 0.5];
    let std = [0.5, 0.5, 0.5];

    let mut group = c.benchmark_group("step_to_tensor_normalize_fused");
    for &(w, h) in sizes {
        let image = make_test_image(w, h);
        group.bench_with_input(
            BenchmarkId::new("fused", format!("{w}x{h}")),
            &image,
            |b, img| {
                b.iter(|| transforms::to_tensor_and_normalize(img, &mean, &std));
            },
        );
    }
    group.finish();
}

fn bench_to_rgb8(c: &mut Criterion) {
    let sizes: &[(u32, u32)] = &[(640, 480), (1024, 768), (1920, 1080)];

    let mut group = c.benchmark_group("step_to_rgb8");
    for &(w, h) in sizes {
        let image = make_test_image(w, h);
        group.bench_with_input(
            BenchmarkId::new("rgb8", format!("{w}x{h}")),
            &image,
            |b, img| {
                b.iter(|| img.to_rgb8());
            },
        );
    }
    group.finish();

    let mut group = c.benchmark_group("step_to_rgb8_noop");
    for &(w, h) in sizes {
        let image = make_test_image(w, h);
        let rgb = DynamicImage::ImageRgb8(image.to_rgb8());
        group.bench_with_input(
            BenchmarkId::new("already_rgb8", format!("{w}x{h}")),
            &rgb,
            |b, img| {
                b.iter(|| img.to_rgb8());
            },
        );
    }
    group.finish();
}

fn bench_resize_detailed(c: &mut Criterion) {
    let processor = Qwen3VLProcessor::new();

    let mut group = c.benchmark_group("step_resize_full_pipeline");
    let sizes: &[(u32, u32)] = &[(640, 480), (1024, 768), (1920, 1080)];
    for &(w, h) in sizes {
        let image = make_test_image(w, h);
        let (th, tw) = processor.smart_resize(h as usize, w as usize).unwrap();

        group.bench_with_input(
            BenchmarkId::new("fir", format!("{w}x{h}->{tw}x{th}")),
            &image,
            |b, img| {
                b.iter(|| transforms::resize(img, tw as u32, th as u32, FilterType::Triangle));
            },
        );

        group.bench_with_input(
            BenchmarkId::new("image_crate", format!("{w}x{h}->{tw}x{th}")),
            &image,
            |b, img| {
                b.iter(|| img.resize_exact(tw as u32, th as u32, FilterType::Triangle));
            },
        );
    }
    group.finish();
}

// ── The wire write: two passes against one ───────────────────────

/// CPU nanoseconds across all process threads, including the preprocessing pool, exclude
/// other processes' time slices. On one pinned core this measures time spent doing the work.
struct CpuTime;

fn process_cpu_time() -> Duration {
    let now = rustix::time::clock_gettime(rustix::time::ClockId::ProcessCPUTime);
    Duration::new(now.tv_sec as u64, now.tv_nsec as u32)
}

impl Measurement for CpuTime {
    type Intermediate = Duration;
    type Value = Duration;

    fn start(&self) -> Duration {
        process_cpu_time()
    }

    fn end(&self, start: Duration) -> Duration {
        process_cpu_time().saturating_sub(start)
    }

    fn add(&self, v1: &Duration, v2: &Duration) -> Duration {
        *v1 + *v2
    }

    fn zero(&self) -> Duration {
        Duration::ZERO
    }

    fn to_f64(&self, value: &Duration) -> f64 {
        value.as_nanos() as f64
    }

    fn formatter(&self) -> &dyn ValueFormatter {
        &CpuTimeFormatter
    }
}

struct CpuTimeFormatter;

impl ValueFormatter for CpuTimeFormatter {
    fn scale_values(&self, typical: f64, values: &mut [f64]) -> &'static str {
        let (factor, unit) = if typical < 1e3 {
            (1.0, "cpu-ns")
        } else if typical < 1e6 {
            (1e-3, "cpu-µs")
        } else if typical < 1e9 {
            (1e-6, "cpu-ms")
        } else {
            (1e-9, "cpu-s")
        };
        for value in values {
            *value *= factor;
        }
        unit
    }

    fn scale_throughputs(
        &self,
        typical: f64,
        throughput: &Throughput,
        values: &mut [f64],
    ) -> &'static str {
        let (count, what) = match *throughput {
            Throughput::Bytes(bytes) | Throughput::BytesDecimal(bytes) => (bytes as f64, "B"),
            Throughput::Bits(bits) => (bits as f64, "bit"),
            Throughput::Elements(elements) | Throughput::ElementsAndBytes { elements, .. } => {
                (elements as f64, "elem")
            }
        };
        let per_second = count * 1e9 / typical;
        let (factor, unit) = match (per_second, what) {
            (rate, "B") if rate >= 1e9 => (1e-9, "GB/cpu-s"),
            (rate, "B") if rate >= 1e6 => (1e-6, "MB/cpu-s"),
            (_, "B") => (1e-3, "KB/cpu-s"),
            (rate, "bit") if rate >= 1e9 => (1e-9, "Gbit/cpu-s"),
            (rate, "bit") if rate >= 1e6 => (1e-6, "Mbit/cpu-s"),
            (_, "bit") => (1e-3, "Kbit/cpu-s"),
            (rate, _) if rate >= 1e9 => (1e-9, "Gelem/cpu-s"),
            (rate, _) if rate >= 1e6 => (1e-6, "Melem/cpu-s"),
            (_, _) => (1e-3, "Kelem/cpu-s"),
        };
        for value in values {
            *value = count * 1e9 / *value * factor;
        }
        unit
    }

    fn scale_for_machines(&self, _values: &mut [f64]) -> &'static str {
        "cpu-ns"
    }
}

/// bf16 (the vector formula's write) and f32. Classes marked `true` in the tables below also
/// measure the table-based f16 write.
const WIRE_DTYPES: [EncoderDtype; 2] = [EncoderDtype::BFloat16, EncoderDtype::Float32];

/// Time the two-pass write (`preprocess`, then the wire write assembly performs) against the
/// one-pass `preprocess_wire` for each dtype. Both arms produce the same bytes and recycle them.
fn bench_wire_arms<P: VisionPreProcessor>(
    group: &mut BenchmarkGroup<'_, CpuTime>,
    processor: &P,
    class: &str,
    images: &[&DynamicImage],
    with_float16: bool,
) {
    let mut dtypes = WIRE_DTYPES.to_vec();
    if with_float16 {
        dtypes.push(EncoderDtype::Float16);
    }
    for dtype in dtypes {
        let short = match dtype {
            EncoderDtype::BFloat16 => "bf16",
            EncoderDtype::Float16 => "f16",
            EncoderDtype::Float32 => "f32",
            EncoderDtype::Uint8 => "u8",
        };
        group.bench_with_input(
            BenchmarkId::new(format!("two_pass_{short}"), class),
            images,
            |b, imgs| {
                b.iter(|| {
                    buffer_pool::recycle(
                        processor
                            .preprocess(imgs)
                            .unwrap()
                            .encoder_input
                            .into_bytes_as(dtype)
                            .unwrap(),
                    );
                });
            },
        );
        group.bench_with_input(
            BenchmarkId::new(format!("one_pass_{short}"), class),
            images,
            |b, imgs| {
                b.iter(|| {
                    buffer_pool::recycle(
                        processor
                            .preprocess_wire(imgs, dtype)
                            .expect("the pixel-byte processors write wires")
                            .unwrap()
                            .encoder_input
                            .into_bytes_as(dtype)
                            .unwrap(),
                    );
                });
            },
        );
    }
}

/// A target in the label means both paths resize first. Otherwise only patch layout and
/// writing differ.
fn wire_class(w: u32, h: u32, target: (usize, usize)) -> String {
    let (th, tw) = target;
    if (tw as u32, th as u32) == (w, h) {
        format!("{w}x{h}")
    } else {
        format!("{w}x{h}-to-{tw}x{th}")
    }
}

// ── DeepSeek V4.1: one image per size class ──────────────────────

/// Per-image CPU time includes fitting or stretching to the grid and normalizing patches.
fn bench_deepseek_v41(c: &mut Criterion<CpuTime>) {
    let config = PreProcessorConfig::from_json(
        r#"{"patch_size": 14, "min_pixels": 295936, "downsample_ratio": 3, "max_image_tokens": 1024}"#,
    )
    .unwrap();
    let processor = DeepseekV41Processor::from_preprocessor_config(&config);
    // Median dimensions of each size class in an image corpus.
    let classes: &[(&str, u32, u32)] = &[
        ("small", 300, 232),
        ("medium", 640, 480),
        ("large", 1024, 768),
        ("document", 1240, 1754),
        ("scan", 2048, 1536),
        ("huge", 4096, 3072),
    ];
    let mut group = c.benchmark_group("deepseek_v41");
    group
        .sample_size(20)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(2));
    for &(class, w, h) in classes {
        let plan = processor.plan_image_grid(w, h);
        let image = make_test_image(w, h);
        let images = [&image];
        group.bench_with_input(
            BenchmarkId::new(
                "single",
                format!(
                    "{class}-{w}x{h}-to-{}x{}",
                    plan.best_width, plan.best_height
                ),
            ),
            &images,
            |b, imgs| b.iter(|| returned(processor.preprocess(imgs).unwrap())),
        );
    }
    group.finish();
}

// ── Step3-VL: one image per size class ───────────────────────────

/// Per-image CPU time includes Pillow resizes and normalized antialiased resizing to 728 px
/// for the global view and 504 px per crop. These cases range from zero crops to 30 after
/// capping the 4K scan.
fn bench_step3_vl(c: &mut Criterion<CpuTime>) {
    let processor = Step3VLProcessor::new();
    let classes: &[(&str, u32, u32)] = &[
        ("small", 300, 232),
        ("medium", 640, 480),
        ("large", 1024, 768),
        ("document", 1240, 1754),
        ("scan", 2048, 1536),
        ("huge", 4096, 3072),
    ];
    let mut group = c.benchmark_group("step3_vl");
    group
        .sample_size(20)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(2));
    for &(class, w, h) in classes {
        let plan = processor.plan(w, h);
        let image = make_test_image(w, h);
        let images = [&image];
        group.bench_with_input(
            BenchmarkId::new(
                "single",
                format!("{class}-{w}x{h}-crops{}", plan.num_patches()),
            ),
            &images,
            |b, imgs| b.iter(|| returned(processor.preprocess(imgs).unwrap())),
        );
    }
    group.finish();
}

// ── One image request at one thread: decode and preprocess ───────

/// Baseline JPEG at quality 90 matches the usual request format.
fn jpeg_bytes(image: &DynamicImage) -> Bytes {
    let mut encoded = Vec::new();
    JpegEncoder::new_with_quality(&mut encoded, 90)
        .encode_image(image)
        .unwrap();
    Bytes::from(encoded)
}

/// First access tries TurboJPEG when loaded, with the pure-Rust JPEG decoder as fallback.
fn decode_and_preprocess<P: VisionPreProcessor>(processor: &P, encoded: &Bytes, size: ImageSize) {
    let frame = ImageFrame::encoded(
        encoded.clone(),
        ImageDetail::Auto,
        ImageSource::InlineBytes,
        String::new(),
        size,
        None,
    );
    let images = [frame.image().unwrap()];
    wire_request(processor, &images);
}

/// As after a send, recycle the bf16 wire buffer. Processors without a one-pass write
/// produce patches for a separate wire write.
fn wire_request<P: VisionPreProcessor>(processor: &P, images: &[&DynamicImage]) {
    let inputs = processor
        .preprocess_wire(images, EncoderDtype::BFloat16)
        .unwrap_or_else(|| processor.preprocess(images))
        .unwrap();
    buffer_pool::recycle(
        inputs
            .encoder_input
            .into_bytes_as(EncoderDtype::BFloat16)
            .unwrap(),
    );
}

/// At one thread, 768x768 isolates the one-pass write. At 896x896, 3136 patches exceed the
/// 2520 budget, forcing a resize to 768x768. The other sizes also include resampling and a
/// write of about 1.9 million elements per image.
fn bench_gemma4(c: &mut Criterion<CpuTime>) {
    let processor = Gemma4Processor::new();
    let mut group = c.benchmark_group("gemma4_preprocess");
    group
        .sample_size(20)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(2));
    for (w, h) in [
        (256, 256),
        (1024, 768),
        (1920, 1080),
        (768, 768),
        (896, 896),
    ] {
        let image = make_test_image(w, h);
        let images = [&image];
        group.bench_with_input(
            BenchmarkId::new("one_image", format!("{w}x{h}")),
            &images,
            |b, imgs| b.iter(|| wire_request(&processor, imgs)),
        );
    }
    let image = make_test_image(1024, 768);
    let batch: Vec<&DynamicImage> = (0..10).map(|_| &image).collect();
    group.bench_with_input(
        BenchmarkId::new("batch", "10x1024x768"),
        &batch,
        |b, imgs| b.iter(|| wire_request(&processor, imgs)),
    );
    group.finish();
}

/// Use one thread to track CPU time for the 1024x768 case, sensitive to decode and wire costs.
#[expect(
    clippy::print_stderr,
    reason = "the decoder the rows ran through is printed once beside them"
)]
fn bench_decode_preprocess(c: &mut Criterion<CpuTime>) {
    eprintln!(
        "decode_preprocess rows decode through {}",
        if jpeg_turbo::turbojpeg_available() {
            "TurboJPEG"
        } else {
            "the pure-Rust JPEG decoder (libturbojpeg.so.0 did not load)"
        }
    );
    let (w, h) = (1024, 768);
    let colour = make_test_image(w, h);
    let grey = DynamicImage::ImageLuma8(colour.to_luma8());
    let size = ImageSize::new(w, h);
    let classes = [
        ("jpeg", jpeg_bytes(&colour)),
        ("jpeg_grey", jpeg_bytes(&grey)),
    ];
    let deepseek = DeepseekV41Processor::from_preprocessor_config(
        &PreProcessorConfig::from_json(
            r#"{"patch_size": 14, "min_pixels": 295936, "downsample_ratio": 3, "max_image_tokens": 1024}"#,
        )
        .unwrap(),
    );
    let kimi = KimiK3Processor::from_preprocessor_config(&PreProcessorConfig::default());
    let gemma4 = Gemma4Processor::new();
    let mut group = c.benchmark_group("decode_preprocess");
    group
        .sample_size(20)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(2));
    for (class, encoded) in &classes {
        group.bench_with_input(
            BenchmarkId::new(format!("deepseek_v41_{class}"), format!("{w}x{h}")),
            encoded,
            |b, encoded| b.iter(|| decode_and_preprocess(&deepseek, encoded, size)),
        );
        group.bench_with_input(
            BenchmarkId::new(format!("kimi_k3_{class}"), format!("{w}x{h}")),
            encoded,
            |b, encoded| b.iter(|| decode_and_preprocess(&kimi, encoded, size)),
        );
        group.bench_with_input(
            BenchmarkId::new(format!("gemma4_{class}"), format!("{w}x{h}")),
            encoded,
            |b, encoded| b.iter(|| decode_and_preprocess(&gemma4, encoded, size)),
        );
    }
    group.finish();
}

/// For pixel-byte processors, include sizes just off a resize target as well as common
/// and extreme sizes.
fn bench_wire_write(c: &mut Criterion<CpuTime>) {
    let config = PreProcessorConfig::from_json(
        r#"{"do_resize": true, "size": {"shortest_edge": 3136, "longest_edge": 12845056}}"#,
    )
    .unwrap();

    let qwen3 = Qwen3VLProcessor::from_config_for(&config, Modality::Image);
    // (width, height, measured in float16 too)
    let qwen3_classes: &[(u32, u32, bool)] = &[
        (320, 256, false),
        (640, 480, true),
        (648, 486, false),
        (1280, 960, true),
        (1296, 972, false),
        (1920, 1080, false),
        (3840, 2160, false),
        (32, 32, false),
        (100, 2000, false),
        (2000, 100, false),
        (4096, 4096, false),
    ];
    let mut group = c.benchmark_group("qwen3_vl_wire");
    group
        .sample_size(20)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(2));
    for &(w, h, with_float16) in qwen3_classes {
        let target = qwen3.smart_resize(h as usize, w as usize).unwrap();
        let class = wire_class(w, h, target);
        let image = make_test_image(w, h);
        let images = [&image];
        bench_wire_arms(&mut group, &qwen3, &class, &images, with_float16);
    }
    group.finish();

    let qwen2 = Qwen2VLProcessor::from_preprocessor_config(&config);
    let qwen2_classes: &[(u32, u32, bool)] = &[
        (644, 476, true),
        (640, 480, false),
        (1288, 952, false),
        (1920, 1080, false),
    ];
    let mut group = c.benchmark_group("qwen2_vl_wire");
    group
        .sample_size(20)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(2));
    for &(w, h, with_float16) in qwen2_classes {
        let target = qwen2.smart_resize(h as usize, w as usize).unwrap();
        let class = wire_class(w, h, target);
        let image = make_test_image(w, h);
        let images = [&image];
        bench_wire_arms(&mut group, &qwen2, &class, &images, with_float16);
    }
    group.finish();

    // Llama 4 normalizes in bf16 steps with its own vector formula. Cover an unscaled tile,
    // a full canvas with a global view and a photo that needs resizing.
    let llama4 = Llama4VisionProcessor::from_preprocessor_config(
        &PreProcessorConfig::from_json(
            r#"{"do_resize": true, "size": {"height": 336, "width": 336}}"#,
        )
        .unwrap(),
    );
    let mut group = c.benchmark_group("llama4_wire");
    group
        .sample_size(20)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(2));
    for &(w, h) in &[(336u32, 336u32), (1344, 1344), (1920, 1080)] {
        let image = make_test_image(w, h);
        let images = [&image];
        bench_wire_arms(&mut group, &llama4, &format!("{w}x{h}"), &images, true);
    }
    group.finish();
}
