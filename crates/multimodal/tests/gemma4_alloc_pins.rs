//! Dedicated allocation, pool-retention, dirty-pool parity, and refusal pin executable for
//! Gemma 4 still-image pooled bicubic resize.
//! Run: `cargo test -p llm-multimodal --test gemma4_alloc_pins -- --test-threads=1`.
#![allow(clippy::expect_used)]

mod common;

use std::sync::Mutex;

use common::counting_alloc::{Counting, OWN};
use image::{DynamicImage, RgbImage};
use llm_multimodal::{
    buffer_pool, configure_parallelism,
    encoder_inputs::EncoderDtype,
    types::{Modality, RgbFrameRef},
    vision::{
        preprocessor_config::PreProcessorConfig, processor::VideoClipOptions,
        processors::Gemma4Processor, transforms::TransformError, VisionPreProcessor,
    },
    Parallelism,
};

#[global_allocator]
static GLOBAL: Counting = Counting;

static SERIAL: Mutex<()> = Mutex::new(());

#[derive(Debug, Clone, Copy)]
struct AllocDelta {
    bytes: usize,
    large: usize,
}

fn counted<T>(work: impl FnOnce() -> T) -> (T, AllocDelta) {
    let [_, bytes, large] = OWN.get();
    let value = work();
    let [_, bytes_after, large_after] = OWN.get();
    (
        value,
        AllocDelta {
            bytes: bytes_after - bytes,
            large: large_after - large,
        },
    )
}

fn make_rgb(w: u32, h: u32, seed: u8) -> DynamicImage {
    let raw: Vec<u8> = (0..w as usize * h as usize * 3)
        .map(|i| ((i * 19 + seed as usize * 37 + (i >> 7)) % 251) as u8)
        .collect();
    DynamicImage::ImageRgb8(RgbImage::from_raw(w, h, raw).expect("rgb"))
}

fn seed_dirty_pool() {
    let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
    for shift in 18..=24 {
        let cap = 1_usize << shift;
        buffer_pool::recycle(vec![0xa5_u8; cap]);
    }
}

#[test]
fn gemma4_still_wire_pools_resize_buffers_and_keeps_refusals_and_video_fresh() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );

    let processor = Gemma4Processor::new();

    // 1. Dirty-pool parity across all three float wires and boundary shapes (single-row band,
    // identity size, oblong, tiny 1x1, standard, and mixed-size batch).
    let single_row_cfg = PreProcessorConfig::from_json(
        r#"{"patch_size":16,"pooling_kernel_size":1,"max_soft_tokens":70,"do_resize":true,"do_rescale":true,"do_normalize":false,"resample":3}"#,
    )
    .expect("single-row config");
    let single_row_proc =
        Gemma4Processor::from_config_for(&single_row_cfg, Modality::Image).expect("proc");
    let single_row_img = make_rgb(64, 16, 5);
    let tiny = make_rgb(1, 1, 1);
    let oblong = make_rgb(1600, 48, 2);
    let exact = make_rgb(48, 48, 3);
    let medium = make_rgb(640, 480, 4);
    let large = make_rgb(1024, 768, 6);

    for dtype in [
        EncoderDtype::Float32,
        EncoderDtype::Float16,
        EncoderDtype::BFloat16,
    ] {
        seed_dirty_pool();
        let got = single_row_proc
            .preprocess_wire(&[&single_row_img], dtype)
            .expect("wire")
            .expect("single-row wire")
            .encoder_input
            .into_bytes_as(dtype)
            .expect("bytes");
        let want = single_row_proc
            .preprocess(&[&single_row_img])
            .expect("fresh")
            .encoder_input
            .into_bytes_as(dtype)
            .expect("bytes");
        assert_eq!(
            got, want,
            "single-row band dirty-pool mismatch on {dtype:?}"
        );

        for (label, batch) in [
            ("1x1", vec![&tiny]),
            ("oblong", vec![&oblong]),
            ("identity-48x48", vec![&exact]),
            ("640x480", vec![&medium]),
            ("1024x768", vec![&large]),
            ("mixed-batch", vec![&medium, &large, &exact]),
        ] {
            seed_dirty_pool();
            let got = processor
                .preprocess_wire(&batch, dtype)
                .expect("wire")
                .expect(label)
                .encoder_input
                .into_bytes_as(dtype)
                .expect("bytes");
            let want = processor
                .preprocess(&batch)
                .expect("fresh")
                .encoder_input
                .into_bytes_as(dtype)
                .expect("bytes");
            assert_eq!(got, want, "dirty-pool mismatch on {label} {dtype:?}");
        }
    }

    // 2. Warm allocation pin & exact pool retention: after warming one 1024x768 request and
    // recycling its wire, a second request allocates zero large buffers on x86_64 and two quiet
    // trims reclaim every pooled byte (no double-return or leak).
    let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
    let warm_out = processor
        .preprocess_wire(&[&large], EncoderDtype::BFloat16)
        .expect("bf16")
        .expect("warm");
    buffer_pool::recycle(
        warm_out
            .encoder_input
            .into_bytes_as(EncoderDtype::BFloat16)
            .expect("bf16"),
    );

    let (second_out, warm_delta) = counted(|| {
        processor
            .preprocess_wire(&[&large], EncoderDtype::BFloat16)
            .expect("bf16")
            .expect("second")
    });
    let wire_bytes = second_out
        .encoder_input
        .into_bytes_as(EncoderDtype::BFloat16)
        .expect("bf16");
    let wire_cap = buffer_pool::allocation_capacity(wire_bytes.len());
    buffer_pool::recycle(wire_bytes);

    let freed_after_one = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
    let freed_after_trim = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
    assert_eq!(
        freed_after_trim, 0,
        "two quiet trims must empty the buffer pool"
    );

    #[cfg(target_arch = "x86_64")]
    {
        assert_eq!(
            warm_delta.large, 0,
            "warm Gemma 4 wire request must reuse pooled wire, frame, and band: {warm_delta:?}"
        );
        // Warm request allocates `positions` (40 KiB) plus per-band height scratch (~10 KiB on
        // AVX2/AVX-512, ~44 KiB in portable `pil_v_band`), well below any 512 KiB band / 2 MiB frame.
        let warm_byte_slack = if (std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
            && std::arch::is_x86_feature_detected!("avx512vbmi"))
            || std::arch::is_x86_feature_detected!("avx2")
        {
            96 * 1024
        } else {
            160 * 1024
        };
        assert!(
            warm_delta.bytes < warm_byte_slack,
            "warm Gemma 4 wire request allocated unexpected bytes: {warm_delta:?} slack={warm_byte_slack}"
        );
        // 1024x768 plans to 912x672 (1,838,592 B -> 2 MiB frame class), wire is 4 MiB, and one
        // pooled band buffer sits at or below 1 MiB.
        let frame_cap = buffer_pool::allocation_capacity(912 * 672 * 3);
        assert!(
            freed_after_one >= wire_cap + frame_cap
                && freed_after_one <= wire_cap + frame_cap + (1 << 20),
            "pool retention after one request out of expected single-frame+band bounds: freed={freed_after_one} wire_cap={wire_cap} frame_cap={frame_cap}"
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        assert!(warm_delta.bytes > 0 && freed_after_one >= wire_cap);
    }

    // 3. Invalid shapes and zero sides refuse BEFORE taking anything from the pool.
    let zero_w = DynamicImage::ImageRgb8(RgbImage::new(0, 16));
    let zero_h = DynamicImage::ImageRgb8(RgbImage::new(16, 0));
    let no_resize_cfg = PreProcessorConfig::from_json(
        r#"{"patch_size":16,"pooling_kernel_size":3,"max_soft_tokens":280,"do_resize":false,"do_rescale":true,"do_normalize":false}"#,
    )
    .expect("no-resize cfg");
    let no_resize_proc =
        Gemma4Processor::from_config_for(&no_resize_cfg, Modality::Image).expect("proc");
    let unaligned = make_rgb(50, 50, 9);

    for (label, proc_ref, batch) in [
        ("zero width", &processor, vec![&zero_w]),
        ("zero height", &processor, vec![&zero_h]),
        ("good then zero width", &processor, vec![&large, &zero_w]),
        ("unaligned no-resize", &no_resize_proc, vec![&unaligned]),
    ] {
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        let (res, delta) = counted(|| {
            proc_ref
                .preprocess_wire(&batch, EncoderDtype::BFloat16)
                .expect("bf16")
        });
        assert!(
            matches!(res, Err(TransformError::ShapeError(_))),
            "{label}: expected ShapeError, got {res:?}"
        );
        assert_eq!(
            delta.large, 0,
            "{label}: invalid shape must refuse before any pool take: {delta:?}"
        );
        assert_eq!(
            buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet(),
            0,
            "{label}: invalid shape must leave pool empty"
        );
    }

    // Refused wire reservation returns ReserveRefused and leaves the pool clean.
    let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
    let _refuse = common::counting_alloc::refuse(wire_cap);
    let refused = processor
        .preprocess_wire(&[&large], EncoderDtype::BFloat16)
        .expect("bf16");
    drop(_refuse);
    assert!(
        matches!(refused, Err(TransformError::ReserveRefused(_))),
        "refused wire must return ReserveRefused, got {refused:?}"
    );
    assert_eq!(
        buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet(),
        0,
        "refused wire must leave pool empty"
    );

    // 4. Video stays on the fresh/scratch road and never recycles resized RGB frames into the
    // byte pool (`trim_if_quiet` reclaims only the f32 tensor shelf, 0 byte-pool frames).
    let video_cfg = PreProcessorConfig::from_json(
        r#"{"patch_size":16,"pooling_kernel_size":3,"max_soft_tokens":70,"num_frames":32,"do_resize":true,"do_rescale":true,"do_normalize":true,"image_mean":[0.0,0.0,0.0],"image_std":[1.0,1.0,1.0],"resample":3,"video_processor_type":"Gemma4VideoProcessor"}"#,
    )
    .expect("video cfg");
    let video_proc =
        Gemma4Processor::from_config_for(&video_cfg, Modality::Video).expect("video proc");
    let clip = VideoClipOptions::sampled_at(1.0);
    let frame_raw = vec![42_u8; 640 * 480 * 3];
    let frame = RgbFrameRef {
        width: 640,
        height: 480,
        data: &frame_raw,
    };
    let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
    let video_out = video_proc
        .preprocess_video_rgb(&[frame], &clip)
        .expect("video");
    drop(video_out);
    let video_freed = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
    // 70 soft tokens * 9 patches * 768 floats * 4 B = 1,935,360 B (no 2-4 MiB u8 frame pooled).
    let expected_f32_shelf_bytes = 70 * 9 * 16 * 16 * 3 * size_of::<f32>();
    assert!(
        video_freed <= expected_f32_shelf_bytes,
        "video must not pool resized u8 frames or bands: freed={video_freed} expected_shelf<={expected_f32_shelf_bytes}"
    );
}
