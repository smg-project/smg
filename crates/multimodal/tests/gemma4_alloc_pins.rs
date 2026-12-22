//! Dedicated allocation, pool-retention, dirty-pool parity, and refusal pin executable for
//! Gemma 4 still-image pooled bicubic resize.
//! Run: `cargo test -p llm-multimodal --test gemma4_alloc_pins`.
#![allow(clippy::expect_used)]

mod common;

use common::counting_alloc::{counted, Counting, LARGE};
use image::{DynamicImage, RgbImage};
use llm_multimodal::{
    buffer_pool, configure_parallelism,
    encoder_inputs::{EncoderDtype, ModelSpecificValue},
    types::{Modality, RgbFrameRef},
    vision::{
        preprocessor_config::PreProcessorConfig, processor::VideoClipOptions,
        processors::Gemma4Processor, transforms::TransformError, VisionPreProcessor,
    },
    Parallelism,
};

#[global_allocator]
static GLOBAL: Counting = Counting;

fn make_rgb(w: u32, h: u32, seed: u8) -> DynamicImage {
    let raw: Vec<u8> = (0..w as usize * h as usize * 3)
        .map(|i| ((i * 19 + seed as usize * 37 + (i >> 7)) % 251) as u8)
        .collect();
    DynamicImage::ImageRgb8(RgbImage::from_raw(w, h, raw).expect("rgb"))
}

fn seed_dirty_pool() {
    let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
    for shift in 18..=25 {
        let cap = 1_usize << shift;
        buffer_pool::recycle(vec![0xa5_u8; cap]);
    }
}

#[test]
fn gemma4_still_wire_pools_resize_buffers_and_keeps_refusals_and_video_fresh() {
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );

    let processor = Gemma4Processor::new();

    // 1. Dirty-pool parity across all three float wires and boundary shapes (true single-row band,
    // true identity size, bilinear non-CatmullRom filter, oblong, 1x1, standard, and mixed batch).
    let single_row_cfg = PreProcessorConfig::from_json(
        r#"{"patch_size":16,"pooling_kernel_size":1,"max_soft_tokens":70,"do_resize":true,"do_rescale":true,"do_normalize":false,"resample":3}"#,
    )
    .expect("single-row config");
    let single_row_proc =
        Gemma4Processor::from_config_for(&single_row_cfg, Modality::Image).expect("proc");
    // 1120x32 downscales to 784x16 (49x1 patches -> grid_h == 1).
    let single_row_img = make_rgb(1120, 32, 5);
    let bilinear_cfg = PreProcessorConfig::from_json(
        r#"{"patch_size":16,"pooling_kernel_size":3,"max_soft_tokens":280,"do_resize":true,"do_rescale":true,"do_normalize":false,"resample":2}"#,
    )
    .expect("bilinear config");
    let bilinear_proc =
        Gemma4Processor::from_config_for(&bilinear_cfg, Modality::Image).expect("bilinear proc");
    let tiny = make_rgb(1, 1, 1);
    let oblong = make_rgb(1600, 48, 2);
    // 768x768 is a fixed point of target_size at max_soft_tokens=280, taking the identity branch.
    let identity = make_rgb(768, 768, 3);
    let medium = make_rgb(640, 480, 4);
    let large = make_rgb(1024, 768, 6);

    for dtype in [
        EncoderDtype::Float32,
        EncoderDtype::Float16,
        EncoderDtype::BFloat16,
    ] {
        seed_dirty_pool();
        let got_out = single_row_proc
            .preprocess_wire(&[&single_row_img], dtype)
            .unwrap_or_else(|| panic!("single-row {dtype:?}: missing wire"))
            .unwrap_or_else(|e| panic!("single-row {dtype:?}: {e}"));
        assert_eq!(
            got_out.feature_token_counts,
            vec![49],
            "single-row {dtype:?} must plan 49x1 patches"
        );
        let Some(ModelSpecificValue::IntTensor { data: pos, .. }) =
            got_out.model_specific.get("pixel_position_ids")
        else {
            panic!("single-row {dtype:?}: missing pixel_position_ids");
        };
        assert!(
            pos[..49 * 2].as_chunks::<2>().0.iter().all(|xy| xy[1] == 0),
            "single-row {dtype:?} must have grid_h == 1 (all y == 0)"
        );
        let got = got_out
            .encoder_input
            .into_bytes_as(dtype)
            .unwrap_or_else(|e| panic!("single-row {dtype:?} bytes: {e}"));
        let want = single_row_proc
            .preprocess(&[&single_row_img])
            .unwrap_or_else(|e| panic!("single-row fresh {dtype:?}: {e}"))
            .encoder_input
            .into_bytes_as(dtype)
            .unwrap_or_else(|e| panic!("single-row fresh bytes {dtype:?}: {e}"));
        assert_eq!(
            got, want,
            "single-row band dirty-pool mismatch on {dtype:?}"
        );

        seed_dirty_pool();
        let bi_got = bilinear_proc
            .preprocess_wire(&[&medium], dtype)
            .unwrap_or_else(|| panic!("bilinear {dtype:?}: missing wire"))
            .unwrap_or_else(|e| panic!("bilinear {dtype:?}: {e}"))
            .encoder_input
            .into_bytes_as(dtype)
            .unwrap_or_else(|e| panic!("bilinear bytes {dtype:?}: {e}"));
        let bi_want = bilinear_proc
            .preprocess(&[&medium])
            .unwrap_or_else(|e| panic!("bilinear fresh {dtype:?}: {e}"))
            .encoder_input
            .into_bytes_as(dtype)
            .unwrap_or_else(|e| panic!("bilinear fresh bytes {dtype:?}: {e}"));
        assert_eq!(bi_got, bi_want, "bilinear dirty-pool mismatch on {dtype:?}");

        for (label, batch) in [
            ("1x1", vec![&tiny]),
            ("oblong", vec![&oblong]),
            ("identity-768x768", vec![&identity]),
            ("640x480", vec![&medium]),
            ("1024x768", vec![&large]),
            ("mixed-batch", vec![&medium, &large, &identity]),
        ] {
            seed_dirty_pool();
            let got = processor
                .preprocess_wire(&batch, dtype)
                .unwrap_or_else(|| panic!("{label} {dtype:?}: missing wire"))
                .unwrap_or_else(|e| panic!("{label} {dtype:?}: {e}"))
                .encoder_input
                .into_bytes_as(dtype)
                .unwrap_or_else(|e| panic!("{label} {dtype:?} bytes: {e}"));
            let want = processor
                .preprocess(&batch)
                .unwrap_or_else(|e| panic!("{label} fresh {dtype:?}: {e}"))
                .encoder_input
                .into_bytes_as(dtype)
                .unwrap_or_else(|e| panic!("{label} fresh bytes {dtype:?}: {e}"));
            assert_eq!(got, want, "dirty-pool mismatch on {label} {dtype:?}");
        }
    }

    // Confirm identity and bilinear roads pool zero resized frame/band buffers (wire only), and
    // identity avoids copying the source RGB buffer (one large allocation: the wire buffer alone).
    for (label, proc_ref, img, expected_large) in [
        ("identity-768x768", &processor, &identity, 1usize),
        ("bilinear-640x480", &bilinear_proc, &medium, 2usize),
    ] {
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        let (out, delta) = counted(|| {
            proc_ref
                .preprocess_wire(&[img], EncoderDtype::BFloat16)
                .unwrap_or_else(|| panic!("{label}: missing wire"))
                .unwrap_or_else(|e| panic!("{label}: {e}"))
        });
        let bytes = out
            .encoder_input
            .into_bytes_as(EncoderDtype::BFloat16)
            .unwrap_or_else(|e| panic!("{label} bytes: {e}"));
        let wire_cap = buffer_pool::allocation_capacity(bytes.len());
        buffer_pool::recycle(bytes);
        let freed = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        assert_eq!(
            freed, wire_cap,
            "{label}: must pool wire only (no frame/band): freed={freed} wire_cap={wire_cap}"
        );
        assert_eq!(
            delta.large, expected_large,
            "{label}: unexpected large allocations: got={delta:?} expected_large={expected_large}"
        );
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

    #[cfg(target_arch = "x86_64")]
    {
        assert_eq!(
            warm_delta.large, 0,
            "warm Gemma 4 wire request must reuse pooled wire, frame, and band: {warm_delta:?}"
        );
        // Warm request allocates `positions` plus per-band vertical tap/sum scratch (higher on
        // portable `pil_v_band` than AVX2/AVX-512), well below any pooled band or frame buffer.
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
        let frame_cap = buffer_pool::allocation_capacity(912 * 672 * 3);
        assert!(
            freed_after_one >= wire_cap + frame_cap
                && freed_after_one <= wire_cap + frame_cap + (1 << 20),
            "pool retention after one request out of expected single-frame+band bounds: freed={freed_after_one} wire_cap={wire_cap} frame_cap={frame_cap}"
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        assert_eq!(
            freed_after_one, wire_cap,
            "off x86_64 only the reused wire may be pooled: {warm_delta:?}"
        );
    }

    // 3. Invalid shapes and zero sides refuse BEFORE taking anything from the pool, while
    // arithmetic over-cap wire lengths precede shape errors (matching `main`).
    let zero_w = DynamicImage::ImageRgb8(RgbImage::new(0, 16));
    let zero_h = DynamicImage::ImageRgb8(RgbImage::new(16, 0));
    let no_resize_cfg = PreProcessorConfig::from_json(
        r#"{"patch_size":16,"pooling_kernel_size":3,"max_soft_tokens":280,"do_resize":false,"do_rescale":true,"do_normalize":false}"#,
    )
    .expect("no-resize cfg");
    let no_resize_proc =
        Gemma4Processor::from_config_for(&no_resize_cfg, Modality::Image).expect("proc");
    let unaligned = make_rgb(50, 50, 9);

    for (label, proc_ref, batch, expected_substr) in [
        ("zero width", &processor, vec![&zero_w], "empty 0x16"),
        ("zero height", &processor, vec![&zero_h], "empty 16x0"),
        (
            "good then zero width",
            &processor,
            vec![&large, &zero_w],
            "empty 0x16",
        ),
        (
            "unaligned no-resize",
            &no_resize_proc,
            vec![&unaligned],
            "not a multiple of",
        ),
    ] {
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        let (res, delta) = counted(|| {
            proc_ref
                .preprocess_wire(&batch, EncoderDtype::BFloat16)
                .unwrap_or_else(|| panic!("{label}: missing bf16 wire"))
        });
        assert!(
            matches!(res, Err(TransformError::ShapeError(ref msg)) if msg.contains(expected_substr)),
            "{label}: expected ShapeError containing {expected_substr:?}, got {res:?}"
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

    // Double-fault: over-cap wire length (> isize::MAX) + zero-sided image returns ReserveRefused
    // before ShapeError with zero pool takes.
    #[cfg(target_pointer_width = "64")]
    const OVERFLOW_PATCH: usize = 1 << 27;
    #[cfg(not(target_pointer_width = "64"))]
    const OVERFLOW_PATCH: usize = 1 << 11;
    let huge_cfg = PreProcessorConfig::from_json(&format!(
        r#"{{"patch_size":{OVERFLOW_PATCH},"pooling_kernel_size":1,"max_soft_tokens":70,"do_resize":true,"do_rescale":true,"do_normalize":false}}"#
    ))
    .expect("huge cfg");
    let huge_proc = Gemma4Processor::from_config_for(&huge_cfg, Modality::Image).expect("huge");
    let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
    let (over_res, over_delta) = counted(|| {
        huge_proc
            .preprocess_wire(&[&zero_w], EncoderDtype::Float32)
            .expect("huge f32 wire")
    });
    assert!(
        matches!(over_res, Err(TransformError::ReserveRefused(ref msg)) if msg.contains("overflow") || msg.contains("reserve")),
        "over-cap + zero-sided must return ReserveRefused first, got {over_res:?}"
    );
    assert_eq!(over_delta.large, 0, "over-cap must take no pooled buffer");
    assert_eq!(
        buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet(),
        0
    );

    let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
    let _refuse = common::counting_alloc::refuse(wire_cap);
    let refused = processor
        .preprocess_wire(&[&large], EncoderDtype::BFloat16)
        .expect("bf16");
    drop(_refuse);
    assert!(
        matches!(refused, Err(TransformError::ReserveRefused(ref msg)) if msg.contains("reserve")),
        "refused wire must return ReserveRefused naming reserve, got {refused:?}"
    );
    assert_eq!(
        buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet(),
        0,
        "refused wire must leave pool empty"
    );

    // Fallible preflight_layouts reservation: single_row_proc keeps wire below isize::MAX on
    // 32-bit targets, and zero_w first turns any missed refusal into ShapeError before wire take.
    let layout_batch_len = LARGE / (4 * size_of::<usize>());
    let mut layout_batch = vec![&large; layout_batch_len];
    layout_batch[0] = &zero_w;
    let layout_bytes = layout_batch_len * 4 * size_of::<usize>();
    let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
    let (refused_layouts, layout_delta) = counted(|| {
        let _refuse_layouts = common::counting_alloc::refuse(layout_bytes);
        single_row_proc
            .preprocess_wire(&layout_batch, EncoderDtype::BFloat16)
            .expect("bf16")
    });
    assert!(
        matches!(refused_layouts, Err(TransformError::ReserveRefused(_))),
        "refused preflight_layouts must return ReserveRefused, got {refused_layouts:?}"
    );
    assert_eq!(
        layout_delta.large, 1,
        "refused preflight_layouts must attempt exactly one LARGE allocation: {layout_delta:?}"
    );
    assert_eq!(
        buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet(),
        0,
        "refused preflight_layouts must leave pool empty"
    );

    // 4. Video stays on the fresh/scratch road: dropping `video_out` leaves 0 B in both
    // `buffer_pool` and `F32_SHELF`.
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
    assert_eq!(
        video_freed, 0,
        "video must leave 0 bytes in buffer_pool and F32_SHELF: freed={video_freed}"
    );
}
