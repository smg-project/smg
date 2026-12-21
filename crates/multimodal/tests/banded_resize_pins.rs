#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use std::sync::{Mutex, PoisonError};

use common::counting_alloc::{Counting, OWN};
use image::{DynamicImage, RgbImage};
use llm_multimodal::{
    buffer_pool, configure_parallelism,
    encoder_inputs::EncoderDtype,
    vision::{
        processors::{Llama4VisionProcessor, Qwen2VLProcessor},
        VisionPreProcessor,
    },
    Parallelism,
};

#[global_allocator]
static GLOBAL: Counting = Counting;

static POOL_GUARD: Mutex<()> = Mutex::new(());

#[derive(Debug)]
struct Count {
    bytes: usize,
    large: usize,
}

fn counted<T>(run: impl FnOnce() -> T) -> (T, Count) {
    let before = OWN.get();
    let out = run();
    let after = OWN.get();
    (
        out,
        Count {
            bytes: after[1] - before[1],
            large: after[2] - before[2],
        },
    )
}

fn drain_pool() -> usize {
    let first = buffer_pool::trim_if_quiet();
    let second = buffer_pool::trim_if_quiet();
    first + second
}

fn gradient_rgb(w: u32, h: u32, seed: usize) -> DynamicImage {
    let mut raw = vec![0u8; (w as usize) * (h as usize) * 3];
    for (i, byte) in raw.iter_mut().enumerate() {
        *byte = ((i.wrapping_mul(31) + seed.wrapping_mul(17)) % 251) as u8;
    }
    DynamicImage::ImageRgb8(RgbImage::from_raw(w, h, raw).expect("rgb"))
}

#[test]
fn qwen_sub_floor_band_reuses_kept_pool_class_without_per_request_allocation() {
    let _guard = POOL_GUARD.lock().unwrap_or_else(PoisonError::into_inner);
    assert_eq!(configure_parallelism(Parallelism::Inline), Ok(()));
    let processor = Qwen2VLProcessor::new();
    let image = gradient_rgb(256, 256, 3);

    let run_once = || {
        let out = processor
            .preprocess_wire(&[&image], EncoderDtype::BFloat16)
            .expect("one-pass")
            .expect("qwen wire");
        let bytes = out
            .encoder_input
            .into_bytes_as(EncoderDtype::BFloat16)
            .expect("bf16");
        let len = bytes.len();
        buffer_pool::recycle(bytes);
        len
    };

    let _ = drain_pool();
    let expected_len = run_once();
    let held_after_1 = drain_pool();
    let expected_held = if cfg!(target_arch = "x86_64") {
        buffer_pool::allocation_capacity(expected_len) + 2 * buffer_pool::SMALLEST
    } else {
        buffer_pool::allocation_capacity(expected_len)
    };
    assert_eq!(
        held_after_1, expected_held,
        "qwen 256x256 pool retention after 1 request must match wire + resized + band classes"
    );

    // Re-warm once so both the 256 KiB band and output buffers are idle in the pool.
    assert_eq!(run_once(), expected_len);
    let (warm_len, count) = counted(run_once);
    assert_eq!(warm_len, expected_len);
    if cfg!(target_arch = "x86_64") {
        assert_eq!(
            count.large, 0,
            "warm 256x256 banded resize must allocate no large band buffer: {count:?}"
        );
        assert!(
            count.bytes < 64 * 1024,
            "warm 256x256 banded resize allocated {} B (expected no 193 KiB band allocation): {count:?}",
            count.bytes
        );
    } else {
        assert_eq!(
            count.large, 0,
            "non-x86 256x256 torch_resample allocates no >=256 KiB buffer: {count:?}"
        );
        assert!(
            count.bytes < 512 * 1024,
            "non-x86 256x256 torch_resample allocated {} B: {count:?}",
            count.bytes
        );
    }

    for _ in 0..200 {
        assert_eq!(run_once(), expected_len);
    }
    let held_after_200 = drain_pool();
    assert_eq!(
        held_after_200, held_after_1,
        "pool retention after 200 requests must equal retention after 1 request"
    );
    assert_eq!(drain_pool(), 0, "pool must be empty after two quiet ticks");
}

#[test]
fn llama4_pooled_band_stays_level_across_200_requests_with_zero_large_allocs() {
    let _guard = POOL_GUARD.lock().unwrap_or_else(PoisonError::into_inner);
    assert_eq!(configure_parallelism(Parallelism::Inline), Ok(()));
    let processor = Llama4VisionProcessor::default();
    let image = gradient_rgb(640, 480, 9);

    let run_once = || {
        let out = processor
            .preprocess_wire(&[&image], EncoderDtype::BFloat16)
            .expect("one-pass")
            .expect("llama4 wire");
        let bytes = out
            .encoder_input
            .into_bytes_as(EncoderDtype::BFloat16)
            .expect("bf16");
        let len = bytes.len();
        buffer_pool::recycle(bytes);
        len
    };

    let _ = drain_pool();
    let expected_len = run_once();
    let held_after_1 = drain_pool();
    let wire_cap = buffer_pool::allocation_capacity(expected_len);
    let tile_cap = buffer_pool::allocation_capacity(336 * 336 * 3);
    if cfg!(target_arch = "x86_64") {
        let expected_held = wire_cap + 2 * tile_cap;
        assert_eq!(
            held_after_1, expected_held,
            "llama4 640x480 pool retention after 1 request must match wire + global/tile + band classes"
        );
    } else {
        assert_eq!(
            held_after_1,
            wire_cap + tile_cap,
            "non-x86 llama4 640x480 pool retention after 1 request must match wire + tile class"
        );
    }

    assert_eq!(run_once(), expected_len);
    let (warm_len, count) = counted(run_once);
    assert_eq!(warm_len, expected_len);
    if cfg!(target_arch = "x86_64") {
        assert_eq!(
            count.large, 0,
            "warm llama4 640x480 banded resize must allocate no large buffer: {count:?}"
        );
        assert!(
            count.bytes < 64 * 1024,
            "warm llama4 640x480 banded resize allocated {} B: {count:?}",
            count.bytes
        );
    } else {
        assert!(
            count.large <= 2 && count.bytes < 1024 * 1024,
            "non-x86 llama4 640x480 torch_resample stays within two exact-length resize buffers: {count:?}"
        );
    }

    for _ in 0..200 {
        assert_eq!(run_once(), expected_len);
    }
    let held_after_200 = drain_pool();
    assert_eq!(
        held_after_200, held_after_1,
        "llama4 pool retention after 200 requests must match 1 request"
    );
    assert_eq!(drain_pool(), 0, "pool must be empty after two quiet ticks");
}
