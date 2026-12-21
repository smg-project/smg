//! A separate executable so it can declare the counting allocator and own the parallelism mode; the
//! buffer pool is trimmed twice before the warm-up so no stale buffer serves the take. Run:
//! `cargo test -p llm-multimodal --test phi3_alloc_pins -- --nocapture`.
#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use common::counting_alloc::{Counting, OWN};
use image::{DynamicImage, RgbImage};
use llm_multimodal::{
    buffer_pool, configure_parallelism,
    encoder_inputs::{EncoderDtype, EncoderInput, PreprocessedEncoderInputs},
    vision::{processors::Phi3VisionProcessor, PreProcessorConfig, VisionPreProcessor},
    Parallelism,
};

#[global_allocator]
static GLOBAL: Counting = Counting;

#[derive(Debug)]
struct Count {
    calls: usize,
    bytes: usize,
    large: usize,
}

fn counted<T>(work: impl FnOnce() -> T) -> (T, Count) {
    let [calls, bytes, large] = OWN.get();
    let value = work();
    let [calls_after, bytes_after, large_after] = OWN.get();
    (
        value,
        Count {
            calls: calls_after - calls,
            bytes: bytes_after - bytes,
            large: large_after - large,
        },
    )
}

fn returned(inputs: PreprocessedEncoderInputs) {
    match inputs.encoder_input {
        EncoderInput::Wire { bytes, .. } => buffer_pool::recycle(bytes),
        EncoderInput::SharedWire { bytes, .. } => bytes.recycle(),
        EncoderInput::U8 { patches, .. } => {
            buffer_pool::recycle(patches.into_raw_vec_and_offset().0);
        }
        EncoderInput::F32(_) => {}
    }
}

#[test]
fn phi3_v_portrait_transpose_reuses_pooled_buffers_without_block_alloc() {
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pin counts the calling thread alone: this test must own the process's mode"
    );
    let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
    let processor = Phi3VisionProcessor::from_preprocessor_config(&PreProcessorConfig::default());
    let synth = |w: u32, h: u32| {
        DynamicImage::ImageRgb8(RgbImage::from_fn(w, h, |x, y| {
            image::Rgb([
                ((x * 13 + y * 7) % 251) as u8,
                ((x * 5 + y * 19) % 251) as u8,
                ((x * 29 + y * 3) % 251) as u8,
            ])
        }))
    };

    let portrait = synth(1008, 1344);
    let landscape = synth(1344, 1008);
    let warm_p = processor
        .preprocess_wire(&[&portrait], EncoderDtype::BFloat16)
        .expect("phi3_v supports wire")
        .expect("warm portrait");
    let expected = warm_p.encoder_input.write_as(EncoderDtype::BFloat16);
    returned(warm_p);
    let warm_l = processor
        .preprocess_wire(&[&landscape], EncoderDtype::BFloat16)
        .expect("phi3_v supports wire")
        .expect("warm landscape");
    returned(warm_l);

    let (out_l, landscape_count) = counted(|| {
        processor
            .preprocess_wire(&[&landscape], EncoderDtype::BFloat16)
            .expect("phi3_v supports wire")
            .expect("landscape")
    });
    returned(out_l);

    let (out_p, portrait_count) = counted(|| {
        processor
            .preprocess_wire(&[&portrait], EncoderDtype::BFloat16)
            .expect("phi3_v supports wire")
            .expect("portrait")
    });
    assert_eq!(
        portrait_count.large, 0,
        "warm portrait phi3_v must reuse pooled transpose buffers: {portrait_count:?}"
    );
    assert_eq!(
        (portrait_count.calls, portrait_count.bytes),
        (landscape_count.calls, landscape_count.bytes),
        "warm portrait phi3_v must match warm landscape allocations (no transpose block): portrait={portrait_count:?} landscape={landscape_count:?}"
    );
    assert_eq!(
        out_p.encoder_input.write_as(EncoderDtype::BFloat16),
        expected
    );
    returned(out_p);

    let drained = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
    assert!(
        drained >= 2 * (4 << 20) + (16 << 20),
        "two quiet ticks must drain the recycled portrait and wire buffers: drained={drained}"
    );
    assert_eq!(buffer_pool::trim_if_quiet(), 0);

    let non_id = synth(1200, 1800);
    let warm_ni = processor
        .preprocess_wire(&[&non_id], EncoderDtype::BFloat16)
        .expect("phi3_v supports wire")
        .expect("warm non-identity portrait");
    returned(warm_ni);
    let (out_ni, non_id_count) = counted(|| {
        processor
            .preprocess_wire(&[&non_id], EncoderDtype::BFloat16)
            .expect("phi3_v supports wire")
            .expect("non-identity portrait")
    });
    assert_eq!(
        non_id_count.large, 0,
        "warm non-identity portrait (1200x1800) must take no large allocation: {non_id_count:?}"
    );
    returned(out_ni);
    let drained_ni = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
    assert!(
        drained_ni >= (8 << 20) + 2 * (4 << 20) + (16 << 20),
        "two quiet ticks must drain the 8 MiB first transpose, the 4 MiB padded/turned buffers and the wire: drained={drained_ni}"
    );
    assert_eq!(buffer_pool::trim_if_quiet(), 0);
}
