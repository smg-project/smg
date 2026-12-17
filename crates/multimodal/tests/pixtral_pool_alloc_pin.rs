//! Process-wide peak memory pin for Pixtral multi-image batches under an
//! 8-thread `Parallelism::Pool`. Lives in its own integration test binary so it
//! owns the process-wide parallelism mode without racing `alloc_pins` (`Inline`)
//! or `parallelism_pool` (`Pool(3)`).
#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use std::num::NonZeroUsize;

use common::counting_alloc::{process_peak_bytes, reset_process_peak, Counting};
use image::{DynamicImage, GrayImage, RgbImage};
use llm_multimodal::{
    buffer_pool, configure_parallelism, encoder_inputs::EncoderDtype,
    vision::processors::PixtralProcessor, Parallelism, VisionPreProcessor,
};

#[global_allocator]
static GLOBAL: Counting = Counting;

#[test]
fn pixtral_batch_under_eight_thread_pool_stays_within_two_pass_peak() {
    let eight = NonZeroUsize::new(8).expect("8");
    assert_eq!(
        configure_parallelism(Parallelism::Pool(eight)),
        Ok(()),
        "this binary must own the process-wide 8-thread pool mode"
    );

    let processor = PixtralProcessor::new();
    // Warm up the lazy pool before taking peak snapshots.
    let tiny = DynamicImage::ImageRgb8(RgbImage::new(16, 16));
    drop(processor.preprocess(&[&tiny]).expect("warm pool"));

    let rgb4k = DynamicImage::ImageRgb8(RgbImage::new(3840, 2160));
    let gray150 = DynamicImage::ImageLuma8(GrayImage::new(150, 1000));
    let pass_rgb = DynamicImage::ImageRgb8(RgbImage::new(512, 512));

    let measure_process_peak = |f: &dyn Fn() -> Vec<u8>| -> usize {
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        let baseline = reset_process_peak();
        let wire = f();
        let peak = process_peak_bytes().saturating_sub(baseline);
        drop(wire);
        peak
    };

    for (label, batch) in [
        ("2x 3840x2160 rgb", [&rgb4k, &rgb4k]),
        ("2x 150x1000 gray", [&gray150, &gray150]),
    ] {
        for dtype in [EncoderDtype::BFloat16, EncoderDtype::Float32] {
            assert!(
                processor.preprocess_wire(&batch, dtype).is_none(),
                "{label} ({dtype}): resizing/converting tail must decline to two-pass"
            );
            let two_pass_peak = measure_process_peak(&|| {
                processor
                    .preprocess(&batch)
                    .expect("two-pass succeeds")
                    .encoder_input
                    .write_as(dtype)
            });
            let actual_peak =
                measure_process_peak(&|| match processor.preprocess_wire(&batch, dtype) {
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
                "{label} ({dtype}) under Pool(8): peak {actual_peak} > two-pass {two_pass_peak}"
            );
        }
    }

    // A batch whose trailing image is already RGB8 at the target size stays on
    // the one-pass road under Pool(8).
    for dtype in [EncoderDtype::BFloat16, EncoderDtype::Float32] {
        assert!(
            processor
                .preprocess_wire(&[&pass_rgb, &pass_rgb], dtype)
                .expect("passthrough RGB8 batch stays one-pass")
                .is_ok(),
            "2x 512x512 rgb ({dtype}) stays one-pass under Pool(8)"
        );
    }
}
