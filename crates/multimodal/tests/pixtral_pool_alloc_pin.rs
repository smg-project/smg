//! Process-wide peak memory pin for Pixtral's one-pass wire under an 8-thread
//! `Parallelism::Pool`. Lives in its own integration test binary so it owns the
//! process-wide parallelism mode without racing `alloc_pins` (`Inline`) or
//! `parallelism_pool` (`Pool(3)`).
//!
//! Measures a batch the one-pass road serves while `images[0]` resizes on the
//! pool (`[3840x2160 RGB8, 1024x576 RGB8]`, both targeting `576x1024`),
//! asserting the whole-process large-buffer peak stays at or below the two-pass
//! road's on both `bfloat16` and `float32`. Also confirms that batches with a
//! resizing or converting trailing image (`2x 3840x2160` RGB8, `2x 150x1000`
//! grayscale) decline to two-pass (`None`).
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::print_stdout)]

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

#[cfg(target_os = "linux")]
fn pool_threads() -> std::io::Result<usize> {
    use llm_multimodal::vision::execution::POOL_THREAD_NAME_PREFIX;
    std::fs::read_dir("/proc/self/task")?.try_fold(0, |count, task| {
        let name = std::fs::read_to_string(task?.path().join("comm"))?;
        Ok(count + usize::from(name.trim().starts_with(POOL_THREAD_NAME_PREFIX)))
    })
}

#[test]
fn pixtral_one_pass_batch_under_eight_thread_pool_stays_within_two_pass_peak() {
    let eight = NonZeroUsize::new(8).expect("8");
    assert_eq!(
        configure_parallelism(Parallelism::Pool(eight)),
        Ok(()),
        "this binary must own the process-wide 8-thread pool mode"
    );

    let processor = PixtralProcessor::new();
    // Run a resizing image first so pooled resize tasks execute and build the
    // lazy 8-thread pool before any measured window begins.
    let warm = DynamicImage::ImageRgb8(RgbImage::new(2048, 1536));
    drop(processor.preprocess(&[&warm]).expect("warm pool"));
    // The pool does not wait for its workers to start, and each worker names
    // itself as it starts: give late starters a bounded moment, then require
    // exactly eight.
    #[cfg(target_os = "linux")]
    {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let mut workers = pool_threads().expect("read Linux pool threads");
        while workers != 8 && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(1));
            workers = pool_threads().expect("read Linux pool threads");
        }
        assert_eq!(
            workers, 8,
            "resizing warm-up must build the 8-thread pool before measuring"
        );
    }

    // Confirm the default processor's target shape for 3840x2160 so the
    // trailing RGB8 image matches it exactly and passes through.
    let rgb4k = DynamicImage::ImageRgb8(RgbImage::new(3840, 2160));
    let single = processor.preprocess(&[&rgb4k]).expect("single 4k resize");
    let target_shape = single.encoder_input.shape();
    assert_eq!(target_shape, [1, 3, 576, 1024], "3840x2160 target shape");
    let (target_h, target_w) = (target_shape[2] as u32, target_shape[3] as u32);
    drop(single);

    let pass_tail = DynamicImage::ImageRgb8(RgbImage::new(target_w, target_h));
    let one_pass_batch = [&rgb4k, &pass_tail];

    let measure_process_peak = |f: &dyn Fn() -> Vec<u8>| -> usize {
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        let baseline = reset_process_peak();
        let wire = f();
        let peak = process_peak_bytes().saturating_sub(baseline);
        drop(wire);
        peak
    };

    for dtype in [EncoderDtype::BFloat16, EncoderDtype::Float32] {
        let two_pass_peak = measure_process_peak(&|| {
            processor
                .preprocess(&one_pass_batch)
                .expect("two-pass succeeds")
                .encoder_input
                .write_as(dtype)
        });
        let one_pass_peak = measure_process_peak(&|| {
            let out = processor
                .preprocess_wire(&one_pass_batch, dtype)
                .expect("passthrough RGB8 tail must be served one-pass")
                .expect("one-pass wire succeeds");
            assert_eq!(out.encoder_input.shape(), [2, 3, 576, 1024]);
            out.encoder_input.into_bytes_as(dtype).expect("wire bytes")
        });
        println!(
            "pool8 [3840x2160, 1024x576] {dtype}: one_pass={one_pass_peak} two_pass={two_pass_peak}"
        );
        assert!(
            one_pass_peak <= two_pass_peak,
            "[3840x2160, 1024x576] ({dtype}) under Pool(8): one-pass peak {one_pass_peak} > two-pass peak {two_pass_peak}"
        );
    }

    // Batches with a resizing or converting trailing image decline to the
    // two-pass road by `batch_tail_allocates` (routing check only; their peak
    // is the two-pass road's by construction).
    let gray150 = DynamicImage::ImageLuma8(GrayImage::new(150, 1000));
    for (label, batch) in [
        ("2x 3840x2160 rgb", [&rgb4k, &rgb4k]),
        ("2x 150x1000 gray", [&gray150, &gray150]),
    ] {
        for dtype in [EncoderDtype::BFloat16, EncoderDtype::Float32] {
            assert!(
                processor.preprocess_wire(&batch, dtype).is_none(),
                "{label} ({dtype}): resizing/converting tail must decline to two-pass"
            );
        }
    }
}
