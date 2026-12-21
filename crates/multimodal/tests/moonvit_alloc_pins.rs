//! A separate executable so it can declare the counting allocator and own the parallelism mode; the
//! buffer pool is trimmed twice before each counted call so no idle buffer serves the take. Run:
//! `cargo test -p llm-multimodal --test moonvit_alloc_pins -- --nocapture`.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::print_stdout)]

mod common;

use common::counting_alloc::{Counting, OWN};
use image::{DynamicImage, RgbImage};
use llm_multimodal::{
    buffer_pool, configure_parallelism,
    encoder_inputs::EncoderDtype,
    vision::{processors::KimiK25Processor, VisionPreProcessor},
    Parallelism,
};

#[global_allocator]
static GLOBAL: Counting = Counting;

fn counted<T>(work: impl FnOnce() -> T) -> (T, [usize; 2]) {
    let [calls, _, large] = OWN.get();
    let value = work();
    let [calls_after, _, large_after] = OWN.get();
    (value, [calls_after - calls, large_after - large])
}

fn patch_formula() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[test]
fn a_kimi_wire_allocates_its_buffer_and_its_bookkeeping_alone() {
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pin counts the calling thread alone: this test must own the process's mode"
    );
    let (width, height) = (1024u32, 768u32);
    let pixels = (0..width * height * 3)
        .map(|index| (index.wrapping_mul(2_654_435_761) >> 24) as u8)
        .collect();
    let image = DynamicImage::ImageRgb8(RgbImage::from_raw(width, height, pixels).unwrap());
    let processor = KimiK25Processor::default();
    let count = |dtype: EncoderDtype| {
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        let (inputs, count) = counted(|| {
            processor
                .preprocess_wire(&[&image], dtype)
                .expect("a float wire")
                .expect("preprocess")
        });
        assert_eq!(
            inputs.encoder_input.shape(),
            &[74 * 56, 3, 14, 14],
            "{dtype}"
        );
        println!("{dtype}: [calls, large buffers] {count:?}");
        count
    };
    let [reference, large] = count(EncoderDtype::Float32);
    assert_eq!(large, 1, "float32: the wire is the one large buffer");
    let formula = usize::from(patch_formula());
    for (dtype, extra) in [
        (EncoderDtype::BFloat16, formula),
        (EncoderDtype::Float16, 0),
    ] {
        assert_eq!(
            count(dtype),
            [reference + extra, 1],
            "{dtype}: float32's calls and its one large buffer, and the formula's tables"
        );
    }
}
