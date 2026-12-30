//! Dedicated allocation & peak-live-byte pin executable for Muse Spark image-batch run scratch.
//! Run: `cargo test -p llm-multimodal --test muse_spark_alloc_pins -- --test-threads=1`.
#![allow(clippy::expect_used)]

mod common;

use std::sync::Mutex;

use common::counting_alloc::{counted, Counting, HELD_BYTES};
use image::{DynamicImage, GrayImage, Luma, RgbImage, Rgba, RgbaImage};
use llm_multimodal::{
    buffer_pool, configure_parallelism,
    encoder_inputs::EncoderDtype,
    vision::{processors::MuseSparkVisionProcessor, VisionPreProcessor},
    Parallelism,
};

#[global_allocator]
static GLOBAL: Counting = Counting;

static SERIAL: Mutex<()> = Mutex::new(());

#[test]
fn muse_spark_image_batch_adjacent_runs_reuse_and_drop_resize_scratch() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "the pins count the calling thread alone: this test must own the process's mode"
    );
    let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();

    let make = |w: u32, h: u32, seed: u8| {
        let raw: Vec<u8> = (0..w as usize * h as usize * 3)
            .map(|i| ((i * 17 + seed as usize * 31) % 251) as u8)
            .collect();
        DynamicImage::ImageRgb8(RgbImage::from_raw(w, h, raw).expect("rgb"))
    };
    let a = make(2000, 1500, 1);
    let a2 = make(2000, 1500, 4);
    let b = make(1990, 1490, 2);
    let b2 = make(1990, 1490, 5);
    let c = make(1980, 1480, 3);
    let d = make(1970, 1470, 7);
    let one_px_w = make(1999, 1500, 6);
    let one_px_h = make(2000, 1499, 8);
    let solo = make(1960, 1460, 9);
    let solo_a = make(1950, 1450, 10);
    let solo_b = make(1940, 1440, 11);
    let solo_c = make(1930, 1430, 12);
    let mid_rgb = make(1200, 900, 13);
    let mid_luma = DynamicImage::ImageLuma8(GrayImage::from_fn(1200, 900, |x, y| {
        Luma([((x * 7 + y * 13) & 0xff) as u8])
    }));
    let mid_luma_b = DynamicImage::ImageLuma8(GrayImage::from_fn(1190, 890, |x, y| {
        Luma([((x * 11 + y * 17) & 0xff) as u8])
    }));
    // Owned-RGB conversion (`Rgba8` -> `Rgb8`) allocates inside `pil_rgb_bytes` right after a run,
    // catching any retained `reuse_buf` or `resize_scratch.mid` if run-end teardown is removed.
    let mid_rgba = DynamicImage::ImageRgba8(RgbaImage::from_fn(1200, 900, |x, y| {
        Rgba([
            (x * 3) as u8,
            (y * 5) as u8,
            ((x + y) * 7) as u8,
            ((x ^ y) & 0xff) as u8,
        ])
    }));
    let mid_rgba_c = DynamicImage::ImageRgba8(RgbaImage::from_fn(1180, 880, |x, y| {
        Rgba([
            (x * 5) as u8,
            (y * 3) as u8,
            ((x + y) * 11) as u8,
            ((x ^ y) & 0xff) as u8,
        ])
    }));
    let proc = MuseSparkVisionProcessor::new();

    let measure = |batch: &[&DynamicImage]| {
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    let [held, _] = HELD_BYTES.get();
                    HELD_BYTES.set([held, held]);
                    let (out, count) =
                        counted(|| proc.preprocess(batch).expect("muse_spark batch"));
                    let [_, peak] = HELD_BYTES.get();
                    let bytes = out
                        .encoder_input
                        .into_bytes_as(EncoderDtype::BFloat16)
                        .expect("bf16");
                    let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
                    let [after_with_bytes, _] = HELD_BYTES.get();
                    let kept = after_with_bytes.saturating_sub(held + bytes.capacity());
                    (bytes, peak.saturating_sub(held), kept, count)
                })
                .join()
                .expect("peak thread")
        })
    };

    let assert_matches_singles = |got: &[u8], expected: &[&[u8]], label: &str| {
        let total: usize = expected.iter().map(|part| part.len()).sum();
        assert_eq!(got.len(), total, "{label}: byte length mismatch");
        let mut offset = 0;
        for (image_idx, part) in expected.iter().enumerate() {
            assert_eq!(
                &got[offset..offset + part.len()],
                *part,
                "{label}: image {image_idx} bytes must match single-image calls"
            );
            offset += part.len();
        }
    };
    let measure_checked = |batch: &[&DynamicImage], expected: &[&[u8]], label: &str| {
        let (bytes, peak, kept, count) = measure(batch);
        assert_matches_singles(&bytes, expected, label);
        drop(bytes);
        (peak, kept, count)
    };

    // First-seen lone images, one-off triples, and 1-px height breaks must take the one-off road
    // (`Found::Not`, then `Found::Again` on the second call) rather than eagerly promoting a
    // `ClipBicubic` kernel into `KEPT_KERNELS` on the first call (which makes call 2 drop ~500 KiB).
    let (_, _, _, solo_1) = measure(&[&solo]);
    let (_, _, _, solo_2) = measure(&[&solo]);
    let (_, _, _, abc_1) = measure(&[&solo_a, &solo_b, &solo_c]);
    let (_, _, _, abc_2) = measure(&[&solo_a, &solo_b, &solo_c]);
    let (ah_bytes, _, _, ah_1) = measure(&[&a, &one_px_h]);
    let (_, _, _, ah_2) = measure(&[&a, &one_px_h]);
    assert!(
        solo_2.bytes >= solo_1.bytes,
        "lone image [solo] must not build/promote a shared run kernel on first call: first={solo_1:?} second={solo_2:?}"
    );
    assert!(
        abc_2.bytes >= abc_1.bytes,
        "one-off [solo_a, solo_b, solo_c] must not build/promote shared run kernels: first={abc_1:?} second={abc_2:?}"
    );
    assert!(
        ah_2.bytes >= ah_1.bytes,
        "1-px height break [2000x1500, 2000x1499] must not start a shared run: first={ah_1:?} second={ah_2:?}"
    );

    let (a_bytes, _, _, _) = measure(&[&a]);
    let (one_px_h_bytes, _, _, _) = measure(&[&one_px_h]);
    assert_matches_singles(
        &ah_bytes,
        &[a_bytes.as_slice(), one_px_h_bytes.as_slice()],
        "[2000x1500, 2000x1499]",
    );
    drop(ah_bytes);

    let (a2_bytes, _, _, _) = measure(&[&a2]);
    let _ = measure_checked(
        &[&a, &a2, &one_px_h],
        &[
            a_bytes.as_slice(),
            a2_bytes.as_slice(),
            one_px_h_bytes.as_slice(),
        ],
        "1-pixel height break [A, A2, one_px_h]",
    );
    drop(one_px_h_bytes);

    let (one_px_w_bytes, _, _, _) = measure(&[&one_px_w]);
    let _ = measure_checked(
        &[&a, &a2, &one_px_w],
        &[
            a_bytes.as_slice(),
            a2_bytes.as_slice(),
            one_px_w_bytes.as_slice(),
        ],
        "1-pixel width break [A, A2, one_px_w]",
    );
    let (_, _, width_break_count) = measure_checked(
        &[&one_px_w, &a, &a2],
        &[
            one_px_w_bytes.as_slice(),
            a_bytes.as_slice(),
            a2_bytes.as_slice(),
        ],
        "1-pixel width break [one_px_w, A, A2]",
    );
    drop(one_px_w_bytes);

    let (b_bytes, _, _, _) = measure(&[&b]);
    let (b2_bytes, _, _, _) = measure(&[&b2]);

    let (_, one_off_peak, _, one_off_count) = measure(&[&a, &b, &c]);
    let (_, four_one_off_peak, _, four_one_off_count) = measure(&[&a, &b, &c, &d]);
    let (_, _, _, aa_count) = measure(&[&a, &a2]);
    let (_, _, _, aabc_count) = measure(&[&a, &a2, &b, &c]);
    let (aaa_peak, aaa_kept, aaa_count) = measure_checked(
        &[&a, &a2, &a],
        &[a_bytes.as_slice(), a2_bytes.as_slice(), a_bytes.as_slice()],
        "[A, A2, A]",
    );
    let (aab_peak, aab_kept, aab_count) = measure_checked(
        &[&a, &a2, &b],
        &[a_bytes.as_slice(), a2_bytes.as_slice(), b_bytes.as_slice()],
        "[A, A2, B]",
    );
    let (baa_peak, baa_kept, baa_count) = measure_checked(
        &[&b, &a, &a2],
        &[b_bytes.as_slice(), a_bytes.as_slice(), a2_bytes.as_slice()],
        "[B, A, A2]",
    );
    let (aba_peak, aba_kept, aba_count) = measure_checked(
        &[&a, &b, &a2],
        &[a_bytes.as_slice(), b_bytes.as_slice(), a2_bytes.as_slice()],
        "[A, B, A2]",
    );
    let (aabb_peak, aabb_kept, aabb_count) = measure_checked(
        &[&a, &a2, &b, &b2],
        &[
            a_bytes.as_slice(),
            a2_bytes.as_slice(),
            b_bytes.as_slice(),
            b2_bytes.as_slice(),
        ],
        "[A, A2, B, B2]",
    );
    drop((a_bytes, a2_bytes, b_bytes, b2_bytes));

    let (_, one_off_rgba_peak, _, _) = measure(&[&a, &c, &mid_rgba]);
    let (_, aab_rgba_peak, aab_rgba_kept, _) = measure(&[&a, &a2, &mid_rgba]);

    let (mid_rgb_bytes, _, _, _) = measure(&[&mid_rgb]);
    let (mid_luma_bytes, _, _, _) = measure(&[&mid_luma]);
    let (mid_rgba_bytes, _, _, _) = measure(&[&mid_rgba]);
    let (_, color_one_off_peak, _, color_one_off_count) =
        measure(&[&mid_rgb, &mid_luma_b, &mid_rgba_c]);
    let (color_run_peak, color_run_kept, color_run_count) = measure_checked(
        &[&mid_rgb, &mid_luma, &mid_rgba],
        &[
            mid_rgb_bytes.as_slice(),
            mid_luma_bytes.as_slice(),
            mid_rgba_bytes.as_slice(),
        ],
        "[Rgb8, Luma8, Rgba8]",
    );
    drop((mid_rgb_bytes, mid_luma_bytes, mid_rgba_bytes));

    #[cfg(target_arch = "x86_64")]
    {
        // `[A, A2, A]` reuses `reuse_buf` and `ClipResizeScratch.mid`; portable x86-64 allocates
        // one `i32` row buffer per band in `pil_v_band`, so the slack tracks the active height pass.
        let third_frame_slack = if (std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
            && std::arch::is_x86_feature_detected!("avx512vbmi"))
            || std::arch::is_x86_feature_detected!("avx2")
        {
            64 * 1024
        } else {
            640 * 1024
        };
        assert_eq!(
            aaa_count.large, aa_count.large,
            "[A, A2, A] must reuse both reuse_buf and ClipResizeScratch.mid: aaa={aaa_count:?} aa={aa_count:?}"
        );
        assert!(
            aaa_count.bytes <= aa_count.bytes + third_frame_slack,
            "[A, A2, A] allocated extra bytes beyond [A, A2]: aaa={aaa_count:?} aa={aa_count:?} slack={third_frame_slack}"
        );
        assert!(
            aab_count.large < one_off_count.large && aab_count.bytes < one_off_count.bytes,
            "[A, A2, B] must reuse shared kernel and scratch: aab={aab_count:?} one_off={one_off_count:?}"
        );
        assert!(
            baa_count.large < one_off_count.large && baa_count.bytes < one_off_count.bytes,
            "[B, A, A2] must start a run on the second image: baa={baa_count:?} one_off={one_off_count:?}"
        );
        assert_eq!(
            width_break_count.large, baa_count.large,
            "a 1-px width change must break the run: width_break={width_break_count:?} baa={baa_count:?}"
        );
        assert_eq!(
            aba_count.large, one_off_count.large,
            "[A, B, A2] must not share across non-adjacent equal sizes: aba={aba_count:?} one_off={one_off_count:?}"
        );
        assert!(
            aabb_count.large < aabc_count.large && aabb_count.bytes < aabc_count.bytes,
            "[A, A2, B, B2] must reuse within both adjacent runs: aabb={aabb_count:?} aabc={aabc_count:?} four={four_one_off_count:?}"
        );
        assert!(
            color_run_count.large < color_one_off_count.large
                && color_run_count.bytes < color_one_off_count.bytes,
            "[Rgb8, Luma8, Rgba8] equal-size run must share across color types: run={color_run_count:?} one_off={color_one_off_count:?}"
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        for (label, count, base) in [
            ("[A, A2, A]", aaa_count, one_off_count),
            ("[A, A2, B]", aab_count, one_off_count),
            ("[B, A, A2]", baa_count, one_off_count),
            ("[one_px_w, A, A2]", width_break_count, one_off_count),
            ("[A, B, A2]", aba_count, one_off_count),
            ("[A, A2, B, B2]", aabb_count, four_one_off_count),
            ("[Rgb8, Luma8, Rgba8]", color_run_count, color_one_off_count),
        ] {
            assert_eq!(
                count.large, base.large,
                "non-x86 {label} must use per-image resize: got={count:?} base={base:?}"
            );
            assert!(
                count.bytes > 0 && base.bytes > 0,
                "non-x86 {label} must allocate image buffers: got={count:?} base={base:?}"
            );
        }
        assert!(aa_count.bytes > 0 && aabc_count.bytes > 0);
    }

    assert!(
        aaa_peak <= one_off_peak + 512 * 1024,
        "[A, A2, A] peak {aaa_peak} exceeded one-off {one_off_peak} by > 512 KiB"
    );
    assert!(
        aab_peak <= one_off_peak + 512 * 1024,
        "[A, A2, B] peak {aab_peak} exceeded one-off {one_off_peak} by > 512 KiB"
    );
    assert!(
        baa_peak <= one_off_peak + 512 * 1024,
        "[B, A, A2] peak {baa_peak} exceeded one-off {one_off_peak} by > 512 KiB"
    );
    assert!(
        aba_peak <= one_off_peak + 512 * 1024,
        "[A, B, A2] peak {aba_peak} exceeded one-off {one_off_peak} by > 512 KiB"
    );
    assert!(
        aabb_peak <= four_one_off_peak + 512 * 1024,
        "[A, A2, B, B2] peak {aabb_peak} exceeded 4-image one-off {four_one_off_peak} by > 512 KiB"
    );
    assert!(
        aab_rgba_peak <= one_off_rgba_peak + 512 * 1024,
        "[A, A2, Rgba8] peak {aab_rgba_peak} exceeded [A, C, Rgba8] {one_off_rgba_peak} by > 512 KiB"
    );
    assert!(
        color_run_peak <= color_one_off_peak + 512 * 1024,
        "[Rgb8, Luma8, Rgba8] peak {color_run_peak} exceeded one-off {color_one_off_peak} by > 512 KiB"
    );
    assert_eq!(
        (
            aaa_kept,
            aab_kept,
            baa_kept,
            aba_kept,
            aabb_kept,
            aab_rgba_kept,
            color_run_kept
        ),
        (0, 0, 0, 0, 0, 0, 0),
        "no scratch or reuse buffer may remain held after any batch"
    );

    // `pil_rgb_bytes` allocates owned RGB buffers for Luma8/Rgba8 inputs before the shared resize.
    let gray = DynamicImage::ImageLuma8(GrayImage::from_fn(96, 72, |x, y| {
        Luma([((x * 7 + y * 13) & 0xff) as u8])
    }));
    let rgba = DynamicImage::ImageRgba8(RgbaImage::from_fn(96, 72, |x, y| {
        Rgba([
            (x * 3) as u8,
            (y * 5) as u8,
            ((x + y) * 7) as u8,
            ((x * y) & 0xff) as u8,
        ])
    }));
    let (g1, _, _, _) = measure(&[&gray]);
    let (r1, _, _, _) = measure(&[&rgba]);
    let (gr_run, _, _, _) = measure(&[&gray, &rgba, &gray]);
    assert_eq!(
        gr_run,
        [g1.as_slice(), r1.as_slice(), g1.as_slice()].concat(),
        "Luma8 + Rgba8 adjacent equal-size run must match single-image calls"
    );
}

#[test]
fn muse_spark_one_pass_bf16_pooled_warm_alloc_pins() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "warm alloc pins count the calling thread alone"
    );
    let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();

    let make = |w: u32, h: u32, seed: u8| {
        let raw: Vec<u8> = (0..w as usize * h as usize * 3)
            .map(|i| ((i * 23 + seed as usize * 41) % 251) as u8)
            .collect();
        DynamicImage::ImageRgb8(RgbImage::from_raw(w, h, raw).expect("rgb"))
    };
    let one_crop = make(315, 300, 1);
    let multi_band = make(1024, 768, 2);
    let pair_a = make(350, 315, 3);
    let pair_b = make(350, 315, 4);
    let proc = MuseSparkVisionProcessor::new();

    // Warm large-alloc (>= 256 KiB) literals on x86-64: 0 for single images (wire/frame/band
    // pooled), 1 for same-size batch-of-2 (only ClipResizeScratch::mid fresh); any clone adds +1.
    let cases: [(&str, Vec<&DynamicImage>, usize); 3] = [
        ("one_crop_315x300", vec![&one_crop], 0),
        ("multi_band_1024x768", vec![&multi_band], 0),
        ("batch2_350x315", vec![&pair_a, &pair_b], 1),
    ];

    for (label, batch, want_large_x86) in cases {
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        // Two warmup calls warm both `KEPT_KERNELS` and `BufferPool`.
        for _ in 0..2 {
            let out = proc
                .preprocess_wire(&batch, EncoderDtype::BFloat16)
                .expect("bf16 supported")
                .expect("warm call");
            buffer_pool::recycle(
                out.encoder_input
                    .into_bytes_as(EncoderDtype::BFloat16)
                    .expect("bf16 bytes"),
            );
        }
        let (bytes, count) = std::thread::scope(|s| {
            s.spawn(|| {
                counted(|| {
                    let out = proc
                        .preprocess_wire(&batch, EncoderDtype::BFloat16)
                        .expect("bf16 supported")
                        .expect("measured call");
                    out.encoder_input
                        .into_bytes_as(EncoderDtype::BFloat16)
                        .expect("bf16 bytes")
                })
            })
            .join()
            .expect("pin thread")
        });
        buffer_pool::recycle(bytes);
        #[cfg(target_arch = "x86_64")]
        assert_eq!(
            count.large, want_large_x86,
            "{label}: warm pooled bf16 road large allocs must match literal pin: {count:?}"
        );
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = want_large_x86;
            assert!(
                count.large >= 1,
                "{label}: non-x86 unpooled road must allocate resized frame(s): {count:?}"
            );
        }
    }

    // Refused pooled frame / reuse_buf reservation returns ReserveRefused and leaks no wire buffer.
    #[cfg(target_arch = "x86_64")]
    {
        use llm_multimodal::vision::TransformError;

        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        let frame_cap = buffer_pool::allocation_capacity(336 * 308 * 3);
        assert_eq!(frame_cap, 512 << 10);
        let refuse_frame = common::counting_alloc::refuse(frame_cap);
        let err_single = proc
            .preprocess_wire(&[&one_crop], EncoderDtype::BFloat16)
            .expect("bf16 supported")
            .expect_err("refused pooled frame must fail");
        let err_pair = proc
            .preprocess_wire(&[&pair_a, &pair_b], EncoderDtype::BFloat16)
            .expect("bf16 supported")
            .expect_err("refused pooled reuse_buf must fail");
        drop(refuse_frame);
        assert!(
            matches!(err_single, TransformError::ReserveRefused(_)),
            "single frame refusal must be ReserveRefused, got {err_single:?}"
        );
        assert!(
            matches!(err_pair, TransformError::ReserveRefused(_)),
            "pair reuse_buf refusal must be ReserveRefused, got {err_pair:?}"
        );
        assert!(
            buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet() >= 6 << 20,
            "refused frame and reuse_buf paths must return both wire buffers (2 MiB + 4 MiB)"
        );
        assert_eq!(buffer_pool::trim_if_quiet(), 0, "pool drains after OOM");

        // Self-calibrated resize budget on 315x300->336x308: measure the unpooled peak on the
        // running arm, add 64 KiB (< 201.5 KiB frame rounding excess), and assert pooled refuses
        // while unpooled fits.
        let wire_cap = buffer_pool::allocation_capacity(1_241_856);
        let u8_cap = buffer_pool::allocation_capacity(1_241_856 / 2);
        assert_eq!((wire_cap, u8_cap), (2 << 20, 1 << 20));
        let warm_wire = proc
            .preprocess_wire(&[&one_crop], EncoderDtype::BFloat16)
            .expect("bf16")
            .expect("warm wire");
        let warm_u8 = proc.preprocess(&[&one_crop]).expect("warm u8");
        drop(warm_u8);
        let warm_wire_bytes = warm_wire
            .encoder_input
            .into_bytes_as(EncoderDtype::BFloat16)
            .expect("bf16");
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        buffer_pool::recycle(Vec::with_capacity(u8_cap));
        let single_unpooled_peak = std::thread::scope(|s| {
            s.spawn(|| {
                let (out, peak) = common::counting_alloc::peak_large(|| {
                    proc.preprocess(&[&one_crop]).expect("u8")
                });
                drop(out);
                peak
            })
            .join()
            .expect("single peak thread")
        });
        let single_budget = single_unpooled_peak + (64 << 10);
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        buffer_pool::recycle(warm_wire_bytes);
        buffer_pool::recycle(Vec::with_capacity(u8_cap));
        let (pooled_res, held_after, unpooled_ok) = std::thread::scope(|s| {
            s.spawn(|| {
                let [base_held, _] = HELD_BYTES.get();
                let _budget = common::counting_alloc::budget_large(base_held + single_budget);
                let pooled_res = proc
                    .preprocess_wire(&[&one_crop], EncoderDtype::BFloat16)
                    .expect("bf16");
                drop(_budget);
                let held_after = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
                buffer_pool::recycle(Vec::with_capacity(u8_cap));
                let [base_held2, _] = HELD_BYTES.get();
                let _budget2 = common::counting_alloc::budget_large(base_held2 + single_budget);
                let unpooled_ok = proc.preprocess(&[&one_crop]).is_ok();
                (pooled_res, held_after, unpooled_ok)
            })
            .join()
            .expect("budget thread")
        });
        let pooled_err = pooled_res.expect_err("calibrated budget must refuse pooled band retry");
        assert!(
            matches!(pooled_err, TransformError::ReserveRefused(_)),
            "pooled band retry refusal must be ReserveRefused, got {pooled_err:?}"
        );
        assert_eq!(
            held_after,
            wire_cap + frame_cap + u8_cap,
            "pooled refusal must return wire + frame with no leak"
        );
        assert!(
            unpooled_ok,
            "unpooled 315x300 must succeed within calibrated budget ({single_budget} B)"
        );
        assert_eq!(buffer_pool::trim_if_quiet(), 0, "pool drains after budget");

        // Self-calibrated resize budget on same-size batch &[&one_crop, &one_crop].
        let batch_wire_cap = buffer_pool::allocation_capacity(2 * 1_241_856);
        let batch_u8_cap = buffer_pool::allocation_capacity(1_241_856);
        assert_eq!((batch_wire_cap, batch_u8_cap), (4 << 20, 2 << 20));
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        buffer_pool::recycle(Vec::with_capacity(batch_u8_cap));
        let batch_unpooled_peak = std::thread::scope(|s| {
            s.spawn(|| {
                let (out, peak) = common::counting_alloc::peak_large(|| {
                    proc.preprocess(&[&one_crop, &one_crop]).expect("batch u8")
                });
                drop(out);
                peak
            })
            .join()
            .expect("batch peak thread")
        });
        let batch_budget = batch_unpooled_peak + (64 << 10);
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        buffer_pool::recycle(Vec::with_capacity(batch_wire_cap));
        let (batch_pooled_res, batch_held_after, batch_unpooled_ok) = std::thread::scope(|s| {
            s.spawn(|| {
                let [base_held, _] = HELD_BYTES.get();
                let _budget = common::counting_alloc::budget_large(base_held + batch_budget);
                let batch_pooled_res = proc
                    .preprocess_wire(&[&one_crop, &one_crop], EncoderDtype::BFloat16)
                    .expect("bf16");
                drop(_budget);
                let batch_held_after = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
                buffer_pool::recycle(Vec::with_capacity(batch_u8_cap));
                let [base_held2, _] = HELD_BYTES.get();
                let _budget2 = common::counting_alloc::budget_large(base_held2 + batch_budget);
                let batch_unpooled_ok = proc.preprocess(&[&one_crop, &one_crop]).is_ok();
                (batch_pooled_res, batch_held_after, batch_unpooled_ok)
            })
            .join()
            .expect("batch budget thread")
        });
        let batch_err =
            batch_pooled_res.expect_err("calibrated budget must refuse pooled batch band retry");
        assert!(
            matches!(batch_err, TransformError::ReserveRefused(_)),
            "pooled batch band retry refusal must be ReserveRefused, got {batch_err:?}"
        );
        assert_eq!(
            batch_held_after,
            batch_wire_cap + frame_cap,
            "pooled batch refusal must return 4 MiB wire + 512 KiB reuse_buf with no leak"
        );
        assert!(
            batch_unpooled_ok,
            "unpooled same-size batch 315x300 must succeed within {batch_budget} B"
        );
        assert_eq!(buffer_pool::trim_if_quiet(), 0, "pool drains after batch");

        // Non-RGB8 same-size pair stays unpooled, fitting within unpooled peak + 64 KiB.
        let gray_a = DynamicImage::ImageLuma8(GrayImage::from_fn(315, 300, |x, y| {
            Luma([((x * 7 + y * 13) & 0xff) as u8])
        }));
        let gray_b = DynamicImage::ImageLuma8(GrayImage::from_fn(315, 300, |x, y| {
            Luma([((x * 11 + y * 17) & 0xff) as u8])
        }));
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        buffer_pool::recycle(Vec::with_capacity(batch_u8_cap));
        let (want_gray, gray_unpooled_peak) = std::thread::scope(|s| {
            s.spawn(|| {
                let (two, peak) = common::counting_alloc::peak_large(|| {
                    proc.preprocess(&[&gray_a, &gray_b]).expect("gray two-pass")
                });
                let view = two.encoder_input.view();
                let mut buf = vec![0x11_u8; view.len() * EncoderDtype::BFloat16.element_size()];
                view.write_into(EncoderDtype::BFloat16, &mut buf)
                    .expect("write_into");
                (buf, peak)
            })
            .join()
            .expect("gray peak thread")
        });
        let gray_budget = gray_unpooled_peak + (64 << 10);
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        buffer_pool::recycle(Vec::with_capacity(batch_wire_cap));
        let (gray_bytes, gray_held_before_recycle) = std::thread::scope(|s| {
            s.spawn(|| {
                let [base_held, _] = HELD_BYTES.get();
                let _budget = common::counting_alloc::budget_large(base_held + gray_budget);
                let out = proc
                    .preprocess_wire(&[&gray_a, &gray_b], EncoderDtype::BFloat16)
                    .expect("bf16")
                    .expect("non-RGB8 pair must fit calibrated unpooled budget");
                drop(_budget);
                let held_before = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
                let bytes = out
                    .encoder_input
                    .into_bytes_as(EncoderDtype::BFloat16)
                    .expect("bf16 bytes");
                (bytes, held_before)
            })
            .join()
            .expect("gray budget thread")
        });
        assert_eq!(gray_bytes, want_gray, "non-RGB8 pair bytes must match main");
        assert_eq!(
            gray_held_before_recycle, 0,
            "non-RGB8 pair must hold 0 pooled resize buffers (as main)"
        );
        buffer_pool::recycle(gray_bytes);
        assert_eq!(
            buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet(),
            batch_wire_cap,
            "only the 4 MiB wire buffer is held after recycling non-RGB8 pair"
        );
        assert_eq!(buffer_pool::trim_if_quiet(), 0, "pool drains after gray");

        // Mixed RGB8 + gray request stays unpooled, fitting within unpooled peak + 96 KiB.
        let gray_308 = DynamicImage::ImageLuma8(GrayImage::from_fn(308, 308, |x, y| {
            Luma([((x * 13 + y * 7) & 0xff) as u8])
        }));
        let mix_u8_cap = buffer_pool::allocation_capacity((336 * 308 + 308 * 308) * 3 * 2);
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        buffer_pool::recycle(Vec::with_capacity(mix_u8_cap));
        let (want_mix, mix_unpooled_peak) = std::thread::scope(|s| {
            s.spawn(|| {
                let (two, peak) = common::counting_alloc::peak_all(|| {
                    proc.preprocess(&[&one_crop, &gray_308])
                        .expect("mix two-pass")
                });
                let view = two.encoder_input.view();
                let mut buf = vec![0x11_u8; view.len() * EncoderDtype::BFloat16.element_size()];
                view.write_into(EncoderDtype::BFloat16, &mut buf)
                    .expect("write_into");
                (buf, peak)
            })
            .join()
            .expect("mix peak thread")
        });
        let mix_budget = mix_unpooled_peak + (96 << 10);
        let mix_wire_cap = buffer_pool::allocation_capacity(want_mix.len());
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        buffer_pool::recycle(Vec::with_capacity(mix_wire_cap));
        let (mix_bytes, mix_held) = std::thread::scope(|s| {
            s.spawn(|| {
                let _budget = common::counting_alloc::budget_all(mix_budget);
                let out = proc
                    .preprocess_wire(&[&one_crop, &gray_308], EncoderDtype::BFloat16)
                    .expect("bf16")
                    .expect("mixed RGB8+gray must fit calibrated unpooled budget");
                drop(_budget);
                let held = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
                let bytes = out
                    .encoder_input
                    .into_bytes_as(EncoderDtype::BFloat16)
                    .expect("bf16");
                (bytes, held)
            })
            .join()
            .expect("mix thread")
        });
        assert_eq!(mix_bytes, want_mix, "mixed RGB8+gray bytes match main");
        assert_eq!(mix_held, 0, "mixed RGB8+gray leaves 0 pooled resize bufs");
        buffer_pool::recycle(mix_bytes);
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();

        // Cold 30x13000 resolves kernels BEFORE taking 2 MiB PooledFrame: budget = cold unpooled
        // peak (below kernel_live + 2 MiB frame) returns ReserveRefused instead of aborting.
        let tall = make(30, 13_000, 19);
        let tall_u8_cap = buffer_pool::allocation_capacity(28 * 12_992 * 3 * 2);
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        buffer_pool::recycle(Vec::with_capacity(tall_u8_cap));
        let (tall_wire_cap, tall_unpooled_peak) = std::thread::scope(|s| {
            s.spawn(|| {
                let (two, peak) =
                    common::counting_alloc::peak_all(|| proc.preprocess(&[&tall]).expect("tall"));
                let wire = buffer_pool::allocation_capacity(
                    two.encoder_input.view().len() * EncoderDtype::BFloat16.element_size(),
                );
                (wire, peak)
            })
            .join()
            .expect("tall peak thread")
        });
        let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        buffer_pool::recycle(Vec::with_capacity(tall_wire_cap));
        let (tall_res, tall_held) = std::thread::scope(|s| {
            s.spawn(|| {
                let _budget = common::counting_alloc::budget_all(tall_unpooled_peak);
                let res = proc
                    .preprocess_wire(&[&tall], EncoderDtype::BFloat16)
                    .expect("bf16");
                drop(_budget);
                let held = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
                (res, held)
            })
            .join()
            .expect("tall thread")
        });
        let tall_err = tall_res.expect_err("cold 30x13000 under unpooled peak must return error");
        assert!(
            matches!(tall_err, TransformError::ReserveRefused(_)),
            "cold 30x13000 refusal must be ReserveRefused, got {tall_err:?}"
        );
        assert_eq!(tall_held, tall_wire_cap, "wire returned cleanly on refusal");
        assert_eq!(buffer_pool::trim_if_quiet(), 0, "pool drains after tall");

        // Horizontal-only (21,845x28) and vertical-only (28x21,845) self-calibrated pins:
        // unpooled fits budget; pooled refuses fallibly (BandScratch on horiz; SplitTaps/ChunkTaps
        // on AVX2/AVX-512 vert; PooledFrame on portable vert) and returns all held buffers.
        for (label, w, h, floor_frame) in [
            ("horiz_only_21845x28", 21_845_u32, 28_u32, 2_usize << 20),
            ("vert_only_28x21845", 28_u32, 21_845_u32, 0_usize),
        ] {
            let img = make(w, h, 23);
            let mut wire_cap = 0;
            for _ in 0..2 {
                let out = proc
                    .preprocess_wire(&[&img], EncoderDtype::BFloat16)
                    .expect("bf16")
                    .expect("warm 1d kernels");
                let bytes = out
                    .encoder_input
                    .into_bytes_as(EncoderDtype::BFloat16)
                    .expect("bf16");
                wire_cap = bytes.capacity();
            }
            let u8_cap_1d = buffer_pool::allocation_capacity(wire_cap / 2);
            let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
            buffer_pool::recycle(Vec::with_capacity(u8_cap_1d));
            let unpooled_peak = std::thread::scope(|s| {
                s.spawn(|| {
                    let (out, peak) =
                        common::counting_alloc::peak_all(|| proc.preprocess(&[&img]).expect("1d"));
                    drop(out);
                    peak
                })
                .join()
                .expect("1d peak thread")
            });
            let budget = unpooled_peak.max(floor_frame) + (128 << 10);
            let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
            buffer_pool::recycle(Vec::with_capacity(wire_cap));
            let (res, held, unpooled_ok) = std::thread::scope(|s| {
                s.spawn(|| {
                    let _budget = common::counting_alloc::budget_all(budget);
                    let res = proc
                        .preprocess_wire(&[&img], EncoderDtype::BFloat16)
                        .expect("bf16");
                    drop(_budget);
                    let held = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
                    buffer_pool::recycle(Vec::with_capacity(u8_cap_1d));
                    let _budget2 = common::counting_alloc::budget_all(budget);
                    let unpooled_ok = proc.preprocess(&[&img]).is_ok();
                    (res, held, unpooled_ok)
                })
                .join()
                .expect("1d thread")
            });
            let err = res.expect_err("1d pooled resize under calibrated budget must refuse");
            assert!(
                matches!(err, TransformError::ReserveRefused(_)),
                "{label} refusal must be ReserveRefused, got {err:?}"
            );
            let expect_held = if budget > (2 << 20) + (8 << 10) {
                wire_cap + (2 << 20)
            } else {
                wire_cap
            };
            assert_eq!(
                held, expect_held,
                "{label} wire and pooled frame returned cleanly on refusal (budget={budget})"
            );
            assert!(
                unpooled_ok,
                "{label} unpooled must succeed within calibrated budget ({budget} B)"
            );
            assert_eq!(buffer_pool::trim_if_quiet(), 0, "pool drains after {label}");
        }
    }
}
